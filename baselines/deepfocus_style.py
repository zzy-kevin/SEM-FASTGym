"""Focus-pair CNN baseline following DeepFocus (Schubert, Saxena & Kornfeld, Nat. Commun. 2024).

Independent PyTorch implementation matching the architecture and training recipe
of the published DeepFocus training script (``StackedConv2D``, seven Conv3D-style
(1, k, k) blocks with BatchNorm, ReLU, (1, 2, 2) max-pooling, and dropout 0.1,
followed by two 1x1 convolutions regressing the 3-D lattice offset ``(dZ, dX, dY)``
under plain L1 loss, AdamW, StepLR, batch size 8, 384 px crops, and noise/gamma/
brightness-contrast augmentation).

Each fold is trained from scratch on that fold's training volumes only (no
fine-tuning on held-out volumes) and evaluated over three closed-loop steps in
the shared open-world benchmark harness.

Example::

    python -m baselines.deepfocus_style --arms pair --steps 1000000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402

CROP = 384
N_CONSENSUS = 5
MAX_ITER = 3
BATCH = 8
CURVE_EVERY = 25_000


def build_model(n_z: int):
    import torch
    from torch import nn

    def conv3d_layer(cin, cout, k):
        return nn.Sequential(
            nn.Conv3d(cin, cout, k),
            nn.BatchNorm3d(cout),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Dropout3d(0.1),
        )

    class StackedConv2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(
                conv3d_layer(1, 20, (1, 5, 5)),
                conv3d_layer(20, 30, (1, 5, 5)),
                conv3d_layer(30, 40, (1, 4, 4)),
                conv3d_layer(40, 50, (1, 4, 4)),
                conv3d_layer(50, 60, (1, 3, 3)),
                conv3d_layer(60, 70, (1, 3, 3)),
                conv3d_layer(70, 70, (1, 1, 1)),
            )
            self.conv_final = nn.Sequential(
                nn.Conv1d(70 * n_z, 25, kernel_size=(1,)),
                nn.ReLU(),
                nn.Conv1d(25, 3, kernel_size=(1,)),
            )

        def forward(self, x):
            x = self.seq(x)
            x = x.view(x.size()[0], -1, 1)
            return self.conv_final(x).squeeze(-1)

    return StackedConv2D()


def augment(x, gen):
    """Batched additive Gaussian noise, random gamma, and brightness/contrast augmentation."""
    import torch

    n, dev = x.shape[0], x.device
    shape = (n,) + (1,) * (x.dim() - 1)
    u = lambda: torch.rand(shape, generator=gen, device=dev)
    on = u() <= 0.75
    x = x + on * 0.2 * torch.randn(x.shape, generator=gen, device=dev)
    on = u() <= 0.75
    gamma = 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev)
    while bool((gamma < 0.25).any()):
        gamma = torch.where(
            gamma < 0.25, 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev), gamma
        )
    lo = x.amin(dim=tuple(range(1, x.dim())), keepdim=True)
    hi = x.amax(dim=tuple(range(1, x.dim())), keepdim=True)
    span = (hi - lo).clamp_min(1e-12)
    x = torch.where(on, ((x - lo) / span).clamp(0, 1) ** gamma * span + lo, x)
    on = u() <= 0.75
    a = 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev)
    b = 0.25 * torch.randn(shape, generator=gen, device=dev)
    m = x.mean(dim=tuple(range(1, x.dim())), keepdim=True)
    return torch.where(on, a * (x - m) + m + b, x)


def _sources(arm: str, g) -> tuple:
    z, x, y = g
    return ((z - 1, x, y), (z + 1, x, y)) if arm == "pair" else ((z, x, y),)


def samples(arm: str, shape, margin: int):
    center = np.array([s // 2 for s in shape])
    inside = lambda q: all(-margin <= a < s + margin for a, s in zip(q, shape))
    out = []
    for idx in np.ndindex(*(s + 2 * margin for s in shape)):
        g = tuple(int(i) - margin for i in idx)
        src = _sources(arm, g)
        if all(inside(q) for q in src):
            out.append((g, src, (center - np.array(g)).astype(np.float32)))
    return out


def stack(frames: np.ndarray, src, margin: int, top: int, left: int) -> np.ndarray:
    x = np.stack([frames[tuple(a + margin for a in q)][top:top + CROP, left:left + CROP] for q in src])
    return ((x.astype(np.float32) - 128.0) / 128.0)[None]


def curve_point(model, frames, items, M: int, h: int, w: int, dev: str) -> float:
    import torch

    top, left = (h - CROP) // 2, (w - CROP) // 2
    model.eval()
    err, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), 64):
            chunk = items[i:i + 64]
            x = torch.as_tensor(
                np.stack([stack(frames[g], s[1], M, top, left) for g, s in chunk]), device=dev
            )
            y = np.stack([s[2] for _, s in chunk])
            err += float(np.abs(model(x).cpu().numpy() - y).mean(1).sum())
            n += len(chunk)
    model.train()
    return err / n


def train_and_predict(fold: dict, arm: str, steps: int, seed: int) -> dict:
    import torch
    from baselines import frames_open
    from baselines.tables import load_table

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev).manual_seed(seed)
    B = bench.active()
    M = int(B.area_margin)
    grids = list(fold["train"]) + list(fold["val"])
    frames = {g: frames_open.load(g) for g in grids}
    shapes = {g: tuple(int(s) for s in load_table(g)["grid_shape"]) for g in grids}
    h, w = next(iter(frames.values())).shape[-2:]
    train = [(g, s) for g in fold["train"] for s in samples(arm, shapes[g], M)]

    model = build_model(2 if arm == "pair" else 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, 2000, 0.99)
    loss_fn = torch.nn.L1Loss()
    log, curve, run, first = [], [], 0.0, 0
    out_dir = B.deepfocus_dir / arm / f"fold{fold['fold']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pt"

    held_out = [
        (g, s)
        for g in fold["val"]
        for s in samples(arm, shapes[g], M)
        if all(0 <= a < n for a, n in zip(s[0], shapes[g]))
    ]
    n_sample = min(4000, len(train))
    some_train = [train[i] for i in np.random.default_rng(seed).choice(len(train), n_sample, replace=False)]
    zero = {
        "train": float(np.mean([np.abs(s[2]).mean() for _, s in train])),
        "held_out": float(np.mean([np.abs(s[2]).mean() for _, s in held_out])),
    }
    if ckpt.is_file():
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        rng.bit_generator.state = c["np_rng"]
        gen.set_state(c["gen"].cpu())
        log, curve, first = c["log"], c["curve"], c["step"]
        print(f"resumed at step {first}", flush=True)

    model.train()
    for step in range(first, steps):
        xs, ys = [], []
        for j in rng.integers(len(train), size=BATCH):
            g, (_, src, tgt) = train[j]
            top, left = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            xs.append(stack(frames[g], src, M, top, left))
            ys.append(tgt)
        x = augment(torch.as_tensor(np.stack(xs), device=dev), gen)
        loss = loss_fn(model(x), torch.as_tensor(np.stack(ys), device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += float(loss.detach())
        if (step + 1) % 1000 == 0:
            log.append({"step": step + 1, "train_l1_steps": run / 1000})
            run = 0.0
        if (step + 1) % CURVE_EVERY == 0:
            curve.append(
                {
                    "step": step + 1,
                    "lr": sched.get_last_lr()[0],
                    "train_mae_steps": curve_point(model, frames, some_train, M, h, w, dev),
                    "held_out_mae_steps": curve_point(model, frames, held_out, M, h, w, dev),
                }
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "np_rng": rng.bit_generator.state,
                    "gen": gen.get_state(),
                    "log": log,
                    "curve": curve,
                    "step": step + 1,
                },
                ckpt,
            )
            (out_dir / "train_progress.json").write_text(
                json.dumps(
                    {
                        "fold": fold["fold"],
                        "arm": arm,
                        "steps": steps,
                        "predict_zero_mae_steps": zero,
                        "train_log": log,
                        "curve": curve,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )
            print(json.dumps(curve[-1]), flush=True)

    model.eval()
    crops = [
        tuple(int(v) for v in np.random.default_rng(i).integers(0, h - CROP + 1, size=2))
        for i in range(N_CONSENSUS)
    ]
    val_err = []
    with torch.no_grad():
        for g in grids:
            ext = tuple(s + 2 * M for s in shapes[g])
            pred = np.full(ext + (3,), np.nan, np.float32)
            items = samples(arm, shapes[g], M)
            for i in range(0, len(items), 64):
                chunk = items[i:i + 64]
                acc = 0
                for top, left in crops:
                    x = torch.as_tensor(
                        np.stack([stack(frames[g], s, M, top, left) for _, s, _ in chunk]),
                        device=dev,
                    )
                    acc = acc + model(x).cpu().numpy()
                for (gi, _, _), pv in zip(chunk, acc / len(crops)):
                    pred[tuple(a + M for a in gi)] = pv
            np.savez_compressed(
                out_dir / f"{g}.npz", pred=pred, margin=M, grid_shape=np.asarray(shapes[g])
            )
            if g in fold["val"]:
                inside = pred[M:M + shapes[g][0], M:M + shapes[g][1], M:M + shapes[g][2]].reshape(-1, 3)
                tgt = np.array(
                    [
                        np.array([s // 2 for s in shapes[g]]) - np.array(i)
                        for i in np.ndindex(*shapes[g])
                    ],
                    np.float32,
                )
                val_err.append(float(np.nanmean(np.abs(inside - tgt))))
    info = {
        "fold": fold["fold"],
        "arm": arm,
        "steps": steps,
        "seed": seed,
        "train_samples": len(train),
        "train_log": log,
        "curve": curve,
        "predict_zero_mae_steps": zero,
        "val_mean_abs_error_steps_grid_points": float(np.mean(val_err)),
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


_PRED: dict[str, tuple[np.ndarray, int]] = {}


def prediction(arm: str, fold: int, grid_id: str) -> tuple[np.ndarray, int]:
    path = bench.active().deepfocus_dir / arm / f"fold{fold}" / f"{grid_id}.npz"
    key = str(path)
    if key not in _PRED:
        with np.load(path) as z:
            _PRED[key] = (z["pred"], int(z["margin"]))
    return _PRED[key]


def closed_loop(ep, p, rng):
    pred, M = prediction(p["arm"], p["fold"], ep.table["__grid_id"])
    pos = ep.pos
    for _ in range(p["max_iter"]):
        for q in _sources(p["arm"], pos):
            ep.acquire(q)
        step = pred[tuple(a + M for a in pos)]
        target = ep.clip(np.asarray(pos) + np.round(step))
        if target == pos:
            break
        pos = ep.move(target)
    return pos


def fold_of(train: list[str]) -> int:
    plan = bench.active().plan()
    for f in plan["folds"]:
        if sorted(f["train"]) == sorted(train):
            return f["fold"]
    raise ValueError("training volumes match no fold of the plan")


def make_fit(arm: str):
    def fit(train: list[str]) -> list[dict]:
        return [{"arm": arm, "fold": fold_of(train), "max_iter": MAX_ITER}]

    return fit


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--arms", nargs="*", default=["pair"])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    t0 = time.time()
    for arm in args.arms:
        for fold in B.plan()["folds"]:
            if args.folds is not None and fold["fold"] not in args.folds:
                continue
            info = train_and_predict(fold, arm, args.steps, args.seed)
            print(
                json.dumps(
                    {
                        k: info[k]
                        for k in (
                            "fold",
                            "arm",
                            "train_samples",
                            "val_mean_abs_error_steps_grid_points",
                        )
                    }
                ),
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
