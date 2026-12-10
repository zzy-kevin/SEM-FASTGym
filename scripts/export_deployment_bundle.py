"""Export a trained SEM-FASTGym PPO run to a self-contained ONNX deployment bundle.

Writes ``policy.onnx``, ``deploy_meta.json``, and ``bundle_check.json`` (parity
verification against the original Stable-Baselines3 policy).

Example::

    python scripts/export_deployment_bundle.py \
        --run-dir outputs/runs/deployment/deploy_plain47_64_64_32_all40 \
        --output outputs/deploy/plain47_64_64_32
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.actions import get_action_set  # noqa: E402
from sem_fastgym.agent import algorithms, artifacts  # noqa: E402

DEFAULT_Z_STEP_DAC = 40.0
DEFAULT_STIG_STEP_DAC = 60.0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["final", "best"], default="final")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check-samples", type=int, default=20_000)
    parser.add_argument("--z-step-dac", type=float, default=DEFAULT_Z_STEP_DAC)
    parser.add_argument("--stig-step-dac", type=float, default=DEFAULT_STIG_STEP_DAC)
    return parser.parse_args(argv)


def build_meta(loaded, args) -> dict:
    config = loaded.config
    layout = loaded.layout
    normalizer = loaded.normalizer
    feature_config = loaded.feature_config
    shape = feature_config.expected_image_shape
    action_set = get_action_set(config.action_set)
    return {
        "model_id": args.model_id or loaded.run_dir.name,
        "dataset": "SEM-FASTGym V1.0 (DOI: 10.5281/zenodo.25042491)",
        "model": args.model,
        "observation_dim": int(layout["observation_dim"]),
        "n_features": int(layout["n_features"]),
        "feature_names": list(layout["feature_names"]),
        "action_set": action_set.name,
        "n_actions": int(action_set.n_actions),
        "stop_action": int(action_set.stop_id),
        "expected_image_shape": [int(shape[0]), int(shape[1])] if shape else None,
        "polar": dict(config.polar),
        "normalizer": {
            "mean": [float(v) for v in normalizer.mean],
            "std": [float(v) for v in normalizer.std],
            "eps": float(normalizer.eps),
        },
        "actions": action_set.names(),
        "moves": {i: [axis, int(delta)] for i, (axis, delta) in action_set.moves().items()},
        "dac_per_index": {
            "Z": float(args.z_step_dac),
            "X": float(args.stig_step_dac),
            "Y": float(args.stig_step_dac),
        },
        "normalizer_input": "log_features",
        "observation_layout": layout,
        "spatial_aug_trained_with": config.spatial_aug,
    }


def main(argv=None) -> int:
    import onnxruntime as ort
    import torch

    args = parse_args(argv)
    loaded = artifacts.load_run(args.run_dir)
    model_path = loaded.best_model_path if args.model == "best" else loaded.model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"no {args.model} model in {args.run_dir}")

    model = algorithms.load_model(loaded.config.algorithm, str(model_path), device="cpu")
    policy = model.policy.eval()

    class ActorLogits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, obs):
            features = self.inner.extract_features(obs)
            if not self.inner.share_features_extractor:
                features = features[0]
            return self.inner.action_net(self.inner.mlp_extractor.forward_actor(features))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "policy.onnx"

    dim = int(policy.observation_space.shape[0])
    export_kwargs = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    torch.onnx.export(
        ActorLogits(policy).eval(),
        (torch.zeros(1, dim, dtype=torch.float32),),
        str(onnx_path),
        input_names=["obs"],
        output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        **export_kwargs,
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(args.check_samples, dim)).astype(np.float32) * 2.0
    onnx_actions = session.run(None, {"obs": samples})[0].argmax(axis=1)
    sb3_actions, _ = model.predict(samples, deterministic=True)
    agreement = float((onnx_actions == sb3_actions).mean())

    (out_dir / "deploy_meta.json").write_text(
        json.dumps(build_meta(loaded, args), indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "bundle_check.json").write_text(
        json.dumps(
            {
                "n_samples": int(args.check_samples),
                "action_agreement": agreement,
                "mismatches": int((onnx_actions != sb3_actions).sum()),
                "observation_dim": dim,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    print(f"ONNX/SB3 action agreement ({args.check_samples:,} samples): {agreement * 100:.4f}%")
    if agreement < 1.0:
        print("WARNING: ONNX policy disagrees with SB3 policy")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
