"""Download and verify the SEM-FASTGym V1.0 dataset from Zenodo (DOI: 10.5281/zenodo.25042491).

Downloads ``SEM-FASTGym_v1.0.zip`` from Zenodo, verifies the checksum reported
by the Zenodo record API (MD5), and extracts ``vol_01/``..``vol_40/``,
``volumes.csv``, and ``README.md`` into ``data/sem_fastgym_v1/``.

Example::

    python scripts/download_dataset.py
    python scripts/download_dataset.py --dest data/sem_fastgym_v1 --keep-zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ZENODO_RECORD_ID = "25042491"
ZENODO_DOI = f"10.5281/zenodo.{ZENODO_RECORD_ID}"
RECORD_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
FALLBACK_ZIP_URL = f"{RECORD_URL}/files/SEM-FASTGym_v1.0.zip/content"
ZIP_NAME = "SEM-FASTGym_v1.0.zip"

REPO_ROOT = Path(__file__).resolve().parents[1]


def hash_file(path: Path, algo: str = "md5") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_zenodo_zip_info() -> tuple[str, tuple[str, str] | None]:
    """Query the Zenodo record API for the archive download URL and checksum."""
    req = urllib.request.Request(RECORD_URL, headers={"User-Agent": "SEM-FASTGym/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        record = json.loads(resp.read().decode("utf-8"))
    for entry in record.get("files", []):
        if entry.get("key") == ZIP_NAME:
            links = entry.get("links") or {}
            url = links.get("content") or (
                links["self"] if str(links.get("self", "")).endswith("/content") else FALLBACK_ZIP_URL
            )
            checksum = entry.get("checksum") or ""
            if ":" in checksum:
                algo, digest = checksum.split(":", 1)
                return url, (algo.strip().lower(), digest.strip().lower())
            return url, None
    raise RuntimeError(f"{ZIP_NAME} not found in Zenodo record {ZENODO_RECORD_ID}")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SEM-FASTGym/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = 100.0 * done / total
                    print(
                        f"\r  {dest.name}: {done / (1024**2):7.1f} / {total / (1024**2):7.1f} MB ({pct:5.1f}%)",
                        end="",
                        flush=True,
                    )
        if total > 0:
            print()
    shutil.move(str(tmp), str(dest))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--dest",
        type=Path,
        default=REPO_ROOT / "data/sem_fastgym_v1",
        help="target directory for extracted dataset",
    )
    p.add_argument(
        "--local-zip",
        type=Path,
        default=None,
        help="extract from an already-downloaded SEM-FASTGym_v1.0.zip instead of downloading",
    )
    p.add_argument(
        "--keep-zip",
        action="store_true",
        help="keep SEM-FASTGym_v1.0.zip after extraction",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip checksum verification",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    expected: tuple[str, str] | None = None
    if args.local_zip is not None:
        zip_path = args.local_zip.resolve()
        if not zip_path.is_file():
            raise FileNotFoundError(f"local zip not found: {zip_path}")
        if not args.skip_verify:
            print("Using --local-zip; skipping remote Zenodo checksum lookup.")
    else:
        print(f"Downloading SEM-FASTGym V1.0 from Zenodo (DOI: {ZENODO_DOI})...")
        zip_url, expected = fetch_zenodo_zip_info()
        zip_path = dest / ZIP_NAME
        if not zip_path.is_file():
            download_file(zip_url, zip_path)

    if not args.skip_verify and expected is not None:
        algo, expected_digest = expected
        print(f"Verifying {algo.upper()} checksum...")
        actual = hash_file(zip_path, algo=algo)
        if actual != expected_digest:
            raise RuntimeError(
                f"{algo.upper()} mismatch for {zip_path.name}: expected {expected_digest}, got {actual}"
            )
        print(f"Checksum OK ({algo}:{actual[:16]}...)")

    print(f"Extracting {zip_path.name} -> {dest} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)

    if args.local_zip is None and not args.keep_zip and zip_path.is_file():
        zip_path.unlink()

    vol_dirs = sorted(p for p in dest.iterdir() if p.is_dir() and (p / "dataset_labels.csv").is_file())
    print(f"Ready: {len(vol_dirs)} volumes under {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
