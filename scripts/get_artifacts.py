"""Install the pre-trained results (models + predictions) so you do NOT have to retrain.

Usage (run from the project folder, with the virtual environment's Python):
    python scripts/get_artifacts.py              # use zips already in downloads/ (or download them, see below)
    python scripts/get_artifacts.py --download   # download the zips from Google Drive first (needs the links in
                                                 # configs/artifact_links.json and the `gdown` package)
    python scripts/get_artifacts.py --verify     # only check already-installed files

What it does:
  1. finds rsp_full_v2_core.zip (required) and rsp_full_v2_features.zip (optional) in downloads/
  2. checks each zip's SHA-256 against configs/artifacts_manifest.json (detects broken or incomplete downloads)
  3. unzips into the project folder (creates artifacts/full/...)
  4. checks the SHA-256 of every unpacked file, so you know your copy is byte-identical to the original
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "artifacts_manifest.json"
LINKS = ROOT / "configs" / "artifact_links.json"
DL = ROOT / "downloads"


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def ok(msg):
    print(f"  [OK]   {msg}")


def bad(msg):
    print(f"  [FAIL] {msg}")


def download(manifest: dict) -> None:
    links = json.loads(LINKS.read_text()) if LINKS.exists() else {}
    try:
        import gdown
    except ImportError:
        sys.exit("The `gdown` package is missing. Install it with:  python -m pip install gdown\n"
                 "or download the zip files by hand (README, section 'Download the pre-trained results').")
    DL.mkdir(exist_ok=True)
    for name, b in manifest["bundles"].items():
        url = links.get(name, "")
        if not url.startswith("http"):
            if b["required"]:
                sys.exit(f"No Google Drive link for '{name}' in {LINKS.relative_to(ROOT)}; download it by hand (see README).")
            print(f"  [skip] optional '{name}' bundle: no link configured")
            continue
        target = DL / b["zip"]
        if target.exists() and target.stat().st_size == b["zip_bytes"]:
            ok(f"{b['zip']} already downloaded")
            continue
        print(f"  downloading {b['zip']} ({b['zip_bytes'] / 2**30:.2f} GB) ...")
        try:
            gdown.download(url, str(target), quiet=False, fuzzy=True)     # gdown < 6
        except TypeError:
            gdown.download(url, str(target), quiet=False)                 # gdown >= 6 understands share links itself
        if not target.exists():
            sys.exit(f"Download of {b['zip']} failed. Download it by hand (README, section 1.5, option B).")


def verify_files(entries: dict) -> int:
    errors = 0
    for rel, e in entries.items():
        p = ROOT / rel
        if not p.exists():
            bad(f"missing {rel}")
            errors += 1
        elif p.stat().st_size != e["bytes"] or sha256(p) != e["sha256"]:
            bad(f"different content: {rel}")
            errors += 1
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the zips from Google Drive first")
    ap.add_argument("--verify", action="store_true", help="only verify installed files")
    ap.add_argument("--dir", default=str(DL), help="folder that holds the downloaded zips (default: downloads/)")
    a = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if a.download:
        download(manifest)
    src = Path(a.dir)
    total_err = 0
    for name, b in manifest["bundles"].items():
        print(f"\n== {name} bundle ({'required' if b['required'] else 'optional'}) ==")
        if not a.verify:
            z = src / b["zip"]
            if not z.exists():
                if b["required"]:
                    bad(f"{b['zip']} not found in {src}")
                    total_err += 1
                else:
                    print(f"  [skip] optional {b['zip']} not found in {src} (fine: features are rebuilt when needed)")
                continue
            if z.stat().st_size != b["zip_bytes"] or sha256(z) != b["zip_sha256"]:
                bad(f"{b['zip']} is damaged or incomplete (size/checksum mismatch): download it again")
                total_err += 1
                continue
            ok(f"{b['zip']} checksum")
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():                      # refuse paths that would escape the project folder
                    if m.startswith("/") or ".." in Path(m).parts or not m.startswith("artifacts/"):
                        sys.exit(f"unexpected path in zip: {m}")
                zf.extractall(ROOT)
            ok(f"unpacked {len(b['files'])} files into artifacts/{manifest['run']}/")
        elif not all((ROOT / r).exists() for r in b["files"]) and not b["required"]:
            print(f"  [skip] optional '{name}' bundle not installed")
            continue
        err = verify_files(b["files"])
        if err == 0:
            ok(f"all {len(b['files'])} files are byte-identical to the original run")
        total_err += err
    print()
    if total_err:
        sys.exit(f"{total_err} problem(s) found. See the messages above.")
    print("Done. Pre-trained results are installed. Next: start the app (README, section 'Run the app').")


if __name__ == "__main__":
    main()
