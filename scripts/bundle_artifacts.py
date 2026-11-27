"""Pack the trained-model outputs that are too big for GitHub into zip files for Google Drive (maintainers only).

Usage:  .venv/bin/python scripts/bundle_artifacts.py            -> dist/*.zip + configs/artifacts_manifest.json

Bundles (paths inside each zip are relative to the project root, so unzipping in the project folder restores them):
  core      artifacts/full/{data,models,predictions}  REQUIRED for the app, the report and the analyses (no retraining)
  features  artifacts/full/features                   OPTIONAL: cached feature tables (rebuilt automatically if missing)

The manifest (committed to git) stores the SHA-256 of every zip and of every file inside it, so
scripts/get_artifacts.py can prove that a downloaded copy is byte-identical to the original.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "full"
VERSION = "v2"
BUNDLES = {
    "core": ["data", "models", "predictions"],
    "features": ["features"],
}
STORE_ONLY = {".parquet", ".joblib"}      # already compressed; deflate would only cost time


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    src = ROOT / "artifacts" / RUN
    if not (src / "models" / "final").exists():
        sys.exit(f"{src} has no trained models; nothing to bundle")
    out = ROOT / "dist"
    out.mkdir(exist_ok=True)
    manifest = {"run": RUN, "version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "bundles": {}}
    for name, subdirs in BUNDLES.items():
        zpath = out / f"rsp_{RUN}_{VERSION}_{name}.zip"
        files = sorted(p for d in subdirs for p in (src / d).rglob("*") if p.is_file())
        entries = {}
        t0 = time.time()
        with zipfile.ZipFile(zpath, "w", allowZip64=True) as z:
            for p in files:
                rel = p.relative_to(ROOT).as_posix()
                comp = zipfile.ZIP_STORED if p.suffix in STORE_ONLY else zipfile.ZIP_DEFLATED
                z.write(p, rel, compress_type=comp, compresslevel=6 if comp == zipfile.ZIP_DEFLATED else None)
                entries[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        manifest["bundles"][name] = {
            "zip": zpath.name, "zip_bytes": zpath.stat().st_size, "zip_sha256": sha256(zpath),
            "required": name == "core", "unpacked_bytes": sum(e["bytes"] for e in entries.values()), "files": entries}
        print(f"{zpath.relative_to(ROOT)}: {len(files)} files, {zpath.stat().st_size / 2**30:.2f} GB "
              f"({time.time() - t0:.0f} s)")
    mpath = ROOT / "configs" / "artifacts_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote", mpath.relative_to(ROOT))


if __name__ == "__main__":
    main()
