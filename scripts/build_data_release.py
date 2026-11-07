"""Package the shared tables into a zip for a GitHub Release.

Run from the project root after the pipeline:

    python scripts/build_data_release.py v1

Parquet files are already compressed, so the zip only stores them. Paths inside the zip
start at data/, so extracting it in the project root puts every file in the right place.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

from communitypulse.config import load_config
from communitypulse.pipeline import check_tables

EXTRA_FILES = ("posts.parquet", "author_first_seen.parquet")


def main() -> int:
    parser = argparse.ArgumentParser(description="Package the shared tables for a GitHub Release.")
    parser.add_argument("version", help="release version, such as v1")
    version = parser.parse_args().version

    config = load_config(Path("configs/pipeline.toml"))
    problems = check_tables(config)
    if problems:
        print("Not packaging, because the tables do not match the report:", *problems, sep="\n  ")
        return 1

    files = sorted(config.processed_dir.glob("*.parquet"))
    files += [config.interim_dir / name for name in EXTRA_FILES]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        print("Not packaging, because these files are missing:", *missing, sep="\n  ")
        return 1

    out_path = config.root / "data" / "releases" / f"communitypulse_tables_{version}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in files:
            archive.write(path, path.relative_to(config.root).as_posix())

    with zipfile.ZipFile(out_path) as archive:
        corrupt = archive.testzip()
    if corrupt:
        print(f"Zip check failed at {corrupt}")
        return 1

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"{out_path}\n{len(files)} files, {out_path.stat().st_size / 1024**2:.1f} MiB\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
