from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MAIN_SCRIPT = ROOT_DIR / "main.py"

ANALYZERS = ["model", "markov"]


def resolve_video_path(name: str) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    return DATA_DIR / name


def run_pipeline(video_path: Path, analyzer: str) -> int:
    cmd = [
        sys.executable,
        str(MAIN_SCRIPT),
        "-v",
        str(video_path),
        "-e",
        analyzer,
        "--no-cache-engagement",
        "--no-cache-report",
        "--no-cache-interpolation",
        "-l",
        "ru"
    ]
    print(f"Running: {video_path.name} (analyzer={analyzer})")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"Failed: {video_path.name} (analyzer={analyzer}, code={result.returncode})")
    return result.returncode


def run_all_analyzers(video_path: Path, analyzers: list[str] | None = None) -> list[tuple[str, int]]:
    selected = analyzers or ANALYZERS
    failures: list[tuple[str, int]] = []
    for analyzer in selected:
        code = run_pipeline(video_path, analyzer)
        if code != 0:
            failures.append((analyzer, code))
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pipeline for one file with both analyzers.")
    parser.add_argument("filename", help="File name in data/ or absolute path")
    args = parser.parse_args()

    video_path = resolve_video_path(args.filename)
    if not video_path.exists() or not video_path.is_file():
        print(f"File not found: {video_path}")
        return 1

    failures = run_all_analyzers(video_path)

    if failures:
        print("\nFailures:")
        for analyzer, code in failures:
            print(f"- analyzer={analyzer}, code={code}")
        return 1

    print("\nRun completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
