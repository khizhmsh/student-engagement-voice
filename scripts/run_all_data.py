from __future__ import annotations

from pathlib import Path

from run_one import run_all_analyzers

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def main() -> int:
    if not DATA_DIR.exists():
        print(f"Data directory not found: {DATA_DIR}")
        return 1

    files = [p for p in DATA_DIR.iterdir() if p.is_file()]
    if not files:
        print(f"No files found in: {DATA_DIR}")
        return 1

    failures: list[tuple[Path, str, int]] = []
    for file_path in files:
        file_failures = run_all_analyzers(file_path)
        for analyzer, code in file_failures:
            failures.append((file_path, analyzer, code))

    if failures:
        print("\nFailures:")
        for file_path, analyzer, code in failures:
            print(f"- {file_path.name} (analyzer={analyzer}, code={code})")
        return 1

    print("\nAll runs completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
