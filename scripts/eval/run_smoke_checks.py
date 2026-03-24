"""Simple smoke checks for project setup."""

from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    required_files = [
        root / "README.md",
        root / "PROJECT_GOAL.md",
        root / "pyproject.toml",
        root / "docs" / "ideation" / "QUICK_REFERENCE.md",
        root / "docs" / "architecture" / "PROJECT_STRUCTURE.md",
    ]

    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        print("Missing files:")
        for path in missing:
            print(f"- {path}")
        raise SystemExit(1)

    print("Smoke checks passed.")


if __name__ == "__main__":
    main()
