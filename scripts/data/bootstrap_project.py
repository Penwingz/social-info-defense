"""Bootstrap helper to verify project directories and placeholders."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REQUIRED = [
    ROOT / "configs",
    ROOT / "data" / "raw",
    ROOT / "data" / "interim",
    ROOT / "data" / "processed",
    ROOT / "docs" / "ideation",
    ROOT / "docs" / "architecture",
    ROOT / "src" / "sin_defense",
    ROOT / "tests",
]


def main() -> None:
    missing = [p for p in REQUIRED if not p.exists()]
    if missing:
        print("Missing directories:")
        for path in missing:
            print(f"- {path}")
        raise SystemExit(1)

    print("Project bootstrap check passed.")


if __name__ == "__main__":
    main()
