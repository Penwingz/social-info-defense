from pathlib import Path


def test_project_goal_exists() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "PROJECT_GOAL.md").exists()
