"""Built-in scenario path registry."""

from pathlib import Path


def scenario_paths(config_directory: str | Path) -> dict[str, Path]:
    """Return YAML scenarios keyed by filename stem."""
    directory = Path(config_directory)
    return {path.stem: path for path in sorted(directory.glob("*.yaml"))}
