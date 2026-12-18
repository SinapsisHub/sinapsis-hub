"""Explicitly provisioned upstream conversion tools; never download or use shell=True."""
import os
import shutil
import subprocess
import sys
from pathlib import Path


def executable(name: str) -> Path:
    """Find an upstream Python CLI in the active interpreter environment."""
    directory = Path(sys.executable).parent
    found = shutil.which(name, path=str(directory))
    if not found:
        raise FileNotFoundError(f'{name} is not installed in the active Python environment: {directory}')
    return Path(found)


def run_tool(command: list[str], *, offline: bool = True, stdout_to_stderr: bool = False) -> None:
    """Run a maintained external tool, propagating nonzero exit status."""
    env = os.environ.copy()
    if offline:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    subprocess.run(command, check=True, env=env, **({"stdout": 2} if stdout_to_stderr else {}))


def require_files(directory: Path, pattern: str) -> None:
    """Check that a backend emitted at least one expected nonempty file."""
    if not any(p.is_file() and p.stat().st_size for p in directory.rglob(pattern)):
        raise RuntimeError(f'Backend did not produce {pattern} under {directory}')
