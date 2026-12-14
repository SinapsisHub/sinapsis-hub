"""Verify installer registration and runtime-specific dispatch."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sinapsis_infra import cli
from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.models import Host, Target
from sinapsis_infra.runtimes import registry


def test_future_provider_can_register_without_main_cli_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    def configure(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--example-version", required=True)

    host = Host(Target("linux", "amd64"), "amd64", "3.13.5", (), "0.10.0", False)

    def execute(args: argparse.Namespace, runner: Runner, detected: Host) -> dict[str, object]:
        assert detected is host
        return {"provider": args.provider, "version": args.example_version}

    monkeypatch.setattr(
        registry,
        "INSTALLERS",
        {**registry.INSTALLERS, "example": registry.Installer("Test adapter", configure, execute)},
    )
    monkeypatch.setattr(cli, "detect_host", lambda runner: host)
    args = cli.parse_args(["install", "example", "--example-version", "1.0", "--verbose"])
    assert args.verbose
    assert cli.execute(args) == {"provider": "example", "version": "1.0"}
    with pytest.raises(SystemExit):
        cli.parse_args(["install", "example", "--bindings-version", "0.3.37"])


def test_installer_options_and_global_flags() -> None:
    args = cli.parse_args(["--format", "json", "install", "--verbose", "llama-cpp-python", "--dry-run"])
    assert args.format == "json" and args.verbose and args.dry_run
    with pytest.raises(SystemExit):
        cli.parse_args(["install", "llama-cpp-python", "--require-gpu", "--allow-cpu-fallback"])


def test_runtime_registry_does_not_import_managed_provisioning() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import sinapsis_infra.runtimes.registry; "
            "assert not any(n.startswith('sinapsis_infra.provisioning') for n in sys.modules)",
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        check=True,
    )
