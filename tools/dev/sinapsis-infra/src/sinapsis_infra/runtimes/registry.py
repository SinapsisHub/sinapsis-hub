"""Explicit registry of supported in-place runtime installers.

Runtime adapters own their arguments and execution. Register a new adapter here
without adding runtime-specific branches to the top-level CLI.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.models import Host
from sinapsis_infra.runtimes.llama_cpp import cli as llama_cli


@dataclass(frozen=True, slots=True)
class Installer:
    """A runtime-specific parser configuration and execution handler."""

    help: str
    configure: Callable[[argparse.ArgumentParser], None]
    execute: Callable[[argparse.Namespace, Runner, Host], dict[str, object]]


INSTALLERS = MappingProxyType(
    {
        "llama-cpp-python": Installer(
            "Install hardware-specific llama.cpp Python bindings", llama_cli.configure_parser, llama_cli.execute_install
        )
    }
)


def register_parsers(
    parser: argparse.ArgumentParser, configure_global: Callable[[argparse.ArgumentParser], None]
) -> None:
    """Expose each runtime as a subcommand with its own options."""
    providers = parser.add_subparsers(dest="provider", required=True)
    for name, installer in INSTALLERS.items():
        runtime = providers.add_parser(name, help=installer.help, description=installer.help)
        installer.configure(runtime)
        configure_global(runtime)


def execute_install(args: argparse.Namespace, runner: Runner, host: Host) -> dict[str, object]:
    """Dispatch to the registered installer without hard-coding a runtime."""
    return INSTALLERS[args.provider].execute(args, runner, host)
