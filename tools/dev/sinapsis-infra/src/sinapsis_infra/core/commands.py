"""Typed subprocess boundary with no shell interpolation."""

import os
import subprocess
from collections.abc import Mapping
import sys
from dataclasses import dataclass
from typing import Protocol

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.constants import PROBE_TIMEOUT
from sinapsis_infra.core.errors import CommandError


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Captured subprocess result."""

    returncode: int
    stdout: str
    stderr: str


class Runner(Protocol):
    """Injectable command execution boundary."""

    def run(
        self,
        args: tuple[str, ...],
        *,
        timeout: int = PROBE_TIMEOUT,
        live: bool = False,
        environment: Mapping[str, str | None] | None = None,
    ) -> CommandResult:
        """Run a command, optionally forwarding output to stderr."""
        ...


class SubprocessRunner:
    """Execute argv directly and forward long-running build output."""

    def run(
        self,
        args: tuple[str, ...],
        *,
        timeout: int = PROBE_TIMEOUT,
        live: bool = False,
        environment: Mapping[str, str | None] | None = None,
    ) -> CommandResult:
        """Execute an external command and translate process failures."""
        sinapsis_logger.debug("Executing {}", args[0])
        env = None
        if environment is not None:
            env = os.environ.copy()
            for key, value in environment.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
        try:
            result = subprocess.run(
                args,
                check=False,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr if live else subprocess.PIPE,
                stderr=sys.stderr if live else subprocess.PIPE,
                timeout=timeout,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CommandError(f"Could not execute {args[0]}: {exc}") from exc
        return CommandResult(result.returncode, result.stdout or "", result.stderr or "")


def checked_result(
    runner: Runner,
    args: tuple[str, ...],
    *,
    timeout: int = PROBE_TIMEOUT,
    live: bool = False,
    environment: Mapping[str, str | None] | None = None,
) -> CommandResult:
    """Require success while preserving diagnostics on both output streams."""
    result = (
        runner.run(args, timeout=timeout, live=live)
        if environment is None
        else runner.run(args, timeout=timeout, live=live, environment=environment)
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "See command output above."
        raise CommandError(f"{args[0]} exited {result.returncode}: {detail[-3000:]}")
    return result


def checked(
    runner: Runner,
    args: tuple[str, ...],
    *,
    timeout: int = PROBE_TIMEOUT,
    live: bool = False,
    environment: Mapping[str, str | None] | None = None,
) -> str:
    """Require success and return stdout, with failure diagnostics."""
    return checked_result(runner, args, timeout=timeout, live=live, environment=environment).stdout.strip()


def probe(runner: Runner, args: tuple[str, ...]) -> str | None:
    """Run an optional probe; log diagnostic failures without hiding them."""
    try:
        return checked(runner, args)
    except CommandError as exc:
        sinapsis_logger.debug("Optional probe {} failed: {}", args[0], exc)
        return None
