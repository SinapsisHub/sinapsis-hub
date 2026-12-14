"""CLI adapter for installing llama.cpp Python bindings."""

import argparse

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.constants import AUTO
from sinapsis_infra.core.models import Acceleration, Host
from sinapsis_infra.runtimes.llama_cpp.bindings import install_bindings


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Register bindings-specific CLI options."""
    parser.add_argument(
        "--acceleration", choices=("auto", "cpu", "cuda", "apple", "metal", "rocm", "vulkan"), default="auto"
    )
    parser.add_argument("--cuda-version", default=AUTO, help="Curated CUDA major.minor or auto")
    parser.add_argument("--bindings-version", help="Exact llama-cpp-python version")
    parser.add_argument("--allow-source-build", action="store_true")
    parser.add_argument("--from-source", action="store_true", help="Skip wheels; compile from source")
    fallback = parser.add_mutually_exclusive_group()
    fallback.add_argument("--allow-cpu-fallback", action="store_true")
    fallback.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Inspect candidates without downloading or installing")


def execute_install(args: argparse.Namespace, runner: Runner, host: Host) -> dict[str, object]:
    """Translate CLI arguments into a runtime installation request."""
    return install_bindings(
        runner,
        host,
        acceleration=Acceleration(args.acceleration),
        cuda_version=args.cuda_version,
        version=args.bindings_version,
        allow_source=args.allow_source_build,
        from_source=args.from_source,
        allow_cpu_fallback=args.allow_cpu_fallback,
        require_gpu=args.require_gpu,
        dry_run=args.dry_run,
    )
