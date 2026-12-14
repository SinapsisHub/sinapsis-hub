"""Command-line entry point; errors go to stderr and data to stdout."""

import argparse
import json
import sys
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.provisioning.backends.dispatch import verify_environment
from sinapsis_infra.core.commands import SubprocessRunner
from sinapsis_infra.runtimes.registry import execute_install, register_parsers
from sinapsis_infra.provisioning.backends.docker_sdk import DockerSDKRunner
from sinapsis_infra.core.constants import AUTO, DEFAULT_PYTHON, default_root
from sinapsis_infra.hardware.detection import detect_docker, detect_host, enforce_python_floor
from sinapsis_infra.core.errors import InfraError, exception_frames, exception_summary
from sinapsis_infra.core.protocol import ProtocolExtra, protocol_extras, protocol_requirement
from sinapsis_infra.provisioning.execution import run_environment
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.projects.metadata import load_metadata
from sinapsis_infra.projects.examples import Example, load_examples, select_variant
from sinapsis_infra.projects.discovery import discover, local_projects, remote_catalog
from sinapsis_infra.projects.application import Application, application_request, application_result
from sinapsis_infra.provisioning.resolution import split_packages
from sinapsis_infra.provisioning.indexes import index_url
from sinapsis_infra.core.models import Acceleration, Backend, Capability, ProvisionRequest
from sinapsis_infra.provisioning.planner import resolve
from sinapsis_infra.provisioning.storage import Store
from sinapsis_infra.provisioning.cache import cache_info, clean, prune
from sinapsis_infra.presentation import BrandedParser, render_runtimes


def add_request_options(parser: argparse.ArgumentParser, *, advanced: bool = False) -> None:
    """Add shared plan and provision options."""
    parser.add_argument("--backend", choices=tuple(Backend), default=Backend.AUTO)
    parser.add_argument("--acceleration", "--accelerator", choices=tuple(Acceleration), default=None)
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--cuda-version", default=AUTO, help="CUDA major.minor or auto (default)")
    parser.add_argument(
        "--deps", action="append", default=[], help="Comma-separated capabilities; auto discovery is additive"
    )
    parser.add_argument(
        "--sinapsis-packages",
        action="append",
        default=[],
        help="Published Sinapsis requirements; repeat or separate package names with commas",
    )
    parser.add_argument(
        "--protocol",
        action="append",
        default=None,
        metavar="EXTRAS",
        help=f"Protocol extras (comma-separated or repeated): {', '.join(ProtocolExtra)}. "
        "Overrides demo metadata; agent demos without a declaration default to all.",
    )
    parser.add_argument(
        "--extra-index-url",
        action="append",
        default=[],
        metavar="HTTPS_URL",
        help="Append a trusted user registry after the Sinapsis and PyPI registries",
    )
    parser.add_argument(
        "--internal", action="store_true", help="Enable restricted Sinapsis registries using sinx-cloud credentials"
    )
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument(
        "--editable", action="store_true", help="Install the selected local project in editable mode (venv only)"
    )
    parser.add_argument("--allow-source-build", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--metadata", action="append", default=[], metavar="PYPROJECT")
    parser.add_argument(
        "--no-discovery",
        action="store_true",
        help="Use explicit infrastructure without requiring local package declarations",
    )
    parser.add_argument(
        "--example-file", "--source", type=Path, help="Local pyproject.toml containing example definitions"
    )
    parser.add_argument("--example", help="Example name in --example-file")
    parser.add_argument("--variant")
    parser.add_argument("--llama-version", default=None, help="Standalone llama.cpp release tag")
    parser.add_argument("--name")
    parser.add_argument("--service-accelerator", action="append", default=[], metavar="SERVICE=ACCELERATOR")
    parser.add_argument("--no-build", action="store_true", help="Disallow custom Docker builds")
    parser.add_argument("--refresh", action="store_true", help="Re-resolve upstream infrastructure and dependencies")
    parser.add_argument("--dry-run", action="store_true", help="Resolve without installing")
    parser.add_argument("example_name", nargs="?", metavar="EXAMPLE")
    parser.add_argument("variant_name", nargs="?", metavar="VARIANT")
    parser.add_argument("--ref", help="Official remote catalog branch, tag or commit")
    parser.add_argument("--help-all", action="help", help="Show all options")
    if not advanced:
        hide_advanced(parser, {"help", "help_all", "dry_run", "example_name", "variant_name", "protocol"})


def hide_advanced(parser: argparse.ArgumentParser, visible: set[str]) -> None:
    """Suppress advanced help only; keep every argument accepted by argparse."""
    # argparse exposes no public action iteration API.
    for action in parser._actions:
        if action.dest not in visible:
            action.help = argparse.SUPPRESS


def add_global_options(parser: argparse.ArgumentParser, *, subcommand: bool = False, advanced: bool = False) -> None:
    """Accept shared options before or after a subcommand."""
    parser.add_argument(
        "--root",
        type=Path,
        default=argparse.SUPPRESS if subcommand else default_root(),
        help="Local state directory" if advanced else argparse.SUPPRESS,
    )
    parser.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS if subcommand else False)
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default=argparse.SUPPRESS if subcommand else "text",
        help="Output format" if advanced else argparse.SUPPRESS,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the local infrastructure CLI."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    option_arguments = arguments[: arguments.index("--")] if "--" in arguments else arguments
    advanced = "--help-all" in option_arguments
    parser = BrandedParser(prog="sinx-infra")
    parser.add_argument("--help-all", action="help", help="Show advanced options")
    add_global_options(parser, advanced=advanced)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect host and Docker daemon")
    install = commands.add_parser("install", help="Install optional runtimes in an existing venv")
    register_parsers(install, lambda runtime: add_global_options(runtime, subcommand=True, advanced=advanced))
    add_request_options(commands.add_parser("plan", help="Resolve a concrete profile"), advanced=advanced)
    add_request_options(commands.add_parser("provision", help="Create or reuse a local profile"), advanced=advanced)
    launch = commands.add_parser("launch", help="Provision and serve a local agent until Ctrl+C")
    add_request_options(launch, advanced=True)
    launch.add_argument(
        "-d", "--detach", action="store_true", help="Start in the background and wait for agent readiness"
    )
    launch.add_argument("--owner-id", type=lambda value: uuid.UUID(value).hex, help=argparse.SUPPRESS)
    launch.add_argument("--runtime-name", help=argparse.SUPPRESS)
    launch.add_argument(
        "--new-env", action="store_true", help="Start a separate runtime; reuse immutable cached artifacts"
    )
    launch.add_argument(
        "--local-wheel", action="store_true", help="Build and resolve a trusted local application wheel"
    )
    launch.add_argument(
        "--local-source",
        action="append",
        type=Path,
        default=[],
        help="Resolve an explicitly selected local Python project wheel",
    )
    launch.add_argument(
        "--sdk-source",
        type=Path,
        help="Use a trusted SDK checkout and its matching contracts, API and protocol in the hub monorepo",
    )
    commands.add_parser("ps", help="List managed demo runtimes and their containers")
    commands.add_parser("stop", help="Stop an owned demo runtime").add_argument("name")
    token = commands.add_parser("token", help="Copy a running demo's access token")
    token.add_argument("name")
    token.add_argument("--show", action="store_true", help="Explicitly reveal the token on stdout")
    for command in ("inspect", "verify"):
        commands.add_parser(command).add_argument("name")
    commands.add_parser("metadata", help="Validate local pyproject metadata").add_argument("path", type=Path)
    commands.add_parser("examples", help="List local example declarations").add_argument("path", type=Path)
    listing = commands.add_parser("list", help="Discover applications and package examples")
    listing.add_argument("--ref")
    listing.add_argument("--example-file", "--source", type=Path)
    info = commands.add_parser("info", help="Inspect an example and its variants")
    info.add_argument("example_name")
    info.add_argument("--example-file", "--source", type=Path)
    info.add_argument("--ref")
    run = commands.add_parser("run", help="Run a command in a verified local environment")
    run.add_argument("--help-all", action="help", help="Show all options")
    run.add_argument("--env", required=True)
    run.add_argument("argv", nargs=argparse.REMAINDER)
    cache = commands.add_parser("cache", help="Inspect or clean managed infrastructure cache")
    cache_commands = cache.add_subparsers(dest="cache_command", required=True)
    cache_commands.add_parser("info", help="Show cache locations and counts")
    pruning = cache_commands.add_parser("prune", help="Remove stale environment records")
    pruning.add_argument("--dry-run", action="store_true")
    cleaning = cache_commands.add_parser("clean", help="Preview or remove unused managed installations")
    cleaning.add_argument("--venvs", action="store_true")
    cleaning.add_argument("--runtimes", action="store_true")
    cleaning.add_argument("--all", action="store_true", help="Select both infrastructure namespaces")
    cleaning.add_argument("--yes", action="store_true", help="Apply cleanup; otherwise preview")
    for cache_parser in cache_commands.choices.values():
        add_global_options(cache_parser, subcommand=True, advanced=advanced)
    for command_parser in commands.choices.values():
        add_global_options(command_parser, subcommand=True, advanced=advanced)
    args = parser.parse_args(arguments)
    if args.command in {"plan", "provision", "launch"} and args.protocol is not None:
        try:
            args.protocol = protocol_extras(
                tuple(value.strip() for group in args.protocol for value in group.split(","))
            )
        except InfraError as exc:
            parser.error(str(exc))
    return args


def make_request(args: argparse.Namespace) -> ProvisionRequest:
    """Convert CLI values, preserving Python extras and version constraints."""
    try:
        deps = tuple(
            dict.fromkeys(
                Capability(value.strip())
                for group in args.deps
                for value in group.split(",")
                if value.strip() not in ("auto", "none", "")
            )
        )
    except ValueError as exc:
        raise InfraError(f"Unknown infrastructure capability: {exc}") from exc
    packages = split_packages(tuple(args.sinapsis_packages))
    acceleration = Acceleration(args.acceleration or Acceleration.AUTO)
    return ProvisionRequest(
        backend=Backend(args.backend),
        acceleration=acceleration,
        python=args.python,
        dependencies=deps,
        packages=packages,
        name=args.name,
        no_build=args.no_build,
        base_only=args.base_only,
        allow_source_build=args.allow_source_build,
        allow_cpu_fallback=args.allow_cpu_fallback,
        metadata_paths=tuple(args.metadata),
        packages_auto=not args.no_discovery,
        llama_version=args.llama_version or ProvisionRequest().llama_version,
        cuda_version=args.cuda_version,
        strict_llama_version=args.llama_version is not None,
        native_state_root=str(args.root),
        extra_index_urls=tuple(index_url(url) for url in args.extra_index_url),
        internal_indexes=args.internal,
        refresh=args.refresh,
    )


def service_overrides(values: list[str]) -> tuple[tuple[str, Acceleration], ...]:
    """Validate service-specific accelerator overrides."""
    result: dict[str, Acceleration] = {}
    for value in values:
        name, separator, accelerator = value.partition("=")
        if not separator or not name or name in result:
            raise InfraError(f"Expected one SERVICE=ACCELERATOR override per service: {value}")
        try:
            result[name] = Acceleration(accelerator)
        except ValueError as exc:
            raise InfraError(f"Invalid service accelerator: {accelerator}") from exc
    return tuple(result.items())


def example_data(example: Example) -> dict[str, object]:
    """Present schema-2 requirements using the public dependency vocabulary."""
    data = asdict(example)
    if example.schema_version == 2:
        data["dependencies"] = data.pop("packages")
    return data


def selected_application(args: argparse.Namespace, request: ProvisionRequest) -> Application | None:
    """Resolve positional and legacy example flags without changing legacy bare provisioning."""
    if args.example_name and args.example and args.example_name != args.example:
        raise InfraError("Conflicting positional example and --example")
    if args.variant_name and args.variant and args.variant_name != args.variant:
        raise InfraError("Conflicting positional variant and --variant")
    name = args.example_name or args.example
    variant = args.variant_name or args.variant
    # Preserve existing bare provision as a base-profile command. Infer only when
    # the nearest project actually contains a single example and no explicit base intent.
    if not name and not args.example_file and not args.ref:
        if variant and args.command != "launch":
            raise InfraError("Select an example before selecting a variant")
        if args.base_only or args.sinapsis_packages or args.deps or args.name or args.metadata or args.no_discovery:
            return None
        nearest = next(
            (
                p
                for p in local_projects(Path.cwd())
                if Path.cwd().resolve().is_relative_to(Path(p.path).parent) and p.examples
            ),
            None,
        )
        if nearest is None:
            return None
        names = {e.name for e in nearest.examples}
        if len(names) != 1:
            raise InfraError("Multiple examples in this project; select an example name")
        name = next(iter(names))
    if args.command == "launch" and args.editable and request.backend == Backend.AUTO:
        request = replace(request, backend=Backend.VENV)
    project = discover(name, args.example_file, args.ref, local_only=args.editable)
    if name is None:
        names = {e.name for e in project.examples}
        if len(names) != 1:
            raise InfraError("Select an example name")
        name = next(iter(names))
    example = select_variant(project.examples, name, variant)
    if args.command == "launch":
        from sinapsis_infra.launch.manager import launch_request

        request = launch_request(request, example)
    application = application_request(
        project,
        example,
        request,
        explicit_acceleration=args.acceleration is not None,
        service_accelerators=service_overrides(args.service_accelerator),
        llama_version=args.llama_version,
        editable=args.editable,
        protocol=args.protocol,
    )
    return application


def execute(args: argparse.Namespace, argv: list[str] | None = None) -> dict[str, object]:
    """Dispatch a command and return serializable results."""
    if args.command == "install":
        local = SubprocessRunner()
        return execute_install(args, local, detect_host(local))
    store = Store(args.root)
    if args.command == "cache":
        if args.cache_command == "info":
            return cache_info(store)
        if args.cache_command == "prune":
            return prune(store, dry_run=args.dry_run)
        return clean(store, venvs=args.venvs or args.all, runtimes=args.runtimes or args.all, yes=args.yes)
    if args.command in {"ps", "stop", "token"}:
        from sinapsis_infra.launch import control

        if args.command == "ps":
            return control.listing(store.root)
        if args.command == "stop":
            return control.stop(store.root, args.name)
        return control.token(store.root, args.name, show=args.show)
    runner = DockerSDKRunner()
    if args.command == "doctor":
        host = detect_host(runner)
        docker: object = None
        if host.docker_cli:
            try:
                docker = asdict(detect_docker(runner))
            except InfraError as exc:
                sinapsis_logger.warning("Docker unavailable: {}", exc)
                docker = {"error": str(exc)}
        return {
            "host": asdict(host),
            "docker": docker,
            "supported_accelerators": ["cpu", "cuda", "apple"],
            "capabilities": list(Capability),
        }
    if args.command == "list":
        if args.ref and args.example_file:
            raise InfraError("--ref and --example-file cannot be combined")
        projects = () if args.ref else local_projects(Path.cwd(), args.example_file)
        entries = [
            {"name": e.name, "variant": e.variant, "default": e.default, "kind": p.kind, "path": p.path}
            for p in projects
            for e in p.examples
        ]
        if entries or args.example_file:
            return {"examples": entries}
        revision, remote = remote_catalog(args.ref or "main")
        return {"revision": revision, "examples": remote}
    if args.command == "info":
        project = discover(args.example_name, args.example_file, args.ref)
        return {
            "kind": project.kind,
            "path": project.path,
            "revision": project.revision,
            "variants": [example_data(e) for e in project.examples if e.name == args.example_name],
        }
    if args.command == "examples":
        return {"examples": [example_data(example) for example in load_examples(args.path)]}
    if args.command == "metadata":
        return asdict(load_metadata(args.path))
    if args.command == "inspect":
        return asdict(store.inspect(args.name))
    if args.command == "verify":
        return asdict(verify_environment(runner, store, store.inspect(args.name)))
    request = make_request(args)
    application = selected_application(args, request)
    if args.command == "launch":
        if application is None:
            raise InfraError("Select an example or run inside its project directory")
        from sinapsis_infra.launch.manager import launch, prepare_application

        launch_manager = InfrastructureManager(runner, store)
        if not args.dry_run:
            if args.detach and args.owner_id is None:
                from sinapsis_infra.launch.control import detach

                return detach(application, store.root, argv if argv is not None else sys.argv[1:], new_env=args.new_env)
            return launch(
                application,
                launch_manager,
                new_env=args.new_env and args.owner_id is None,
                sdk=args.sdk_source,
                local_wheel=args.local_wheel,
                sources=tuple(args.local_source),
                owner_id=args.owner_id,
                copy=args.owner_id is None,
                name_override=args.runtime_name,
            )
        application = prepare_application(
            application, launch_manager, args.sdk_source, args.local_wheel, tuple(args.local_source)
        )
    if application is None and args.editable:
        raise InfraError("--editable requires a selected local example.")
    if application is None and args.service_accelerator:
        raise InfraError("--service-accelerator requires an example with a service")
    if application is not None:
        manager = None if args.command == "plan" or args.dry_run else InfrastructureManager(runner, store)
        return application_result(application, runner, manager)
    if args.protocol is not None:
        request = replace(
            request, example_requirements=(*request.example_requirements, protocol_requirement(args.protocol))
        )
    if args.command == "plan" or args.dry_run:
        plan = resolve(runner, request)
        return {"fingerprint": plan.fingerprint, "plan": asdict(plan)}
    return asdict(InfrastructureManager(runner, store).provision(request))


def report_detached_failure(args: argparse.Namespace, message: str) -> None:
    """Send a bounded launcher error to the waiting parent, not raw tracebacks."""
    if args.command == "launch" and args.owner_id and args.runtime_name:
        from sinapsis_infra.launch.control import write_failure

        try:
            write_failure(Store(args.root).root, args.runtime_name, args.owner_id, message)
        except (InfraError, OSError):
            sinapsis_logger.warning("Could not publish detached startup diagnostic")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI with consistent error codes and optional diagnostic logging."""
    args = parse_args(argv)
    # The CLI owns its diagnostic sink; stdout remains reserved for command results.
    sinapsis_logger.remove()
    sinapsis_logger.add(sys.stderr, level="DEBUG" if args.verbose else "INFO", diagnose=False, backtrace=False)
    try:
        enforce_python_floor()
        if args.command == "run":
            store = Store(args.root)
            argv = tuple(args.argv[1:] if args.argv[:1] == ["--"] else args.argv)
            return run_environment(DockerSDKRunner(), store, store.inspect(args.env), argv)
        result = execute(args, argv)
    except (InfraError, OSError) as exc:
        sinapsis_logger.error("{}", exc)
        report_detached_failure(args, str(exc))
        if args.verbose:
            for frame in exception_frames(exc):
                sinapsis_logger.debug("{}", frame)
        return 1
    except KeyboardInterrupt:
        sinapsis_logger.warning("Interrupted")
        return 130
    except Exception as exc:
        # CLI boundary: preserve actionable import diagnostics and safe stack
        # locations, not raw exception messages that may contain credentials.
        sinapsis_logger.error("{} failed: {}", args.command.capitalize(), exception_summary(exc))
        report_detached_failure(args, exception_summary(exc))
        if args.verbose:
            for frame in exception_frames(exc):
                sinapsis_logger.debug("{}", frame)
        return 1
    if args.command == "token" and args.show and args.format == "text":
        sys.stdout.write(str(result["token"]) + "\n")
        return 0
    if args.command == "ps" and args.format == "text":
        render_runtimes(result)
        return 0
    # Text currently uses pretty JSON for easy copy/paste; JSON is compact for automation.
    sys.stdout.write(json.dumps(result, indent=2 if args.format == "text" else None, sort_keys=True) + "\n")
    return 0
