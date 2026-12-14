"""Run complete local provisioning profiles on real hardware; downloads can be large."""

import argparse
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Scenario:
    """One complete provisioning and verification case."""

    name: str
    deps: str = ""
    packages: str = ""
    acceleration: str | None = None


def scenarios(acceleration: str, apps: bool) -> tuple[Scenario, ...]:
    """Select representative profiles, including independent and combined providers."""
    cases = [
        Scenario("minimal", acceleration="cpu"),
        Scenario("torch", "torch"),
        Scenario("llama-bindings", "llama-cpp-python"),
        Scenario("llama-server", "llama-server"),
        Scenario("torch-llama", "torch,llama-cpp-python"),
    ]
    if acceleration == "cuda":
        cases.extend(
            (
                Scenario("gpu-access"),
                Scenario("cuda-runtime", "cuda-runtime"),
                Scenario("trt", "trt"),
                Scenario("torch-trt", "torch,trt"),
                Scenario("torch-tensorrt", "torch-trt"),
            )
        )
    if apps:
        cases.extend(
            (
                Scenario("easyocr", "torch", "sinapsis-easyocr"),
                Scenario(
                    "chatbots-easyocr",
                    "torch,trt" if acceleration == "cuda" else "torch",
                    "sinapsis-chatbots,sinapsis-easyocr",
                ),
                Scenario("bank-openai", packages="sinapsis-bank-reconciliation,sinapsis-openai", acceleration="cpu"),
                Scenario("bank-local", "llama-cpp-python", "sinapsis-bank-reconciliation,sinapsis-llama-cpp"),
            )
        )
    return tuple(cases)


def run_case(args: argparse.Namespace, case: Scenario) -> int:
    """Provision, verify and execute a trivial command in a named profile."""
    prefix = (sys.executable, "-m", "sinapsis_infra", "--root", args.root)
    name = f"acceptance-{args.backend}-{case.name}"
    command = [
        *prefix,
        "provision",
        "--backend",
        args.backend,
        "--acceleration",
        case.acceleration or args.acceleration,
        "--name",
        name,
    ]
    if (case.acceleration or args.acceleration) == "cuda":
        command.extend(("--cuda-version", args.cuda_version))
    if args.allow_source_build:
        command.append("--allow-source-build")
    if case.deps:
        command.extend(("--deps", case.deps))
    if case.packages:
        command.extend(("--sinapsis-packages", case.packages, "--no-discovery"))
    for invocation in (
        command,
        [*prefix, "verify", name],
        [*prefix, "run", "--env", name, "--", "python", "--version"],
    ):
        result = subprocess.run(invocation, check=False)
        if result.returncode:
            return result.returncode
    return 0


def main() -> int:
    """Run all selected cases, preserving failures in the final summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("docker", "venv"), required=True)
    parser.add_argument("--acceleration", choices=("cpu", "cuda", "apple"), required=True)
    parser.add_argument("--cuda-version", default="auto", help="CUDA major.minor or auto")
    parser.add_argument("--root", default=".acceptance-state")
    parser.add_argument("--apps", action="store_true", help="Also download and resolve real Sinapsis packages")
    parser.add_argument("--allow-source-build", action="store_true")
    parser.add_argument("--case", action="append", help="Run only named cases (repeatable)")
    args = parser.parse_args()
    if args.backend == "docker" and args.acceleration == "apple":
        parser.error("Apple GPU acceleration requires native venv")
    cases = scenarios(args.acceleration, args.apps)
    if args.case:
        unknown = set(args.case) - {case.name for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = tuple(case for case in cases if case.name in args.case)
    outcomes: dict[str, int] = {}
    for case in cases:
        print(f"\n=== {case.name} ===", flush=True)
        outcomes[case.name] = run_case(args, case)
    print("\nAcceptance summary")
    for name, status in outcomes.items():
        print(f"{name:24} {'PASS' if not status else f'FAIL ({status})'}")
    return int(any(outcomes.values()))


if __name__ == "__main__":
    sys.exit(main())
