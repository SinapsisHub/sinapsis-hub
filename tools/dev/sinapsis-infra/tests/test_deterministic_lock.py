"""Lock provenance must not make temporary workspaces part of image identity."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target
from sinapsis_infra.provisioning import resolution
from sinapsis_infra.runtimes.spec import ProviderSpec


def test_temporary_lock_paths_do_not_change_fingerprint(monkeypatch) -> None:
    """Keep index annotations, but exclude uv's dependency-path annotations."""
    sources = []
    index = "https://pypi.org/simple/"
    stable = f"demo==1.0 --hash=sha256:{'a' * 64}\n    # from {index}\n"

    def compile_lock(runner, args, entries, **kwargs):
        source = Path(args[args.index("compile") + 1])
        sources.append(source)
        assert source.is_file()
        assert "--emit-index-annotation" in args
        output = stable if "--no-annotate" in args else stable + f"    # via -r {source}\n"
        return CommandResult(0, output, "")

    monkeypatch.setattr(resolution, "registry_command", compile_lock)
    target = Target("linux", "amd64")
    plan = ProvisionPlan(Backend.DOCKER, Acceleration.CPU, target, "3.13", "0.10.0", "recipe")
    locks = [resolution.lock_requirements(Mock(), ("demo",), ProviderSpec(), "3.13", target) for _ in range(2)]
    assert sources[0] != sources[1]
    assert locks == [stable, stable]
    assert replace(plan, lock=locks[0]).fingerprint == replace(plan, lock=locks[1]).fingerprint
