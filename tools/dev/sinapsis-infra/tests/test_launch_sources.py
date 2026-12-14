"""Development sources use wheel metadata, never copied Python modules."""

from pathlib import Path

from sinapsis_infra.projects.wheels import runtime_sources


def test_runtime_sources(tmp_path: Path) -> None:
    """Discover only the explicitly supported checkout companions."""
    python = tmp_path / "packages/python"
    sdk = python / "sdk/sinapsis-sdk"
    contracts = sdk.parent / "sinapsis-contracts"
    api = python / "api/sinapsis-api"
    cli = python / "cli/sinapsis-cli"
    unrelated = python / "other/unrelated"
    for project in (sdk, contracts, api, cli, unrelated):
        project.mkdir(parents=True)
        (project / "pyproject.toml").touch()
    assert runtime_sources(sdk) == (sdk, contracts, api, cli)
