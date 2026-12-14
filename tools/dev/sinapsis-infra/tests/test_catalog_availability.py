"""Remote discovery reports publication and connectivity errors distinctly."""

import json
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra import cli
from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.projects import discovery

SHA = "a" * 40
HUB = Path(__file__).resolve().parents[1] / "examples/schema2"


def test_missing_catalog_has_publication_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "remote_revision", lambda _ref: SHA)
    monkeypatch.setattr(discovery, "fetch", Mock(side_effect=discovery.MetadataNotFoundError("HTTP 404")))
    with pytest.raises(MetadataError, match="catalog is not published.*generate_catalog.py"):
        discovery.remote_catalog()


def test_missing_ref_is_not_missing_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "fetch", Mock(side_effect=discovery.MetadataNotFoundError("HTTP 404")))
    with pytest.raises(MetadataError, match="Cannot resolve public repository.*--ref"):
        discovery.remote_revision("unknown")


@pytest.mark.parametrize(
    "code,expected", [(404, "not found"), (403, "rate-limited"), (429, "rate-limited"), (500, "Cannot fetch")]
)
def test_http_errors(monkeypatch: pytest.MonkeyPatch, code: int, expected: str) -> None:
    url = f"{discovery.RAW}/{SHA}/{discovery.CATALOG}"
    monkeypatch.setattr(
        discovery.urllib.request,
        "urlopen",
        Mock(side_effect=urllib.error.HTTPError(url, code, "test error", None, None)),
    )
    with pytest.raises(MetadataError, match=expected):
        discovery.fetch(url)


def test_invalid_catalog_not_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "remote_revision", lambda _ref: SHA)
    monkeypatch.setattr(discovery, "fetch", Mock(return_value=json.dumps({}).encode()))
    with pytest.raises(MetadataError, match="Unsupported or invalid public catalog"):
        discovery.remote_catalog()


def test_local_list_works_without_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(HUB)
    fetch = Mock(side_effect=AssertionError("Unexpected remote request"))
    monkeypatch.setattr(cli, "remote_catalog", fetch)
    result = cli.execute(cli.parse_args(["list"]))
    assert result["examples"]
    fetch.assert_not_called()
