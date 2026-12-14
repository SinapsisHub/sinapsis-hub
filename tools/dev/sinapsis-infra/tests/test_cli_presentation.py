"""CLI presentation is branded and safe to redirect."""

import pytest

from sinapsis_infra.cli import parse_args


def test_help_uses_branding_without_ansi_when_redirected(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["launch", "--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "SINAPSIS CLI" in output
    assert "--detach" in output
    assert "\x1b[" not in output
