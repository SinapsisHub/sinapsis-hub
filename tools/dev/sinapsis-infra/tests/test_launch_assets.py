import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.projects.assets import RAW, asset_path, stage
from sinapsis_infra.projects.discovery import Project
from sinapsis_infra.projects.examples import merge_example


class Assets(unittest.TestCase):
    def test_cache(self):
        example = merge_example(
            "a",
            "v",
            {"assets": ["a.txt"]},
            {"assets": ["dir/b"], "config": "a.yaml"},
            schema=2,
            infra={"enabled": True},
        )
        self.assertEqual(example.assets, ("a.txt", "dir/b"))
        sha = "a" * 40
        project = Project(f"{RAW}/{sha}/applications/a/pyproject.toml", "application", (example,), sha)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("sinapsis_infra.projects.assets.fetch", return_value=b"x") as get,
        ):
            root = Path(temp)
            for name in ("first", "second"):
                stage(project, example, root / "cache", root / name)
                self.assertEqual((root / name / "dir/b").read_bytes(), b"x")
            self.assertEqual(get.call_count, 3)
            get.assert_any_call(f"{RAW}/{sha}/applications/a/dir/b")

    def test_escaping(self):
        for bad in ("../x", "/absolute", "C:/a", "a/../../x", "a\\b", "a//b"):
            with self.assertRaises(MetadataError):
                asset_path(bad)


def test_archive_has_portable_directory_permissions(tmp_path):
    import io
    import tarfile

    from sinapsis_infra.launch.processes import archive

    nested = tmp_path / "examples" / "inference"
    nested.mkdir(parents=True)
    (nested / "agent.yaml").write_text("agent: {}")
    (nested / "unrelated.txt").write_text("not declared")
    with tarfile.open(fileobj=io.BytesIO(archive(tmp_path, ("examples/inference/agent.yaml",)))) as data:
        assert "examples/inference/unrelated.txt" not in data.getnames()
        assert data.getmember("examples/inference").mode == 0o755
        assert data.getmember("examples/inference/agent.yaml").mode == 0o444
        assert data.extractfile("examples/inference/agent.yaml").read() == b"agent: {}"


def test_missing_container_input_prevents_start(tmp_path):
    from unittest.mock import Mock

    import pytest

    from sinapsis_infra.core.errors import InfraError
    from sinapsis_infra.launch.processes import verify_container_inputs

    path = tmp_path / "examples" / "agent.yaml"
    path.parent.mkdir()
    path.write_text("agent: {}")
    container = Mock()
    container.get_archive.side_effect = RuntimeError("private detail")
    with pytest.raises(InfraError, match="/app/examples/agent.yaml") as result:
        verify_container_inputs(container, tmp_path, "api", ("examples/agent.yaml",))
    assert "private detail" not in str(result.value)
    container.get_archive.side_effect = None
    container.get_archive.return_value = (iter([b"archive"]), {"mode": 0o444, "size": path.stat().st_size})
    verify_container_inputs(container, tmp_path, "api", ("examples/agent.yaml",))
    container.get_archive.return_value = (iter([b"archive"]), {"mode": 0o400, "size": path.stat().st_size})
    with pytest.raises(InfraError, match="not readable"):
        verify_container_inputs(container, tmp_path, "api", ("examples/agent.yaml",))


def test_missing_declared_file_and_running_container(tmp_path):
    from unittest.mock import Mock

    import pytest

    from sinapsis_infra.core.errors import InfraError
    from sinapsis_infra.launch.processes import archive, verify_running_inputs

    name = "examples/inference/agent.yaml"
    with pytest.raises(InfraError, match=name):
        archive(tmp_path, (name,))
    container = Mock(short_id="actual-api-container")
    container.exec_run.return_value.exit_code = 1
    with pytest.raises(InfraError, match="/app/examples/inference/agent.yaml"):
        verify_running_inputs(container, "api", (name,))
    container.exec_run.assert_called_once_with(["test", "-f", "/app/examples/inference/agent.yaml"], workdir="/app")
