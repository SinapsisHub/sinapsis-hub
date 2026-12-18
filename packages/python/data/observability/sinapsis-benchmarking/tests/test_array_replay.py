"""Verify replay with new packets and immutable cached numerical content."""

from pathlib import Path

import numpy as np
import pytest

from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis.template import TemplateMetadata
from sinapsis_benchmarking.templates import NumpyArrayPacketInput


def make_reader(path: Path, *, copy_on_read: bool) -> NumpyArrayPacketInput:
    """Create a cached fixture reader."""
    return NumpyArrayPacketInput({
        "metadata": TemplateMetadata(template_instance_name="Read", agent_name="test"),
        "sources": [{"path": str(path), "key": "image", "collection": "images"}],
        "cache_arrays": True,
        "copy_on_read": copy_on_read,
    })


@pytest.mark.parametrize("copy_on_read", [True, False])
def test_replay_cache_lifecycle(tmp_path: Path, copy_on_read: bool) -> None:
    """Replay a stable snapshot and reload only after reset or shutdown."""
    path = tmp_path / "fixture.npz"
    values = np.ones((1, 2), dtype=np.float32)
    np.savez_compressed(path, image=values)
    reader = make_reader(path, copy_on_read=copy_on_read)

    first = reader.execute(DataContainer()).images[0]
    original_array = first.content
    assert np.array_equal(original_array, values)
    if copy_on_read:
        first.content[:] = 7
    else:
        assert not original_array.flags.writeable
        with pytest.raises(ValueError):
            original_array[:] = 7
        with pytest.raises(ValueError):
            original_array.setflags(write=True)
        first.content = np.zeros_like(values)

    np.savez_compressed(path, image=values * 2)
    unrelated = TextPacket(content="preserve")
    existing = ImagePacket(content=values * 3)
    container = DataContainer(images=[existing], texts=[unrelated])
    assert reader.execute(container) is container
    assert container.images[0] is existing
    second = container.images[1]
    assert second is not first
    assert container.texts[0] is unrelated
    assert not container.generic_data
    np.testing.assert_array_equal(second.content, values)
    assert np.shares_memory(second.content, original_array) is not copy_on_read

    reader.reset_state()
    np.testing.assert_array_equal(reader.execute(DataContainer()).images[0].content, values * 2)
    np.savez_compressed(path, image=values * 4)
    reader._shut_down()
    np.testing.assert_array_equal(reader.execute(DataContainer()).images[0].content, values * 4)


def test_source_change_reloads_snapshot(tmp_path: Path) -> None:
    """Reconfiguration must not continue replaying the old file."""
    initial = tmp_path / "first.npz"
    replacement = tmp_path / "second.npz"
    np.savez_compressed(initial, image=np.ones(2))
    np.savez_compressed(replacement, image=np.zeros(2))
    reader = make_reader(initial, copy_on_read=False)
    np.testing.assert_array_equal(reader.execute(DataContainer()).images[0].content, 1)
    reader.attributes.sources[0].path = replacement
    np.testing.assert_array_equal(reader.execute(DataContainer()).images[0].content, 0)
