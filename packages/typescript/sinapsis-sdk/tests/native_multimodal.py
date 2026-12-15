"""Verify the new SDK constructors against installed Sinapsis core and protocol."""

import base64
import subprocess
from pathlib import Path

import numpy as np
from sinapsis.data_transport import DataContainer
from sinapsis_protocol import deserialize_data_container


def test_native_multimodal() -> None:
    """Decode a real mixed TypeScript payload through the Python protocol."""
    root = Path(__file__).resolve().parents[1]
    script = """
import { composeDataContainer, createAudioPacket, createBinaryPacket, createImagePacket,
  createLLMConversationPacket, createTextPacket, createTimeSeriesPacket, dataFrameFromRows,
  serializeDataContainer, toBase64 } from './dist/index.js';
const frame = await dataFrameFromRows([{ amount: 2 }, { amount: 3 }]);
const container = composeDataContainer([
  createTextPacket('mixed'), createImagePacket(Uint8ClampedArray.of(1, 2, 3, 255), 1, 1),
  createAudioPacket(Float32Array.of(-0.5, 0.5), 16000), createBinaryPacket(Uint8Array.of(1, 2)),
  createTimeSeriesPacket([1, 2, 3]), createLLMConversationPacket('question'), frame,
], { task: 'compare' });
console.log(toBase64(serializeDataContainer(container)));
"""
    encoded = subprocess.check_output(["node", "--input-type=module", "-e", script], cwd=root, text=True).strip()
    container = deserialize_data_container(base64.b64decode(encoded))
    assert isinstance(container, DataContainer)
    assert container.texts[0].content == "mixed"
    np.testing.assert_array_equal(container.images[0].content, np.array([[[3, 2, 1]]], dtype=np.uint8))
    np.testing.assert_allclose(container.audios[0].content, np.array([-0.5, 0.5], dtype=np.float32))
    assert container.audios[0].sample_rate == 16000
    assert container.binary_data[0].content == b"\x01\x02"
    np.testing.assert_allclose(container.time_series[0].content, [1, 2, 3])
    assert container.llm_conversations[0].content == "question"
    assert container.data_frames[0].content["amount"].tolist() == [2, 3]
    assert container.generic_data["task"] == "compare"


if __name__ == "__main__":
    test_native_multimodal()
