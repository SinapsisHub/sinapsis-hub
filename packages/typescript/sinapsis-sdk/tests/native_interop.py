"""Run with the real Sinapsis core and protocol installed, after npm run build."""
import base64
import json
import subprocess
from pathlib import Path

import numpy as np
from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis_protocol import deserialize_data_container, serialize_data_container

root = Path(__file__).resolve().parents[1]
source = DataContainer(texts=[TextPacket(content="Python → TypeScript")], images=[ImagePacket(content=np.zeros((2, 3, 3), dtype=np.uint8))])
encoded = base64.b64encode(serialize_data_container(source)).decode()
script = """
import {deserializeDataContainer, serializeDataContainer, createDataContainer, createTextPacket, createImagePacket, toBase64} from './dist/index.js';
const value = deserializeDataContainer(Uint8Array.from(Buffer.from(process.argv[1], 'base64')));
if (value.fields.texts[0].fields.content !== 'Python → TypeScript') throw Error('Incorrect native text');
const image = createImagePacket(new Uint8ClampedArray([1, 2, 3, 255]), 1, 1);
console.log(JSON.stringify({ pythonName: value.name, js: toBase64(serializeDataContainer(createDataContainer({texts:[createTextPacket('TypeScript → Python')], images:[image]}))) }));
"""
result = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", script, encoded], cwd=root, text=True))
restored = deserialize_data_container(base64.b64decode(result["js"]))
assert isinstance(restored, DataContainer)
assert restored.texts[0].content == "TypeScript → Python"
assert np.array_equal(restored.images[0].content, np.array([[[3, 2, 1]]], dtype=np.uint8))
print("Native Python ↔ TypeScript packet interoperability passed")
