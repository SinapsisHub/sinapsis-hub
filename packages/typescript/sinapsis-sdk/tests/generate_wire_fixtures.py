"""Wire-level fixture generation using Python msgpack, no core dependency.

These exercise the published wire shape; native_interop.py separately checks
real Sinapsis dataclasses and native serialization when core is installed.
"""
import base64
import json
import struct
from pathlib import Path

import msgpack


def packed(value):
    return msgpack.packb(value, use_bin_type=True)


def b64(value):
    return base64.b64encode(value).decode("ascii")


def envelope(kind, payload):
    return {"protocol": "sinapsis-data", "major": 1, "minor": 0, "kind": kind, "payload": payload}


container = {
    "__type__": "dataclass", "name": "sinapsis_core.data_containers.data_packet.DataContainer", "version": 1,
    "fields": {
        "texts": [{"__type__": "dataclass", "name": "sinapsis_core.data_containers.data_packet.TextPacket", "version": 1,
                   "fields": {"content": "Hello, 世界"}}],
        "generic_data": {"sample_bytes": b"\x00\xff", "counter": 2**60 + 1},
    },
}
metadata = {"version": 1, "stream_id": "fixture-stream", "cursor": 1, "created_ns": 1796800000000000001,
            "agent_id": "fixture-agent", "instance_id": "fixture-instance", "job_id": "fixture-job"}
event = packed(envelope("sse-envelope", {"event_type": "data", "errors": [], "data": container}))
frame = packed(metadata) + event
second = packed({**metadata, "cursor": 2}) + event
replay = struct.pack(">I", len(frame)) + frame + struct.pack(">I", len(second)) + second
fixtures = {"container": b64(packed(envelope("container", container))), "frame": b64(frame), "replay": b64(replay),
            "sentinel": b64(packed(msgpack.ExtType(42, b"\x01"))),
            "unsupported": b64(packed({**envelope("container", container), "major": 2}))}
Path(__file__).with_name("wire-fixtures.json").write_text(json.dumps(fixtures, indent=2) + "\n")
