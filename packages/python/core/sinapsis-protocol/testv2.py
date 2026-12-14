from __future__ import annotations

import gc
import tempfile
import time
from pathlib import Path

import torch
from sinapsis.data_transport import DataContainer, ImagePacket

from sinapsis_protocol import serialize_data_container
from sinapsis_protocol.artifacts import LocalArtifactStore


def timed(label: str, fn):
    print(f"\n{'=' * 70}")
    print(label)
    print("=" * 70)

    gc.collect()

    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start

    print(f"Elapsed: {elapsed:.3f} s")
    return result, elapsed


def make_container(shape):
    tensor = torch.randn(*shape)

    return DataContainer(generic_data={"nested": ImagePacket(content=ImagePacket(content=tensor))})


def main():
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    # ------------------------------------------------------------------
    # 1. Small tensor: establish baseline
    # ------------------------------------------------------------------

    small = make_container((1024, 1024))

    packet_small, _ = timed("1. Small nested tensor: 1024 x 1024", lambda: serialize_data_container(small))

    print("Small serialization result:", type(packet_small))

    # ------------------------------------------------------------------
    # 2. Large tensor WITHOUT ArtifactStore
    #
    # This is intentionally the expensive case.
    # Uncomment only if you want to measure inline serialization.
    # ------------------------------------------------------------------

    large = make_container((8222, 8222))

    tensor_bytes = 8222 * 8222 * 4
    print(f"\nLarge tensor payload: {tensor_bytes / 1024**2:.2f} MiB")

    # Uncomment this block if you specifically want to test
    # the current inline path.
    #
    # packet_large, _ = timed(
    #     "2. Large nested tensor WITHOUT ArtifactStore",
    #     lambda: serialize_data_container(large),
    # )

    # ------------------------------------------------------------------
    # 3. Large tensor WITH ArtifactStore
    #
    # This is the important test.
    # The serialized wire representation should contain an ArtifactRef
    # rather than a ~258 MiB inline payload.
    # ------------------------------------------------------------------

    with tempfile.TemporaryDirectory(prefix="sinapsis-protocol-") as tmp:
        artifact_dir = Path(tmp)

        store = LocalArtifactStore(root=artifact_dir, username="test-user", agent_id="test-agent-id")

        packet_large, elapsed = timed(
            "3. Large nested tensor WITH LocalArtifactStore",
            lambda: serialize_data_container(large, artifact_store=store),
        )

        print(f"Artifact directory: {artifact_dir}")

        files = list(artifact_dir.rglob("*"))
        files = [p for p in files if p.is_file()]

        print(f"Artifacts created: {len(files)}")

        for path in files:
            print(f"  {path.name}: {path.stat().st_size / 1024**2:.2f} MiB")

        # ------------------------------------------------------------------
        # 4. Deserialize the artifact-backed result
        # ------------------------------------------------------------------

        from sinapsis_protocol import deserialize_data_container

        restored, deserialize_elapsed = timed(
            "4. Deserialize artifact-backed container",
            lambda: deserialize_data_container(packet_large, artifact_store=store),
        )

        print("Restored type:", type(restored))

        restored_tensor = restored.generic_data["nested"].content.content

        print("Restored tensor:", type(restored_tensor))
        print("Restored shape:", tuple(restored_tensor.shape))
        print("Restored dtype:", restored_tensor.dtype)

        # ------------------------------------------------------------------
        # 5. Verify contents
        # ------------------------------------------------------------------

        original_tensor = large.generic_data["nested"].content.content

        equal, verify_elapsed = timed(
            "5. Verify tensor equality", lambda: torch.equal(original_tensor, restored_tensor)
        )

        print("Tensor equal:", equal)

        if not equal:
            raise RuntimeError("Round-trip tensor contents differ!")

        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Large serialization:   {elapsed:.3f} s")
        print(f"Large deserialization: {deserialize_elapsed:.3f} s")
        print(f"Equality check:        {verify_elapsed:.3f} s")


if __name__ == "__main__":
    main()
