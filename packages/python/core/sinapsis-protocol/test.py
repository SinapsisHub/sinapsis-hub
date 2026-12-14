if __name__ == "__main__":
    import torch
    from sinapsis.data_transport import BinaryPacket, DataContainer, ImagePacket

    from sinapsis_protocol import deserialize_data_container, serialize_data_container

    d = DataContainer(
        # images=[
        # ImagePacket(content=np.ndarray((3,100,100)))
        binary_data=[BinaryPacket(content="some/file.pt")],
        # texts=[TextPacket(content="some str")]
        generic_data={"some_nested_class": ImagePacket(content=ImagePacket(content=torch.randn(2222, 2222)))},
        # ]
    )
    # d= DataContainer( )
    print(f"d: {d}")

    packet = serialize_data_container(
        d
        # artifact_store=LocalArtifactStore("/staging", "my_test-user", "test-agentid")
    )
    print(f"len(d): {len(packet)}, {packet[:100]}")

    # raw = msgpack.unpackb(packet, raw=False, strict_map_key=False)
    # print(f"raw: {raw}")

    # assert raw["protocol"] == "sinapsis-data"
    # assert raw["kind"] == "container"
    # assert raw["payload"]["__type__"] == "dataclass"

    restored = deserialize_data_container(packet)
    print(f" restored: {restored}")

    # sys.exit(main())
