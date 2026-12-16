from sinapsis.data_transport import DataContainer, DataFramePacket


def select_packet(container: DataContainer, source: str | None, index: int) -> DataFramePacket:
    """Select a DataFramePacket from a container by ``source`` when given, else by position.

    Args:
        container (DataContainer): Container to select from.
        source (str | None): Packet ``source`` to match. When None, ``index`` is used.
        index (int): Positional fallback within ``container.data_frames``.

    Returns:
        DataFramePacket: The selected packet.

    Raises:
        ValueError: If no packet matches the source, or the index is out of range.
    """
    if source is not None:
        for packet in container.data_frames:
            if packet.source == source:
                return packet
        available = [p.source for p in container.data_frames]
        raise ValueError(
            f"No DataFramePacket with source '{source}'. Available sources: {available}"
        )
    try:
        return container.data_frames[index]
    except IndexError as err:
        raise ValueError(
            f"Expected a DataFramePacket at index {index}, found {len(container.data_frames)} data frame(s)."
        ) from err
