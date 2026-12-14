 # Universal Data Transport (UDT)

## 1. Purpose

**Universal Data Transport (UDT)** defines how data is represented, serialized, and exchanged across the Sinapsis ecosystem.

UDT provides a universal data contract between components and system boundaries without requiring every component to understand every concrete payload representation.

The central principle is:

> **Standardize the container. Optimize the payload.**

UDT standardizes the structure surrounding data while allowing individual payloads to use representations appropriate to their type and performance requirements.

UDT is concerned with **data representation and exchange**. It does not define how agents are composed or how templates execute. Those concerns belong to the Agent Model and Template Model.

---

## 2. Conceptual Model

The UDT model is:

```text
DataContainer
    │
    ├── DataPacket
    │      └── Payload
    │
    └── metadata / semantics
```

When data crosses a system boundary:

```text
DataContainer
      │
      ▼
Serialization
      │
      ▼
Wire Envelope
      │
      ▼
Wire Format
      │
      ▼
Transport
      │
      ▼
Wire Format
      │
      ▼
Deserialization
      │
      ▼
DataContainer
```

The semantic data model remains a `DataContainer`; the wire representation is an exchange representation of that model.

---

## 3. DataContainer

`DataContainer` is the universal root data structure of UDT.

It provides a common boundary for data moving between Sinapsis components. A container may hold zero or more typed packets and associated metadata.

Conceptually:

```python
DataContainer(
    images=[...],
    audios=[...],
    texts=[...],
    files=[...],
    data_frames=[...],
    generic_data=[...],
    ...
)
```

The concrete packet collections are defined by the Sinapsis data model. UDT does not require every payload to use the same internal representation.

An empty `DataContainer` is a valid value and may be represented using a compact wire sentinel.

---

## 4. DataPacket

A `DataPacket` is a typed unit of data contained by a `DataContainer`.

Packets provide structure around a payload and may contain metadata, identifiers, annotations, provenance, or other packet-specific fields.

A simplified model is:

```text
DataPacket
    ├── content
    ├── metadata
    └── packet-specific fields
```

The `content` field is the payload.

Packets may be nested inside other dataclasses or packet structures. Serialization therefore operates recursively over the complete data tree.

---

## 5. Payload

A **Payload** is the actual content represented by a packet.

Examples include:

- NumPy arrays
- PyTorch tensors
- images
- audio bytes
- dataframes
- strings
- files
- paths
- structured application objects
- protobuf messages
- other explicitly registered representations

UDT does not require all payloads to use MessagePack-native structures.

Instead, payloads can use specialized **payload codecs**.

---

## 6. Payload Codecs

A payload codec defines how a particular payload representation is encoded and decoded.

Examples:

| Payload | Typical representation |
|---|---|
| NumPy array | raw binary + shape/dtype metadata |
| PyTorch tensor | raw tensor bytes + tensor metadata |
| DataFrame | Arrow IPC |
| Binary data | MessagePack binary or artifact |
| Structured custom object | protobuf or another explicit codec |
| File | artifact reference |

A codec is an implementation mechanism for a payload. It is not a second top-level UDT protocol.

### Protobuf

Protobuf is therefore used as a **payload codec** when a structured object benefits from a schema-driven binary representation.

For example:

```text
DataContainer
    └── CustomPacket
          └── content
                └── protobuf bytes
```

The protobuf bytes are carried as binary payload data by the UDT wire representation.

UDT does not define a specialized protobuf-based top-level exchange format for agents.

---

## 7. Data Semantics

UDT data semantics describe what data represents and how it may be interpreted.

Examples include:

- packet type
- payload type
- source
- identifiers
- annotations
- timestamps
- provenance
- relationships between packets
- application-specific metadata

Semantics belong to the data model rather than to the underlying transport mechanism.

UDT should preserve the information required to reconstruct the semantic `DataContainer` after exchange.

---

## 8. Exchange

An **Exchange** is the movement of a `DataContainer` across a system boundary.

Examples include:

- process boundaries
- service boundaries
- network connections
- queues
- persisted messages
- remote execution
- storage-backed communication

An exchange may use any transport capable of carrying the serialized wire representation.

The exchange operation is conceptually:

```text
DataContainer
      ↓
serialize
      ↓
wire bytes
      ↓
transport
      ↓
wire bytes
      ↓
deserialize
      ↓
DataContainer
```

---

## 9. Wire Format

The **Wire Format** is the serialized representation used to exchange a `DataContainer`.

The initial Sinapsis implementation uses **MessagePack** as the generic framing representation.

MessagePack provides:

- compact binary encoding
- maps and arrays
- binary blobs
- extension types
- broad language support

The wire format should remain independent from any particular transport.

For example:

```text
MessagePack
    ↓
TCP
```

or:

```text
MessagePack
    ↓
message queue
```

or:

```text
MessagePack
    ↓
HTTP
```

The transport carries the wire representation; it does not define the data model.

---

## 10. Wire Envelope

The outer wire envelope identifies the protocol and its version.

A conceptual envelope is:

```python
{"protocol": "sinapsis-data", "major": 1, "minor": 0, "kind": "container", "payload": ...}
```

The envelope provides enough information for a receiver to determine how the serialized representation should be interpreted.

### Versioning

UDT uses explicit protocol versioning.

The initial protocol is:

```text
protocol: sinapsis-data
major: 1
minor: 0
```

Major versions represent incompatible wire changes.

Minor versions represent compatible additions or extensions where possible.

Implementations must reject unsupported major versions rather than attempting to guess their meaning.

---

## 11. Dataclass Representation

Structured dataclasses are represented using stable wire type names rather than relying on Python's runtime representation as the protocol contract.

A conceptual representation is:

```python
{"__type__": "dataclass", "version": 1, "name": "stable-wire-name", "fields": {...}}
```

This allows the Python implementation to evolve independently of the wire contract.

Implementations should maintain an explicit registry of supported wire types.

Unknown or untrusted wire types should not result in arbitrary Python imports or object construction.

---

## 12. Recursive Serialization

Serialization is recursive.

Every field of a `DataContainer`, packet, or nested dataclass is inspected and represented according to its type.

Conceptually:

```text
DataContainer
    ↓
dataclass fields
    ↓
nested packet
    ↓
packet fields
    ↓
payload
    ↓
payload codec
```

This allows a container such as:

```python
DataContainer(images=[ImagePacket(content=array, annotations=...)])
```

to be serialized without requiring the caller to manually serialize individual fields.

---

## 13. Binary Payloads and Artifacts

Not all payloads should be embedded directly in the wire message.

UDT distinguishes between:

```text
inline payload
```

and:

```text
artifact payload
```

Small values may be embedded directly in the wire message.

Large values may be stored externally and represented by an artifact reference.

A conceptual artifact reference is:

```python
{"artifact_id": "...", "size": 12345678, "sha256": "...", "mime_type": "...", "uri": "..."}
```

This prevents large payloads from unnecessarily expanding the message envelope.

---

## 14. ArtifactStore

An `ArtifactStore` abstracts external payload storage.

The wire protocol should not depend on whether artifacts are stored in:

- local files
- object storage
- cloud storage
- a database
- a remote artifact service
- another storage backend

Conceptually:

```python
class ArtifactStore:
    put_bytes(...)
    put_file(...)
    open(...)
    delete(...)
```

The protocol carries the artifact reference; the storage implementation determines how the referenced bytes are managed.

---

## 15. Integrity

Payloads and artifacts may include SHA-256 integrity hashes.

For example:

```text
payload
   ↓
SHA-256
   ↓
integrity metadata
```

A receiver can verify that the retrieved bytes match the representation described by the wire message.

Integrity verification is particularly important for externally stored artifacts.

---

## 16. Resource Limits

A production UDT implementation must treat deserialization as a resource-sensitive operation.

Implementations should support configurable limits such as:

- maximum packet size
- maximum inline payload size
- maximum array size
- maximum collection length
- maximum string size
- maximum nesting depth

For typed binary arrays, implementations should validate that:

```text
product(shape) × dtype_size == payload_size
```

before allocating memory.

These controls prevent malformed or hostile input from causing excessive allocation or recursion.

---

## 17. Security

UDT implementations must not implicitly deserialize arbitrary Python objects.

In particular:

- arbitrary pickle payloads should not be accepted by default;
- wire data must not cause unrestricted Python imports;
- supported dataclass types should come from an explicit trusted registry;
- payload codecs must be explicitly registered;
- resource limits should be applied before large allocations.

A type being present in Python does not automatically make it a valid UDT wire type.

---

## 18. Unsupported Types

Unknown Python objects are not automatically serialized.

A payload type must have an explicit representation or registered codec.

This makes serialization failures visible instead of silently producing unsafe or unstable representations.

A custom object can be supported by registering a payload codec or a trusted dataclass wire type.

---

## 19. Transport Independence

UDT is independent of the transport mechanism.

The same wire representation may be carried through:

```text
HTTP
gRPC
TCP
WebSocket
message queues
shared files
object storage
in-process buffers
```

The transport answers:

> How do these bytes move?

UDT answers:

> What do these bytes represent?

---

## 20. Relationship to Agents and Templates

Agents and Templates operate on `DataContainer` objects.

UDT defines:

> **what the data is and how it can be represented and exchanged.**

The Agent Model defines:

> **how Templates are organized into a declarative computation graph.**

The Template Model defines:

> **how an individual Template consumes and produces DataContainers.**

The boundary is therefore:

```text
Agent
  ↓
Template Graph
  ↓
DataContainer
  ↓
UDT
  ↓
Wire Format
  ↓
Transport
```

UDT does not define graph execution, branching, template scheduling, or template ownership semantics.

Those belong to the Agent and Template specifications.

---

## 21. Design Principle

The central UDT design principle is:

> **Standardize the container. Optimize the payload.**

The universal contract is the `DataContainer`.

The payload representation is selected according to the needs of the data.

This allows a single system-wide exchange model while preserving efficient representations for arrays, tensors, dataframes, binary data, files, and specialized structured payloads.
