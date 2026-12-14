# Universal Data Transport

## Overview

**Universal Data Transport (UDT)** is the overarching architecture and specification for representing, moving, and exchanging data between Sinapsis agents and other compatible systems.

UDT is broader than serialization. It defines:

- the universal data model used by agents;
- the semantics of how data moves through agents and templates;
- the representation of typed data as `DataContainer` and `DataPacket` objects;
- the exchange of data between processes, services, and agents;
- the wire representation used when data crosses a transport boundary;
- payload codecs for efficiently representing specialized data;
- artifact handling for payloads that should not be embedded directly in a message.

> **Standardize the data model and exchange semantics. Optimize the representation of individual payloads.**

## The UDT Architecture

```text
┌──────────────────────────────────────────────────────────┐
│                 UNIVERSAL DATA TRANSPORT                 │
│                           UDT                            │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  DATA MODEL                                              │
│  ├── DataContainer                                       │
│  ├── DataPacket                                          │
│  └── Payload                                             │
│                                                          │
│  DATA SEMANTICS                                          │
│  ├── Agent inputs                                        │
│  ├── Agent outputs                                       │
│  ├── Templates                                           │
│  └── Data flow                                           │
│                                                          │
│  EXCHANGE                                                │
│  ├── Agent ↔ Agent                                       │
│  ├── Process ↔ Process                                   │
│  └── Service ↔ Service                                   │
│                                                          │
│  WIRE FORMAT                                             │
│  ├── Wire Envelope                                       │
│  ├── Serialization                                       │
│  └── Versioning                                          │
│                                                          │
│  PAYLOAD CODECS                                          │
│  ├── Raw Binary                                          │
│  ├── NumPy                                               │
│  ├── Arrow                                               │
│  ├── Protobuf                                            │
│  └── Custom Codecs                                       │
│                                                          │
│  ARTIFACT TRANSPORT                                      │
│  └── ArtifactStore                                       │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

## 1. Data Model

At the center of UDT is the **`DataContainer`**.

A `DataContainer` is the universal root data structure exchanged by UDT-compatible agents. It may contain multiple typed `DataPacket` objects, metadata, and nested structures.

```text
DataContainer
├── DataPacket
│   └── Payload
├── DataPacket
│   └── Payload
└── ...
```

> **Agents communicate through `DataContainer`, not through arbitrary Python objects or arbitrary application-specific protocols.**

## 2. Computation Model: Templates and Agents

UDT is not only a transport or serialization model. It also provides the data abstraction used while agents process information.

A **Template** is the fundamental unit of transformation.

Conceptually, a template has the signature:

```text
DataContainer → DataContainer
```

A template may:

- consume existing packets;
- transform packet contents;
- add new packets;
- remove or replace packets;
- modify packet metadata;
- add annotations;
- enrich existing packets;
- derive new data from existing packets.

For example, an object-detection template may receive:

```text
DataContainer
└── ImagePacket
      ├── content = image
      └── annotations = []
```

and produce:

```text
DataContainer
└── ImagePacket
      ├── content = image
      └── annotations
            ├── Annotation(label="person", bbox=...)
            ├── Annotation(label="car", bbox=...)
            └── Annotation(label="dog", bbox=...)
```

A downstream template can then consume the same container and use those annotations to perform another transformation:

```text
ImagePacket + Annotations
          │
          ▼
     Crop Template
          │
          ▼
Derived image packets
```

or:

```text
ImagePacket + Annotations
          │
          ▼
   Embedding Template
          │
          ▼
DataContainer
├── ImagePacket
└── EmbeddingPacket(s)
```

The important architectural distinction is:

> **A `DataContainer` is the unit of data. A `Template` is the unit of transformation. An `Agent` is the unit of orchestration.**

### Agents

An **Agent** is composed of multiple Templates organized as a graph.

In the common case, this graph is a directed acyclic graph (DAG):

```text
                         Agent
                           │
                    Template Graph
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
          Template A   Template B   Template C
              │            │            │
              └──────── DataContainer ──┘
```

The Agent orchestrates the movement of `DataContainer` objects between templates and determines the execution of the template graph.

An Agent therefore has a container-level boundary as well:

```text
Agent input
     │
     ▼
┌───────────────────────────────────┐
│              AGENT                │
│                                   │
│  DataContainer                    │
│      ↓                            │
│  Template A                       │
│      ↓                            │
│  DataContainer                    │
│      ↓                            │
│  Template B                       │
│      ↓                            │
│  DataContainer                    │
│      ↓                            │
│  Template C                       │
│                                   │
└───────────────────────────────────┘
     │
     ▼
Agent output
```

An Agent may receive an existing `DataContainer` or create an empty one as the starting point. It then orchestrates the transformations performed by its templates and produces a `DataContainer` as its output.

Templates therefore also operate on the universal container abstraction. This means the same data model is maintained throughout an agent rather than being converted into unrelated intermediate representations between templates.

### DataContainer Flow

The complete relationship can be summarized as:

```text
                    UNIVERSAL DATA TRANSPORT
                              │
                    ┌─────────┴─────────┐
                    │                   │
              DataContainer          Agent
                    │                   │
                DataPacket       Template Graph
                    │                   │
                  Payload       ┌───────┼───────┐
                                ▼       ▼       ▼
                            Template Template Template
                                │       │       │
                                └───┬───┴───┬───┘
                                    │
                              DataContainer
```

This is distinct from the external exchange boundary. Inside an Agent, a container can move between templates directly. When the container crosses a process, service, or other transport boundary, it can be serialized into the UDT Wire Format.

## 3. Data Semantics

UDT defines the semantics of the data being processed and exchanged.

These semantics include:

- the meaning of `DataContainer` and `DataPacket`;
- packet contents and metadata;
- annotations and enrichment;
- transformations and derivations;
- template inputs and outputs;
- agent inputs and outputs;
- movement of containers through a template graph;
- exchange of containers between agents or other UDT participants.

Data semantics describe **what the data means and how it participates in computation**.

Serialization describes **how that data is represented as bytes**.

This separation allows the same semantic data model to exist independently of whether a container is:

- being processed in memory by a template;
- passed between templates inside an agent;
- exchanged between agents;
- serialized to disk;
- sent over a network transport.

## 4. Exchange

An **exchange** is the movement of a `DataContainer` between UDT participants.

Participants may include agents, processes, services, workers, nodes, or external systems implementing UDT.

```text
Agent A
   │
   │ UDT Exchange
   ▼
Agent B
```

The underlying transport may vary:

```text
UDT Exchange
     │
     ├── HTTP
     ├── WebSocket
     ├── TCP
     ├── Message Queue
     ├── Shared Memory
     └── Other Transport
```

The exchange defines the **data contract**; the underlying transport defines **how bytes are moved**.

## 4. Wire Format

The **Wire Format** is the concrete serialized representation of a `DataContainer` when it crosses an exchange boundary.

```text
DataContainer
      │
      ▼
UDT Wire Format
      │
      ▼
MessagePack
      │
      ▼
Transport
```

The current implementation uses MessagePack as the underlying serialization mechanism. MessagePack is an implementation detail of the wire representation, not the definition of UDT itself.

## 5. Wire Envelope

The **Wire Envelope** is the outer structure of a UDT wire message. It contains protocol-level information required to interpret the message.

Conceptually:

```text
Wire Envelope
├── protocol
├── major
├── minor
├── kind
└── payload
```

For example:

```python
{"protocol": "sinapsis-data", "major": 1, "minor": 0, "kind": "container", "payload": ...}
```

The envelope is concerned with protocol framing and versioning. It should not be confused with the semantic `DataContainer` itself.

## 6. Payload

A **Payload** is the actual content carried by a `DataPacket`.

Examples include:

```text
NumPy array
Torch tensor
DataFrame
Image
Audio bytes
Source code
File
Structured application object
```

Payloads can use specialized **Payload Codecs**.

## 7. Payload Codecs

A **Payload Codec** is a representation used to encode and decode a particular class of payload.

Examples:

```text
NumPy       → raw binary representation
Torch       → tensor binary representation
DataFrame   → Arrow IPC
Protobuf    → protobuf binary
Bytes       → raw bytes
File        → artifact reference
```

This lets UDT keep a universal container while allowing individual payload types to use efficient representations.

> **Standardize the container. Optimize the payload.**

## 8. Protobuf Is a Payload Codec, Not a Second UDT Protocol

Protobuf may be useful for structured payloads that benefit from a compact schema-driven representation.

Within UDT, protobuf is therefore a **payload codec**. It does not replace `DataContainer`.

```text
DataContainer
      │
      └── DataPacket
            │
            └── Protobuf Payload
                  │
                  └── protobuf bytes
```

Those bytes are then represented inside the UDT wire format.

An agent always receives a `DataContainer`; protobuf is simply one possible representation of one payload.

## 9. Why This Separation Matters

Without this separation, every specialized serialization technology can become its own protocol:

```text
Agent A ── protobuf protocol ── Agent B
Agent A ── Arrow protocol ──── Agent C
Agent A ── custom binary ───── Agent D
```

UDT instead provides:

```text
                     DataContainer
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
           Protobuf       Arrow       Binary
              │            │            │
              └────────────┼────────────┘
                           ▼
                      UDT Exchange
```

The external contract remains stable while individual payload representations can change independently.

## 10. Artifacts

Not every payload should be embedded directly into the wire message.

Large files or binary objects may instead be stored externally and represented by an **`ArtifactRef`**:

```text
DataContainer
    │
    └── DataPacket
          │
          └── ArtifactRef
                ├── artifact_id
                ├── size
                ├── sha256
                ├── mime_type
                └── location
```

The wire message carries the reference; the artifact transport handles the actual object.

## 11. Serialization vs Exchange vs Transport

These terms should remain distinct.

**Serialization**

```text
DataContainer
      ↓
Bytes
```

**Wire Format**

```text
DataContainer
      ↓
Wire Envelope
      ↓
Serialized bytes
```

**Exchange**

```text
Agent A
   ↓
Exchange
   ↓
Agent B
```

**Transport**

```text
TCP / HTTP / WebSocket / Queue / etc.
```

Therefore:

```text
DataContainer
     ↓
Serialization
     ↓
UDT Wire Format
     ↓
UDT Exchange
     ↓
Transport
```

## 12. UDT Nomenclature

| Term | Meaning |
|---|---|
| **Universal Data Transport (UDT)** | The overall architecture and specification |
| **DataContainer** | The universal data structure processed and exchanged by agents and templates |
| **DataPacket** | A typed unit of data contained within a `DataContainer` |
| **Payload** | The actual content carried by a packet |
| **Template** | A unit of computation that transforms a `DataContainer` into a `DataContainer` |
| **Agent** | An orchestrator composed of Templates organized as a graph, typically a DAG |
| **Template Graph** | The graph describing template execution and data flow within an Agent |
| **Data Semantics** | Rules describing the meaning, transformation, enrichment, and flow of containers and packets |
| **Exchange** | The movement of a `DataContainer` between UDT participants or system boundaries |
| **Wire Format** | The serialized representation used for an exchange |
| **Wire Envelope** | The outer protocol/framing structure of a wire message |
| **Payload Codec** | A specialized representation for a particular payload type |
| **Artifact** | Externally stored data referenced by a packet |
| **ArtifactStore** | The mechanism used to store and retrieve artifacts |
| **Transport** | The underlying mechanism that moves serialized bytes |

## 13. Naming the Python Implementation

The architecture and implementation should be distinguishable.

The architecture can be referred to as:

> **Universal Data Transport (UDT)**

The Python implementation can remain:

> **`sinapsis-protocol`**

This leaves room for other implementations:

```text
Universal Data Transport
        │
        ├── UDT Specification
        ├── UDT Wire Format
        └── Implementations
             ├── sinapsis-protocol (Python)
             ├── future Rust implementation
             ├── future Go implementation
             └── future TypeScript implementation
```

The protocol therefore becomes an interoperability specification rather than simply a Python serialization library.

## 14. Core Principle

UDT should be understood as a **universal data contract**, not merely as a serialization mechanism.

```text
                  UNIVERSAL DATA TRANSPORT
                             │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
      Data Model       Computation Model    Exchange
          │                  │                  │
    DataContainer        Agent               Wire
          │                  │               Format
     DataPacket       Template Graph           │
          │                  │             Transport
        Payload        Templates
                             │
                       DataContainer
                         movement
                             │
                       Payload Codec
```

Each layer has a clear responsibility:

- **UDT** defines the overall system.
- **DataContainer** provides the universal data boundary.
- **DataPacket** provides typed data within that boundary.
- **Data Semantics** define how the data participates in agent workflows.
- **Exchange** defines movement between participants.
- **Wire Format** defines the serialized representation.
- **Payload Codecs** optimize individual payload representations.
- **Transport** moves the resulting bytes.
- **Artifacts** provide an external mechanism for large or separately managed payloads.

> **Universal Data Transport standardizes how data is represented and exchanged while allowing the representation of individual payloads to evolve independently.**
