 # Sinapsis Architecture

## 1. Purpose

The Sinapsis architecture separates **computation**, **data**, and **data exchange** into distinct but connected layers.

The architecture is built around four core concepts:

1. **Agent** — declares a computation graph.
2. **Template** — performs one computation step.
3. **DataContainer** — provides the universal data boundary between computation steps.
4. **Universal Data Transport (UDT)** — defines how DataContainers are represented and exchanged across system boundaries.

This separation allows the execution model, data model, serialization layer, and physical transport mechanisms to evolve independently.

---

## 2. Architectural Overview

The complete conceptual model is:

```text
                         SINAPSIS
                            │
             ┌──────────────┴──────────────┐
             │                             │
        Agent Model                    Data Model
             │                             │
        Agent Graph                   DataContainer
             │                             │
         Templates                    DataPackets
             │                             │
             └──────────────┬──────────────┘
                            │
                           UDT
                            │
                 representation/exchange
                            │
                      Wire Format
                            │
                       Transport
                            │
              ┌─────────────┼─────────────┐
              │             │             │
             HTTP         Queue          TCP
```

The important architectural boundary is:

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

Data flows **through** the architecture from Templates to Templates.

UDT becomes relevant when that data needs to be represented or exchanged across a boundary.

---

# 3. The Four Core Concepts

## 3.1 Agent

An **Agent** is a declarative graph of Templates.

It describes:

- which Templates participate;
- how Templates are connected;
- how data flows;
- where branches occur;
- where branches merge;
- what dependencies exist.

Conceptually:

```text
Agent
  │
  └── Template Graph
```

An Agent does not define how data is serialized.

See [`agent-model.md`](agent-model.md).

---

## 3.2 Template

A **Template** is a computation unit within an Agent graph.

A normal Template has the universal contract:

```text
DataContainer → DataContainer
```

A Template may:

- consume data;
- transform data;
- enrich existing packets;
- add packets;
- remove packets;
- replace packets;
- derive new data.

Templates may be composed into larger graphs.

Branching and fan-in are explicit graph operations, such as `DataSplit` and `DataMerge`.

See [`template-model.md`](template-model.md).

---

## 3.3 DataContainer

A **DataContainer** is the universal semantic data boundary of Sinapsis.

Templates communicate through DataContainers rather than through specialized interfaces for every possible payload type.

A DataContainer can contain heterogeneous data such as:

```text
DataContainer
 ├── ImagePacket
 ├── AudioPacket
 ├── TextPacket
 ├── FilePacket
 ├── DataFramePacket
 └── custom packets
```

This gives the architecture a stable interface while allowing individual payload types to evolve independently.

The DataContainer is therefore the common language between computation components.

---

## 3.4 Universal Data Transport

**Universal Data Transport (UDT)** defines how DataContainers are represented and exchanged.

UDT is not another computation layer.

It answers:

> How can this DataContainer be represented, serialized, transported, and reconstructed?

The UDT model includes:

- DataContainer representation;
- DataPacket representation;
- payload codecs;
- wire envelopes;
- versioning;
- artifact references;
- integrity;
- resource limits;
- transport independence.

See [`universal-data-transport.md`](universal-data-transport.md).

---

# 4. Computation Layer vs Data Layer

The architecture deliberately separates computation from data.

```text
COMPUTATION
──────────────────────────────
Agent
  │
  └── Template Graph
          │
          ▼
       Template
          │
          ▼
      DataContainer


DATA / EXCHANGE
──────────────────────────────
      DataContainer
          │
          ▼
         UDT
          │
          ▼
     Wire Format
          │
          ▼
      Transport
```

A Template operates on the semantic data model.

UDT determines how that semantic data can cross a system boundary.

This means a Template does not need to know whether its DataContainer came from:

- the same Python process;
- another process;
- a remote service;
- a message queue;
- persisted storage;
- another machine.

---

# 5. Local Data Flow

Inside a single execution environment, Templates may operate directly on Python DataContainer objects.

```text
Template A
    │
    │ Python DataContainer
    ▼
Template B
    │
    │ Python DataContainer
    ▼
Template C
```

No wire serialization is necessarily required.

This keeps local execution efficient.

---

# 6. Remote Data Flow

When a Template boundary crosses a process or system boundary, the DataContainer can be serialized using UDT.

```text
Process A                         Process B

Template A                       Template B
    │                                 ▲
    │ DataContainer                   │ DataContainer
    ▼                                 │
   UDT                                │
    │                                 │
    ▼                                 │
Wire Format ─────── Transport ───────► UDT
```

The transport may be:

- HTTP;
- TCP;
- a message queue;
- a broker;
- a socket;
- another supported transport mechanism.

The transport carries bytes.

UDT defines what those bytes represent.

---

# 7. The DataContainer Boundary

The DataContainer is the key architectural boundary.

A Template should not need to expose a different interface simply because the payload changes.

For example:

```text
Image processing
        │
        ▼
DataContainer
        │
        ▼
Object detection
        │
        ▼
DataContainer
        │
        ▼
Embedding
        │
        ▼
DataContainer
```

The contents may evolve substantially while the interface remains stable.

This is what allows heterogeneous Templates to compose into a common Agent graph.

---

# 8. Data Enrichment

DataContainers are not necessarily replaced at every Template boundary.

A Template may enrich existing packets.

For example:

```text
                 ImagePacket
                     │
                     ▼
              Object Detection
                     │
                     ▼
                 ImagePacket
                     │
          ┌──────────┴──────────┐
          │                     │
        image              annotations
                              │
                    ┌─────────┼─────────┐
                    │         │         │
                  labels     boxes     masks
```

A later Template can use those annotations without requiring a separate global data interface.

This creates a progressive data-enrichment model:

```text
raw data
   ↓
annotated data
   ↓
derived data
   ↓
higher-level representations
```

---

# 9. Branching and Ownership

Agent graphs may branch.

Because DataContainers ultimately contain Python objects, mutable state and object references must be considered explicitly.

The architecture therefore treats branching as an explicit semantic operation.

```text
                    DataContainer
                          │
                       DataSplit
                       /                             ▼         ▼
                 Template A  Template B
```

`DataSplit` establishes the copy/ownership semantics for downstream branches.

The split may use:

- shallow copy;
- deep copy.

This prevents branching semantics from being an accidental consequence of Python object references.

The detailed rules belong to the Template Model.

---

# 10. Payload Representation

UDT does not require every payload to use the same serialization technique.

The architecture distinguishes:

```text
DataContainer
    │
    ├── semantic structure
    │
    └── payloads
          │
          ├── NumPy → raw binary
          ├── Torch → raw tensor representation
          ├── DataFrame → Arrow
          ├── bytes → binary
          ├── File → artifact
          └── custom structure → explicit codec
```

This leads to the architectural principle:

> **Standardize the container. Optimize the payload.**

The outer exchange model stays consistent while specialized payloads use efficient representations.

---

# 11. Protobuf in the Architecture

Protobuf is an example of a payload codec, not a competing top-level Sinapsis protocol.

For example:

```text
DataContainer
    │
    └── CustomPacket
          │
          └── protobuf payload
                    │
                    ▼
              protobuf bytes
                    │
                    ▼
                 UDT wire
```

The Agent still communicates through a DataContainer.

The Template still communicates through a DataContainer.

Only the internal representation of one payload uses protobuf.

This allows specialized structured data to use schema-driven serialization without fragmenting the universal DataContainer interface.

---

# 12. Artifacts

Large payloads do not always need to be embedded directly in the wire message.

UDT can represent them as artifacts:

```text
DataContainer
    │
    ▼
UDT
    │
    ├── metadata
    └── ArtifactRef
            │
            ▼
       ArtifactStore
```

The ArtifactStore may be local or remote.

The important architectural distinction is:

```text
Wire message
    = metadata + representation

Artifact
    = potentially large external payload
```

This allows the same DataContainer model to work with both small and very large data.

---

# 13. System Boundaries

A system boundary is any point where data moves between independently managed execution contexts.

Examples include:

```text
process → process
service → service
machine → machine
local → remote
runtime → runtime
application → storage
```

Inside a boundary:

```text
Python object
```

may be sufficient.

Across a boundary:

```text
DataContainer
      ↓
      UDT
      ↓
wire representation
      ↓
transport
```

is required.

The architecture therefore does not force serialization everywhere.

It introduces serialization where exchange requires it.

---

# 14. Runtime Independence

The Agent Model and UDT should be independently replaceable.

For example, the same Agent graph could theoretically run:

```text
local runtime
```

or:

```text
distributed runtime
```

without changing the semantic Template graph.

Likewise, the same DataContainer can be represented by UDT and carried over different transports without changing the Agent definition.

This gives three independent axes:

```text
Execution
    │
    ├── local
    ├── concurrent
    └── distributed

Data Representation
    │
    ├── in-memory
    └── UDT wire representation

Transport
    │
    ├── process
    ├── HTTP
    ├── queue
    ├── TCP
    └── other mechanisms
```

---

# 15. Architectural Separation of Concerns

The system can be understood as four layers.

## Layer 1 — Agent

**Question:**

> What computation graph exists?

```text
Agent
```

## Layer 2 — Template

**Question:**

> What does each computation node do?

```text
Template
```

## Layer 3 — Data

**Question:**

> What data moves between computation nodes?

```text
DataContainer
DataPacket
Payload
```

## Layer 4 — Transport

**Question:**

> How is that data represented and moved across boundaries?

```text
UDT
Wire Format
Transport
ArtifactStore
```

The resulting architecture is:

```text
┌─────────────────────────────────────────┐
│               AGENT MODEL               │
│                                         │
│            Declarative Graph            │
│                                         │
│       ┌────────┐      ┌────────┐       │
│       │Template│ ───► │Template│       │
│       └────────┘      └────────┘       │
└───────────────────────┬─────────────────┘
                        │
                  DataContainer
                        │
┌───────────────────────▼─────────────────┐
│               DATA MODEL                │
│                                         │
│ DataContainer → DataPacket → Payload    │
└───────────────────────┬─────────────────┘
                        │
                  system boundary
                        │
┌───────────────────────▼─────────────────┐
│                   UDT                   │
│                                         │
│ Serialization / Wire Format / Codecs    │
│ Artifacts / Versioning / Integrity      │
└───────────────────────┬─────────────────┘
                        │
                     bytes
                        │
┌───────────────────────▼─────────────────┐
│                TRANSPORT                │
│                                         │
│ HTTP / TCP / Queue / Storage / etc.     │
└─────────────────────────────────────────┘
```

---

# 16. Document Structure

The architecture is intentionally divided into focused specifications.

### `architecture.md`

Defines the overall architecture and relationships between the major concepts.

### `agent-model.md`

Defines:

- Agents;
- declarative graphs;
- graph relationships;
- execution abstraction;
- branching and fan-in at the graph level.

### `template-model.md`

Defines:

- Template input/output semantics;
- `DataContainer → DataContainer`;
- transformations;
- enrichment;
- `DataSplit`;
- `DataMerge`;
- copy and ownership semantics.

### `universal-data-transport.md`

Defines:

- DataContainer representation;
- DataPacket representation;
- payload codecs;
- wire envelope;
- MessagePack wire format;
- artifacts;
- integrity;
- versioning;
- security;
- transport independence.

---

# 17. Cross-Layer Contract

The most important cross-layer contract is:

```text
Agent
    ↓
contains
    ↓
Templates
    ↓
exchange
    ↓
DataContainers
    ↓
represented by
    ↓
UDT
    ↓
carried by
    ↓
Transport
```

Each layer has a clear responsibility.

### Agent

Declares the computation graph.

### Template

Transforms data.

### DataContainer

Provides the universal semantic data boundary.

### UDT

Provides representation and exchange semantics.

### Transport

Moves the resulting bytes.

---

# 18. The Core Architectural Principle

Sinapsis separates **what computation means**, **what data means**, and **how data moves**.

```text
Agent Model
    = computation topology

Template Model
    = computation semantics

DataContainer
    = universal data boundary

UDT
    = data representation and exchange

Transport
    = physical movement of bytes
```

This separation is the foundation for composing heterogeneous computation, moving workloads between execution environments, and evolving serialization independently of application logic.

The architecture can therefore be summarized as:

> **Agents define computation. Templates perform computation. DataContainers carry semantic data. UDT represents and exchanges that data. Transports move the representation.**
