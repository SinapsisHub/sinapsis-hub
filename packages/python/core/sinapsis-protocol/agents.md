 # Agent Model

## 1. Purpose

An **Agent** is a declarative graph of Templates.

The Agent Model defines how Templates are organized into a computation graph and how data-flow relationships between them are described.

The Agent Model does not redefine the representation of data. Templates exchange `DataContainer` objects, whose data model and transport representation are defined by **Universal Data Transport (UDT)**.

The core relationship is:

```text
Agent
  ↓
Template Graph
  ↓
DataContainer
```

---

## 2. Agent as a Declarative Graph

An Agent describes a graph of Templates.

Conceptually:

```text
             ┌─────────────┐
             │  Template A │
             └──────┬──────┘
                    │
                    ▼
             ┌─────────────┐
             │  Template B │
             └──────┬──────┘
                    │
                    ▼
             ┌─────────────┐
             │  Template C │
             └─────────────┘
```

The graph declares:

- which Templates participate;
- how Templates are connected;
- how data flows between them;
- where branching occurs;
- where branches merge;
- what execution dependencies exist.

The graph is declarative rather than an imperative list of function calls.

A runtime is responsible for executing the declared graph while preserving its semantics.

---

## 3. Templates as Graph Nodes

Each normal Template follows the Template Model contract:

```text
DataContainer → DataContainer
```

Therefore a graph can connect Templates through a common data boundary:

```text
Template A
    │
    │ DataContainer
    ▼
Template B
    │
    │ DataContainer
    ▼
Template C
```

This makes the graph independent of the specific payload types being processed.

One Template may work with images while another works with embeddings, text, files, or structured metadata. The graph remains connected through the same universal container abstraction.

---

## 4. Typical Agent Structure

A typical Agent can be represented as:

```text
Input
  │
  ▼
Template A
  │
  ▼
Template B
  │
  ▼
Template C
  │
  ▼
Output
```

More complex agents may branch:

```text
                   Template A
                       │
                       ▼
                  DataSplit
                  /                         /                          ▼            ▼
          Template B    Template C
                │            │
                ▼            ▼
                 \          /
                  \        /
                   DataMerge
                       │
                       ▼
                  Template D
```

`DataSplit` and `DataMerge` are explicit graph operations defined by the Template Model.

---

## 5. Graphs Are Declarative

The Agent definition describes the desired graph rather than prescribing a particular execution implementation.

For example, an Agent may declare:

```text
A → B → C
```

without requiring the runtime to implement that relationship as a particular sequence of Python method calls.

This separation allows different runtimes to provide:

- local execution;
- concurrent execution;
- distributed execution;
- queued execution;
- remote execution;
- persisted execution.

The declared graph remains the semantic source of truth.

---

## 6. Data Flow

Data flows through an Agent as `DataContainer` values.

Conceptually:

```text
DataContainer
      │
      ▼
   Template
      │
      ▼
DataContainer
      │
      ▼
   Template
      │
      ▼
DataContainer
```

The Agent graph determines where those containers go.

The Agent does not need a separate data protocol for each Template.

---

## 7. Branching and Fan-Out

Branching is explicit.

When one data flow needs to feed multiple downstream paths, the graph uses `DataSplit`.

```text
                 DataContainer
                       │
                    DataSplit
                   /                           ▼           ▼
             Template A   Template B
```

This is important because Templates may operate on mutable Python objects.

`DataSplit` therefore establishes the ownership/copy semantics that apply to downstream branches.

The split can be configured for shallow or deep copy according to the requirements of the graph.

---

## 8. Fan-In

Multiple branches may later converge using `DataMerge`.

```text
Template A ──►
                                 DataMerge ──► Template C
                /
Template B ──►
```

The merge operation is explicit in the graph rather than being an implicit consequence of multiple references to a container.

The exact packet and metadata conflict-resolution rules belong to the Template Model and its `DataMerge` semantics.

---

## 9. Typical DAG

The common implementation model for an Agent is a directed acyclic graph:

```text
A → B → C
     ↘
       D → E
```

A DAG makes dependencies and execution ordering explicit.

However, the conceptual Agent Model can remain broader than a specific runtime graph implementation. A runtime may impose additional graph constraints, provided those constraints are documented.

---

## 10. Agent Execution

The Agent Model defines the graph semantics, while an execution runtime determines how the graph is executed.

A runtime may:

- schedule independent Templates concurrently;
- execute Templates sequentially;
- distribute Templates across processes;
- execute Templates on remote workers;
- persist intermediate containers;
- retry failed operations where supported.

These are runtime concerns.

The Agent definition remains the declarative description of the computation graph.

---

## 11. DataContainer as the Universal Boundary

Agents do not need to define separate interfaces for every type of data.

Every normal Template uses:

```text
DataContainer → DataContainer
```

This means an Agent can compose heterogeneous processing stages without introducing adapter nodes solely because their payload types differ.

For example:

```text
Image input
   │
   ▼
Object Detection
   │
   │ DataContainer with ImageAnnotations
   ▼
Crop Objects
   │
   │ DataContainer with image crops
   ▼
Embedding
   │
   │ DataContainer with embeddings
   ▼
Store / Retrieve
```

Each stage still participates in the same container contract.

---

## 12. Relationship to UDT

UDT and the Agent Model operate at different layers.

### Agent Model

Defines:

> **How do Templates form a computation graph?**

### Template Model

Defines:

> **How does a Template transform a DataContainer?**

### UDT

Defines:

> **What is a DataContainer and how can it be represented and exchanged?**

Together:

```text
Agent
  │
  │ orchestrates
  ▼
Template Graph
  │
  │ transforms
  ▼
DataContainer
  │
  │ represented/exchanged by
  ▼
UDT
  │
  ▼
Wire Format
  │
  ▼
Transport
```

This separation prevents execution semantics from being mixed with serialization semantics.

---

## 13. Local and Remote Execution

Because Templates communicate through `DataContainer`, the same conceptual Agent graph can be executed locally or across system boundaries.

For example:

```text
Agent Graph
    │
    ├── local Template
    │
    ├── remote Template
    │       │
    │       └── UDT Exchange
    │
    └── local Template
```

The Agent Model does not require a particular transport.

UDT provides the representation required when a container crosses a boundary.

---

## 14. Empty Containers

An Agent graph may begin with or produce an empty `DataContainer`.

This is a valid semantic value.

For example, a Template may create an empty container and later Templates may populate it:

```text
Empty DataContainer
        │
        ▼
   Template A
        │
        ▼
  populated container
```

The Agent graph does not need a special alternative root type for this case.

---

## 15. Core Rules

The Agent Model can be summarized by these rules:

1. An Agent is a declarative graph of Templates.
2. Templates are the computational nodes of the graph.
3. Normal Template connections carry `DataContainer` values.
4. The common Template contract is `DataContainer → DataContainer`.
5. Branching is explicit through graph semantics such as `DataSplit`.
6. Fan-in is explicit through graph semantics such as `DataMerge`.
7. A typical Agent graph is a DAG.
8. Execution strategy is a runtime concern, not the graph definition itself.
9. UDT defines the representation and exchange of the DataContainer.
10. The Agent Model defines how those containers flow through computation.

---

## 16. Architectural Boundary

The clean architectural separation is:

```text
                 AGENT MODEL
                      │
              declarative graph
                      │
                      ▼
                TEMPLATE MODEL
                      │
             transformations
                      │
                      ▼
                 DATA MODEL
                      │
                DataContainer
                      │
                      ▼
                    UDT
                      │
            representation/exchange
                      │
                      ▼
                Wire Format
                      │
                      ▼
                  Transport
```

This boundary allows the execution model and transport model to evolve independently while sharing the same universal `DataContainer` contract.
