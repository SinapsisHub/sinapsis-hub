# Sinapsis TypeScript SDK  

A framework-independent native client for the local Sinapsis API. The Python packages `sinapsis-contracts` and `sinapsis-protocol` remain the sources of truth. No Vue or legacy cloud serialization dependency. The package is private pending interoperability validation and release decisions.

```ts
import {
  SinapsisAPIClient,
  createDataContainer,
  createTextPacket,
  serializeDataContainer,
  toBase64,
} from '@sinapsis-ai/sdk'

const api = new SinapsisAPIClient({ baseUrl: 'http://localhost:8005/api/' })
const schema = await api.agents.validate(yamlText)
const agent = await api.agents.start(schema)
try {
  const payload = toBase64(serializeDataContainer(createDataContainer({ texts: [createTextPacket('Hello')] })))
  const job = await api.jobs.start({ agent_id: agent.agent_id, payload })
  const final = await api.followJob(agent.agent_id, job.job_id, event => console.log(event.envelope))
  console.log(final.status)
} finally {
  await api.agents.stop(agent.agent_id)
}
```

Use a same-origin reverse proxy in a browser; this local API does not implement cloud authentication or general cross-origin access. `subscribe` is a raw browser WebSocket subscription with an explicit close function. `followJob` uses retained replay and terminal job status, and works in modern browsers and Node.js (Node 22+ recommended). The `./protocol` subpath can be consumed without the client.

`npm install && npm test` runs TypeScript and the wire-level tests. `python tests/native_interop.py` additionally requires actual core and protocol packages. The real native validation and full SDK build are pending in the supplied editing environment. See the root `STUDIO_DEVELOPMENT.md` for scope, mobile deployment, and the actual API smoke test.

## Continuous input

Open a producer for an already registered finite Agent. Its job ID identifies
results on the existing, independent event WebSocket:

```ts
const input = await api.jobs.openInputStream(agentId, { overflowPolicy: 'drop_oldest' })
try {
  const produce = async () => {
    for await (const container of source) {
      const ack = await input.send(container) // admission, not inference completion
      if (ack.dropped_sequence !== null) console.log('Dropped input', ack.dropped_sequence)
    }
    await input.endInput()
  }
  const [, final] = await Promise.all([
    produce(),
    api.followStream(agentId, input.jobId, event => console.log(event.metadata.input_sequence, event.envelope)),
  ])
  console.log(final.status)
} finally {
  input.close()
}
```

Use `block` (default) for lossless admission, `drop_oldest` for latest-frame
camera workloads. `sendSerialized` accepts already serialized native bytes. An
unfinished input connection cancels its job when closed; `endInput()` drains
pending work without closing the result socket. The `signal` option aborts input.

Run `npm test` for the SDK tests. With a registered compatible finite agent and
installed Python runtime, run `SINAPSIS_AGENT_ID=... node tests/live-input-stream.mjs`
for a real mixed-packet streaming smoke test and elapsed-time/client-memory report.
