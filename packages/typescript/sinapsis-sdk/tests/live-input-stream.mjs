/** Optional live smoke test against an already registered echo/stateful agent. */
import assert from 'node:assert/strict'
import { SinapsisAPIClient, composeDataContainer, createTextPacket, createAudioPacket, createImagePacket,
  createBinaryPacket, createTimeSeriesPacket } from '../dist/index.js'

const agentId = process.env.SINAPSIS_AGENT_ID
if (!agentId) throw new Error('Set SINAPSIS_AGENT_ID to an already registered compatible finite agent')
const client = new SinapsisAPIClient({
  baseUrl: process.env.SINAPSIS_API_URL || 'http://127.0.0.1:8005/api/',
  accessToken: process.env.SINAPSIS_API_ACCESS_TOKEN,
})
const stream = await client.jobs.openInputStream(agentId)
let outputs = 0
let latest = 0
const observed = client.followStream(agentId, stream.jobId, event => {
  const sequence = event.metadata.input_sequence
  assert(Number.isSafeInteger(sequence) && sequence >= latest)
  latest = sequence
  outputs++
})
const started = performance.now()
try {
  const producer = async () => {
    for (let i = 0; i < 30; i++) {
      const ack = await stream.send(composeDataContainer([
        createTextPacket(`input ${i}`), createAudioPacket(Float32Array.of(-0.5, 0.5), 16000),
        createImagePacket(Uint8ClampedArray.of(1, 2, 3, 255), 1, 1),
        createBinaryPacket(Uint8Array.of(1, 2)), createTimeSeriesPacket([1, 2, 3]),
      ], { sequence: i }))
      assert.equal(ack.input_sequence, i + 1)
      assert.equal(ack.dropped_sequence, null)
    }
    await stream.endInput()
  }
  const [, status] = await Promise.all([producer(), observed])
  assert.equal(status.status, 'completed')
  console.log({ jobId: stream.jobId, inputs: 30, outputs, elapsedMs: performance.now() - started, memory: process.memoryUsage() })
} finally {
  stream.close()
}
