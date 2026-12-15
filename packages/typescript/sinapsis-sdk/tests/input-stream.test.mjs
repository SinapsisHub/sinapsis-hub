import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { SinapsisAPIClient } from '../dist/index.js'

const fixture = JSON.parse(readFileSync(new URL('wire-fixtures.json', import.meta.url), 'utf8'))
const bytes = new Uint8Array(Buffer.from(fixture.container, 'base64'))
const token = 't'.repeat(43)

class TestSocket extends EventTarget {
  static CONNECTING = 0
  static OPEN = 1
  static CLOSING = 2
  static CLOSED = 3
  static sockets = []
  readyState = TestSocket.OPEN
  sent = []
  constructor(url, protocols) {
    super()
    this.url = String(url)
    this.protocols = protocols
    TestSocket.sockets.push(this)
    if (this.url.includes('/input/ws')) queueMicrotask(() => this.message({
      type: 'ready', agent_id: 'a', job_id: 'j', max_frame_bytes: bytes.byteLength + 1,
    }))
  }
  message(data) {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(data) }))
  }
  send(data) {
    this.sent.push(data)
  }
  close(code = 1000) {
    if (this.readyState === TestSocket.CLOSED) return
    this.readyState = TestSocket.CLOSED
    const event = new Event('close')
    Object.defineProperty(event, 'code', { value: code })
    this.dispatchEvent(event)
  }
}

function clientWithSocket(t) {
  const original = globalThis.WebSocket
  globalThis.WebSocket = TestSocket
  TestSocket.sockets = []
  t.after(() => { globalThis.WebSocket = original })
  return new SinapsisAPIClient({
    baseUrl: 'https://workstation.example/api/', accessToken: token,
    fetch: async () => Response.json({ job_id: 'j', agent_id: 'a', instance_id: 'i', status: 'completed' }),
  })
}

test('input transport sends native bytes and waits for admission independently of results', async t => {
  const client = clientWithSocket(t)
  const stream = await client.jobs.openInputStream('a', { overflowPolicy: 'drop_oldest' })
  const input = TestSocket.sockets[0]
  assert.equal(input.url, 'wss://workstation.example/api/v1/agents/a/input/ws?overflow_policy=drop_oldest')
  assert.deepEqual(input.protocols, ['sinapsis.local.v1', `sinapsis.token.${token}`])
  const observed = client.followStream('a', stream.jobId, () => assert.fail('zero-output test'))
  const output = TestSocket.sockets[1]
  assert.match(output.url, /events\/ws\?after=0&job_id=j/)
  const first = stream.sendSerialized(bytes)
  assert.deepEqual(input.sent[0], bytes)
  await assert.rejects(stream.sendSerialized(bytes), /previous input acknowledgement/)
  input.message({ type: 'accepted', input_sequence: 1, dropped_sequence: null })
  assert.equal((await first).input_sequence, 1)
  const second = stream.sendSerialized(bytes)
  input.message({ type: 'accepted', input_sequence: 2, dropped_sequence: 1 })
  assert.equal((await second).dropped_sequence, 1)
  const end = stream.endInput()
  assert.deepEqual(JSON.parse(input.sent[2]), { type: 'end_input' })
  input.message({ type: 'ended' })
  await end
  assert.equal(output.readyState, TestSocket.OPEN)
  output.close()
  assert.equal((await observed).status, 'completed')
})

test('pending sends fail explicitly on disconnect or structured server error', async t => {
  const client = clientWithSocket(t)
  const stream = await client.jobs.openInputStream('a')
  const input = TestSocket.sockets[0]
  const pending = stream.sendSerialized(bytes)
  input.message({ type: 'error', code: 'conflict', detail: 'Job cancelled' })
  await assert.rejects(pending, error => error.code === 'conflict')
  const next = await client.jobs.openInputStream('a')
  const waiting = next.sendSerialized(bytes)
  TestSocket.sockets[1].close(1006)
  await assert.rejects(waiting, /closed/)
})

test('aborting the producer rejects a pending admission', async t => {
  const client = clientWithSocket(t)
  const controller = new AbortController()
  const stream = await client.jobs.openInputStream('a', { signal: controller.signal })
  const pending = stream.sendSerialized(bytes)
  controller.abort()
  await assert.rejects(pending, /aborted/)
})
