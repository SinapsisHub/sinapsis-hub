import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {
  SinapsisAPIClient,
  createDataContainer,
  createTextPacket,
  createImagePacket,
  deserializeDataContainer,
  serializeDataContainer,
  decodeEventFrame,
  decodeReplay,
  ProtocolSentinel,
  SentinelCode,
  paths,
  toBase64,
} from '../dist/index.js'

const fixture = JSON.parse(readFileSync(new URL('wire-fixtures.json', import.meta.url), 'utf8'))
const bytes = name => new Uint8Array(Buffer.from(fixture[name], 'base64'))

test('Python MessagePack wire fixture preserves Unicode, dataclass identity, bytes and 64-bit values', () => {
  const container = deserializeDataContainer(bytes('container'))
  assert.equal(container.__type__, 'dataclass')
  assert.equal(container.fields.texts[0].fields.content, 'Hello, 世界')
  assert.deepEqual(container.fields.generic_data.sample_bytes, Uint8Array.of(0, 255))
  assert.equal(container.fields.generic_data.counter, 2n ** 60n + 1n)
})
test('sentinel and unsupported major', () => {
  assert.equal(deserializeDataContainer(bytes('sentinel')).code, SentinelCode.EmptyContainer)
  assert.equal(toBase64(serializeDataContainer(new ProtocolSentinel(SentinelCode.EmptyContainer))), fixture.sentinel)
  assert.throws(() => deserializeDataContainer(bytes('unsupported')), /unsupported/i)
})
test('exact two-object event framing and length-prefixed replay', () => {
  const event = decodeEventFrame(bytes('frame'))
  assert.equal(event.metadata.created_ns, 1796800000000000001n)
  assert.equal(event.metadata.job_id, 'fixture-job')
  assert.deepEqual(
    decodeReplay(bytes('replay')).map(e => e.metadata.cursor),
    [1, 2],
  )
  assert.throws(() => decodeReplay(bytes('replay').subarray(0, -1)), /length/i)
  assert.throws(() => decodeEventFrame(bytes('frame').subarray(0, -1)))
})
test('text and RGB-to-BGR array packet encoding', () => {
  const value = createDataContainer({
    texts: [createTextPacket('text')],
    images: [createImagePacket(new Uint8ClampedArray([1, 2, 3, 255]), 1, 1)],
  })
  const result = deserializeDataContainer(serializeDataContainer(value))
  assert.equal(result.fields.texts[0].fields.content, 'text')
  assert.deepEqual(result.fields.images[0].fields.content.payload.inline.data, Uint8Array.of(3, 2, 1))
  assert.deepEqual(result.fields.images[0].fields.content.metadata.shape, [1, 1, 3])
})
test('local client resolves API prefix without auth credentials', async () => {
  const requests = []
  const client = new SinapsisAPIClient({
    baseUrl: 'http://localhost:8005/api',
    fetch: async (url, init) => {
      requests.push({ url: String(url), init })
      return Response.json({ job_id: 'j', agent_id: 'a', status: 'queued' })
    },
  })
  await client.jobs.start({ agent_id: 'a', payload: 'AA==' })
  assert.equal(requests[0].url, 'http://localhost:8005/api/v1/jobs')
  assert.equal(requests[0].init.credentials, 'omit')
  assert.equal(requests[0].init.headers.Authorization, undefined)
  assert.deepEqual(JSON.parse(requests[0].init.body), { agent_id: 'a', payload: 'AA==' })
  assert.equal(paths.job('a/b'), 'v1/jobs/a%2Fb')
})
test('followJob drains every replay page after terminal status', async () => {
  let pages = 0
  const replay = bytes('replay')
  const frameLength = new DataView(replay.buffer).getUint32(0) + 4
  const client = new SinapsisAPIClient({
    baseUrl: 'http://localhost:8005/api/',
    fetch: async url => {
      if (url.pathname.endsWith('/jobs/fixture-job'))
        return Response.json({
          job_id: 'fixture-job',
          agent_id: 'fixture-agent',
          instance_id: 'fixture-instance',
          status: 'completed',
        })
      pages++
      return new Response(pages === 1 ? replay.subarray(0, frameLength) : replay.subarray(frameLength), {
        headers: {
          'X-Sinapsis-Stream-Id': 'fixture-stream',
          'X-Sinapsis-Next-Cursor': String(pages),
          'X-Sinapsis-Has-More': String(pages === 1),
          'X-Sinapsis-Truncated': 'false',
        },
      })
    },
  })
  const seen = []
  const final = await client.followJob('fixture-agent', 'fixture-job', event => seen.push(event.metadata.cursor))
  assert.equal(final.status, 'completed')
  assert.deepEqual(seen, [1, 2])
})

test('local console reads cursor and filters without cloud credentials', async () => {
  const client = new SinapsisAPIClient({
    baseUrl: 'http://localhost:3000/local-api/',
    fetch: async (url, init) => {
      assert.equal(url.pathname, '/local-api/v1/logs')
      assert.equal(url.searchParams.get('after'), '9')
      assert.equal(url.searchParams.get('stream_id'), 'generation')
      assert.equal(url.searchParams.get('agent_id'), 'a')
      assert.equal(url.searchParams.get('instance_id'), 'i')
      assert.equal(url.searchParams.get('job_id'), 'j')
      assert.equal(init.credentials, 'omit')
      return Response.json({
        stream_id: 'generation',
        entries: [],
        next_cursor: 10,
        oldest_cursor: 1,
        latest_cursor: 10,
        truncated: false,
        reset: false,
        has_more: false,
      })
    },
  })
  const result = await client.logs.read({ after: 9, streamId: 'generation', agentId: 'a', instanceId: 'i', jobId: 'j' })
  assert.equal(result.next_cursor, 10)
})
