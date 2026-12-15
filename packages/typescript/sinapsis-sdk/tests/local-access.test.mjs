import assert from 'node:assert/strict'
import { test } from 'node:test'
import { SinapsisAPIClient, localAccess } from '../dist/index.js'

const accessToken = 'a'.repeat(43)

test('local access sends only the workstation credential to the configured endpoint', async () => {
  const client = new SinapsisAPIClient({
    baseUrl: 'https://workstation.example/api/',
    accessToken,
    fetch: async (url, init) => {
      assert.equal(url.href, 'https://workstation.example/api/v1/health')
      assert.equal(init.headers.get(localAccess.tokenHeader), accessToken)
      assert.equal(init.headers.has('Authorization'), false)
      assert.equal(init.credentials, 'omit')
      assert.equal(init.redirect, 'error')
      assert.equal(url.search, '')
      return Response.json({ status: 'ready', stream_id: 'runtime' })
    },
  })
  assert.equal((await client.health()).status, 'ready')
})

test('protected SDK connections reject unsafe HTTP endpoints and malformed tokens', () => {
  assert.throws(() => new SinapsisAPIClient({ baseUrl: 'http://worker.example/api/', accessToken }), /HTTPS/)
  assert.throws(() => new SinapsisAPIClient({ baseUrl: 'https://worker.example/api/', accessToken: 'short' }), /token/)
})

test('unprotected self-hosted client preserves existing no-token transport', async () => {
  const client = new SinapsisAPIClient({
    baseUrl: 'http://localhost:8005/api/',
    fetch: async (_url, init) => {
      assert.equal(init.headers.has(localAccess.tokenHeader), false)
      assert.equal(init.credentials, 'omit')
      return Response.json({ status: 'ready', stream_id: 'runtime' })
    },
  })
  assert.equal((await client.health()).status, 'ready')
})
