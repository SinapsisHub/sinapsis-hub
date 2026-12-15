import {
  localAccess,
  paths,
  terminalJob,
  type AgentDefinition,
  type AgentDetailResponse,
  type AgentResponse,
  type AgentsResponse,
  type ApprovalRequest,
  type ApprovalResponse,
  type HealthResponse,
  type JobActionResponse,
  type JobResponse,
  type LogsResponse,
  type StartJobRequest,
  type StartJobResponse,
} from './contracts.js'
import { decodeEventFrame, decodeReplay, type LocalJobEvent } from './protocol.js'
import { LocalInputStream, type InputStreamOptions } from './input-stream.js'

export interface ClientConfig {
  baseUrl: string
  fetch?: typeof fetch
  /** Optional workstation token; never a cloud credential. */
  accessToken?: string
}
export interface ReplayPage {
  events: LocalJobEvent[]
  streamId: string
  nextCursor: number
  truncated: boolean
  hasMore: boolean
}
export interface LogOptions {
  after?: number
  limit?: number
  streamId?: string
  agentId?: string
  instanceId?: string
  jobId?: string
  signal?: AbortSignal
}
export interface EventOptions {
  after?: number
  jobId?: string
  signal?: AbortSignal
  limit?: number
}
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: unknown,
  ) {
    super(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
}
export class SinapsisAPIClient {
  private readonly base: URL
  private readonly fetcher: typeof fetch
  private readonly accessToken: string
  constructor(config: ClientConfig) {
    this.base = new URL(config.baseUrl, typeof location === 'undefined' ? undefined : location.origin)
    if (
      !['http:', 'https:'].includes(this.base.protocol) ||
      this.base.username ||
      this.base.password ||
      this.base.search ||
      this.base.hash
    ) {
      throw new Error('Invalid API base URL')
    }
    this.base.pathname = this.base.pathname.replace(/\/+$/, '') + '/'
    this.accessToken = config.accessToken ?? ''
    if (this.accessToken && !/^[A-Za-z0-9_-]{32,256}$/.test(this.accessToken)) {
      throw new Error('Invalid local access token')
    }
    if (
      this.accessToken &&
      this.base.protocol === 'http:' &&
      !['localhost', '127.0.0.1', '[::1]'].includes(this.base.hostname)
    ) {
      throw new Error('Use HTTPS for a network-accessible protected runtime')
    }
    this.fetcher = config.fetch ?? globalThis.fetch.bind(globalThis)
  }
  private url(path: string): URL {
    return new URL(path, this.base)
  }
  private async request(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<Response> {
    const headers = new Headers()
    if (this.accessToken) headers.set(localAccess.tokenHeader, this.accessToken)
    if (body !== undefined) headers.set('Content-Type', 'application/json')
    const response = await this.fetcher(this.url(path), {
      method,
      signal,
      credentials: 'omit',
      cache: 'no-store',
      redirect: 'error',
      headers,
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    })
    if (!response.ok) {
      let detail: unknown = `HTTP ${response.status}`
      try {
        detail = (await response.json()).detail ?? detail
      } catch {
        /* Non-JSON server error. */
      }
      throw new ApiError(response.status, detail)
    }
    return response
  }
  private async json<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
    return (await this.request(path, method, body, signal)).json() as Promise<T>
  }
  health = (signal?: AbortSignal) => this.json<HealthResponse>(paths.health, 'GET', undefined, signal)
  readonly agents = {
    list: (signal?: AbortSignal) => this.json<AgentsResponse>(paths.agents, 'GET', undefined, signal),
    inspect: (id: string, signal?: AbortSignal) =>
      this.json<AgentDetailResponse>(paths.agent(id), 'GET', undefined, signal),
    validate: (yaml: string, signal?: AbortSignal) =>
      this.json<AgentDefinition>(paths.validateAgent, 'POST', { yaml }, signal),
    start: (definition: AgentDefinition, signal?: AbortSignal) =>
      this.json<AgentResponse>(paths.agents, 'POST', definition, signal),
    stop: (id: string, signal?: AbortSignal) => this.json<AgentResponse>(paths.agent(id), 'DELETE', undefined, signal),
  }
  /** Read diagnostics separately from AI data events. */
  readonly logs = {
    read: (options: LogOptions = {}) => {
      const params = new URLSearchParams({ after: String(options.after ?? 0), limit: String(options.limit ?? 250) })
      if (options.streamId) params.set('stream_id', options.streamId)
      if (options.agentId) params.set('agent_id', options.agentId)
      if (options.instanceId) params.set('instance_id', options.instanceId)
      if (options.jobId) params.set('job_id', options.jobId)
      return this.json<LogsResponse>(`${paths.logs}?${params}`, 'GET', undefined, options.signal)
    },
  }
  readonly jobs = {
    openInputStream: (agentId: string, options: InputStreamOptions = {}) => {
      const url = this.url(paths.agentInputSocket(agentId))
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      url.searchParams.set('overflow_policy', options.overflowPolicy ?? 'block')
      const protocols = this.accessToken
        ? [localAccess.websocketProtocol, `${localAccess.websocketTokenPrefix}${this.accessToken}`]
        : undefined
      return LocalInputStream.open(url, protocols, agentId, options.signal)
    },
    start: (body: StartJobRequest, signal?: AbortSignal) =>
      this.json<StartJobResponse>(paths.jobs, 'POST', body, signal),
    status: (id: string, signal?: AbortSignal) => this.json<JobResponse>(paths.job(id), 'GET', undefined, signal),
    cancel: (id: string, signal?: AbortSignal) =>
      this.json<JobActionResponse>(paths.cancel(id), 'POST', undefined, signal),
    feedback: (id: string, body: ApprovalRequest, signal?: AbortSignal) =>
      this.json<ApprovalResponse>(paths.feedback(id), 'POST', body, signal),
  }
  async replay(agentId: string, options: EventOptions = {}): Promise<ReplayPage> {
    const params = new URLSearchParams({ after: String(options.after ?? 0), limit: String(options.limit ?? 4) })
    if (options.jobId) params.set('job_id', options.jobId)
    const response = await this.request(`${paths.agentEvents(agentId)}?${params}`, 'GET', undefined, options.signal)
    const header = (name: string) => response.headers.get(`X-Sinapsis-${name}`)
    const streamId = header('Stream-Id')
    const next = header('Next-Cursor')
    const nextCursor = Number(next)
    if (!streamId || next === null || !Number.isSafeInteger(nextCursor) || nextCursor < 0) {
      throw new Error('Missing or invalid replay metadata')
    }
    return {
      events: decodeReplay(new Uint8Array(await response.arrayBuffer())),
      streamId,
      nextCursor,
      truncated: header('Truncated') === 'true',
      hasMore: header('Has-More') === 'true',
    }
  }
  /** Raw event subscription, independent of job completion. Call close to release it. */
  subscribe(
    agentId: string,
    onEvent: (event: LocalJobEvent) => void,
    onError: (error: Error) => void,
    options: EventOptions & { onComplete?: () => void } = {},
  ): () => void {
    const url = this.url(paths.agentSocket(agentId))
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    if (options.after !== undefined) url.searchParams.set('after', String(options.after))
    if (options.jobId) url.searchParams.set('job_id', options.jobId)
    if (options.signal?.aborted) return () => {}
    const protocols = this.accessToken
      ? [localAccess.websocketProtocol, `${localAccess.websocketTokenPrefix}${this.accessToken}`]
      : undefined
    const socket = new WebSocket(url, protocols)
    socket.binaryType = 'arraybuffer'
    let closed = false
    const close = () => {
      if (closed) return
      closed = true
      options.signal?.removeEventListener('abort', close)
      socket.close()
    }
    options.signal?.addEventListener('abort', close, { once: true })
    socket.addEventListener('message', message => {
      if (!closed) {
        try {
          if (!(message.data instanceof ArrayBuffer)) throw new Error('Expected binary event')
          onEvent(decodeEventFrame(new Uint8Array(message.data)))
        } catch (error) {
          close()
          onError(error instanceof Error ? error : new Error(String(error)))
        }
      }
    })
    socket.addEventListener('close', event => {
      if (!closed) {
        close()
        if (event.code === 1000 && options.onComplete) options.onComplete()
        else onError(new Error(`Event socket closed (${event.code}); replay from last cursor`))
      }
    })
    return close
  }
  /** Observe the existing result WebSocket until a continuous job drains. */
  async followStream(
    agentId: string,
    jobId: string,
    onEvent: (event: LocalJobEvent) => void,
    options: EventOptions = {},
  ): Promise<JobResponse> {
    options.signal?.throwIfAborted()
    await new Promise<void>((resolve, reject) => {
      const abort = () => finish(options.signal?.reason ?? new Error('Observation aborted'))
      const finish = (error?: unknown) => {
        options.signal?.removeEventListener('abort', abort)
        close()
        if (error !== undefined) reject(error)
        else resolve()
      }
      const close = this.subscribe(agentId, event => {
        if (event.metadata.agent_id !== agentId || event.metadata.job_id !== jobId)
          throw new Error('Mismatched stream event')
        onEvent(event)
      }, finish, { ...options, after: options.after ?? 0, jobId, onComplete: () => finish() })
      options.signal?.addEventListener('abort', abort, { once: true })
    })
    const status = await this.jobs.status(jobId, options.signal)
    if (status.agent_id !== agentId || !terminalJob(status.status)) throw new Error('Stream closed before job completion')
    return status
  }
  /** Poll the retained journal, including a final drain after terminal status.
   * This is useful for a finite job without requiring a terminal WebSocket event. */
  async followJob(
    agentId: string,
    jobId: string,
    onEvent: (event: LocalJobEvent) => void,
    options: EventOptions & {
      onStatus?: (status: JobResponse) => void
      onTruncated?: () => void
      intervalMs?: number
    } = {},
  ): Promise<JobResponse> {
    let cursor = options.after ?? 0
    let streamId: string | undefined
    const drain = async () => {
      let more: boolean
      do {
        const priorCursor = cursor
        const page = await this.replay(agentId, { ...options, after: cursor, jobId })
        if (streamId && streamId !== page.streamId) {
          throw new Error('Runtime restarted; event cursor is no longer valid')
        }
        streamId = page.streamId
        if (page.truncated) options.onTruncated?.()
        for (const event of page.events) {
          if (
            event.metadata.stream_id !== streamId ||
            event.metadata.agent_id !== agentId ||
            event.metadata.job_id !== jobId
          ) {
            throw new Error('Mismatched replay event')
          }
          if (event.metadata.cursor > cursor) {
            onEvent(event)
            cursor = event.metadata.cursor
          }
        }
        if (page.nextCursor < cursor) throw new Error('Replay cursor moved backwards')
        if (page.hasMore && page.nextCursor <= priorCursor) throw new Error('Replay made no progress')
        cursor = page.nextCursor
        more = page.hasMore
      } while (more)
    }
    while (true) {
      options.signal?.throwIfAborted()
      const status = await this.jobs.status(jobId, options.signal)
      if (status.agent_id !== agentId) throw new Error('Job belongs to a different agent')
      options.onStatus?.(status)
      await drain()
      if (terminalJob(status.status)) return status
      await delay(options.intervalMs ?? 500, options.signal)
    }
  }
}
function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason)
      return
    }
    const cleanup = () => signal?.removeEventListener('abort', abort)
    const timer = setTimeout(() => {
      cleanup()
      resolve()
    }, ms)
    const abort = () => {
      clearTimeout(timer)
      cleanup()
      reject(signal?.reason)
    }
    signal?.addEventListener('abort', abort, { once: true })
  })
}
