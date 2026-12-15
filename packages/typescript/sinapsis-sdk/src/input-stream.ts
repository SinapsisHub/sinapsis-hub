import type { InputAccepted, InputOverflowPolicy, InputStreamReady } from './contracts.js'
import { isRecord, serializeDataContainer, type WireDataclass } from './protocol.js'

export interface InputStreamOptions {
  overflowPolicy?: InputOverflowPolicy
  signal?: AbortSignal
}

export class InputStreamRejected extends Error {
  constructor(readonly code: string, detail: string) {
    super(detail)
  }
}

interface PendingControl {
  resolve: (message: Record<string, unknown>) => void
  reject: (error: Error) => void
}

/** One input WebSocket; send waits for admission, never for inference. */
export class LocalInputStream {
  readonly jobId: string
  readonly agentId: string
  readonly maxFrameBytes: number
  private sequence = 0
  private ended = false

  private constructor(
    private readonly channel: InputChannel,
    ready: InputStreamReady,
  ) {
    this.jobId = ready.job_id
    this.agentId = ready.agent_id
    this.maxFrameBytes = ready.max_frame_bytes
  }

  static async open(url: URL, protocols: string[] | undefined, agentId: string, signal?: AbortSignal): Promise<LocalInputStream> {
    signal?.throwIfAborted()
    const channel = new InputChannel(new WebSocket(url, protocols), signal)
    try {
      const ready = await channel.receive()
      if (
        ready.type !== 'ready' ||
        typeof ready.job_id !== 'string' ||
        ready.agent_id !== agentId ||
        typeof ready.max_frame_bytes !== 'number' ||
        !Number.isSafeInteger(ready.max_frame_bytes) ||
        ready.max_frame_bytes < 1
      ) throw new Error('Invalid input stream handshake')
      return new LocalInputStream(channel, ready as unknown as InputStreamReady)
    } catch (error) {
      channel.close()
      throw error
    }
  }

  async send(container: WireDataclass): Promise<InputAccepted> {
    this.channel.requireIdle()
    return this.sendSerialized(serializeDataContainer(container))
  }

  /** Submit existing native wire bytes without reserializing them. */
  async sendSerialized(bytes: Uint8Array): Promise<InputAccepted> {
    this.channel.requireIdle()
    if (this.ended) throw new Error('Input has ended')
    if (!bytes.byteLength || bytes.byteLength > this.maxFrameBytes) throw new Error('Invalid or oversized input frame')
    try {
      const ack = await this.channel.exchange(bytes)
      if (
        ack.type !== 'accepted' || ack.input_sequence !== this.sequence + 1 ||
        (ack.dropped_sequence !== null && (
          typeof ack.dropped_sequence !== 'number' || !Number.isSafeInteger(ack.dropped_sequence) ||
          ack.dropped_sequence < 1 || ack.dropped_sequence > this.sequence
        ))
      ) throw new Error('Invalid input acknowledgement')
      this.sequence++
      return ack as unknown as InputAccepted
    } catch (error) {
      this.close()
      throw error
    }
  }

  /** Drain accepted inputs; does not close the separate output WebSocket. */
  async endInput(): Promise<void> {
    if (this.ended) return
    this.channel.requireIdle()
    try {
      const ack = await this.channel.exchange(JSON.stringify({ type: 'end_input' }))
      if (ack.type !== 'ended') throw new Error('Invalid end-of-input acknowledgement')
      this.ended = true
    } finally {
      this.close()
    }
  }

  /** Without endInput(), disconnection cancels the job. */
  close(): void {
    this.channel.close()
  }
}

/** A single outstanding request bounds browser send buffers without a second queue. */
class InputChannel {
  private pending: PendingControl | undefined
  private failure: Error | undefined
  private readonly abort: () => void

  constructor(private readonly socket: WebSocket, private readonly signal?: AbortSignal) {
    this.abort = () => this.close(new Error('Input stream aborted'))
    signal?.addEventListener('abort', this.abort, { once: true })
    socket.addEventListener('message', event => {
      try {
        if (typeof event.data !== 'string') throw new Error('Expected JSON input acknowledgement')
        const message: unknown = JSON.parse(event.data)
        if (!isRecord(message)) throw new Error('Invalid input control message')
        if (message.type === 'error') {
          if (typeof message.code !== 'string' || typeof message.detail !== 'string') throw new Error('Invalid input error')
          throw new InputStreamRejected(message.code, message.detail)
        }
        const pending = this.pending
        if (!pending) throw new Error('Unexpected input acknowledgement')
        this.pending = undefined
        pending.resolve(message)
      } catch (error) {
        this.close(error instanceof Error ? error : new Error(String(error)))
      }
    })
    socket.addEventListener('error', () => this.close(new Error('Input WebSocket failed')))
    socket.addEventListener('close', event => this.close(new Error(`Input WebSocket closed (${event.code})`)))
  }

  requireIdle(): void {
    if (this.failure) throw this.failure
    if (this.pending) throw new Error('Wait for the previous input acknowledgement')
  }

  receive(): Promise<Record<string, unknown>> {
    this.requireIdle()
    return new Promise((resolve, reject) => { this.pending = { resolve, reject } })
  }

  exchange(value: string | Uint8Array): Promise<Record<string, unknown>> {
    this.requireIdle()
    if (this.socket.readyState !== WebSocket.OPEN) throw new Error('Input WebSocket is not open')
    const response = this.receive()
    try {
      // A typed array view is sent as binary without converting it to base64.
      this.socket.send(value as string | ArrayBufferView<ArrayBuffer>)
    } catch (error) {
      this.close(error instanceof Error ? error : new Error(String(error)))
    }
    return response
  }

  close(error = new Error('Input stream closed')): void {
    if (this.failure) return
    this.failure = error
    this.signal?.removeEventListener('abort', this.abort)
    const pending = this.pending
    this.pending = undefined
    pending?.reject(error)
    if (this.socket.readyState < WebSocket.CLOSING) this.socket.close()
  }
}
