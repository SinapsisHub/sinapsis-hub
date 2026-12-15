/** Canonical sinapsis-data v1 wire values. No legacy cloud interpretation. */
import { decode, decodeMulti, encode, ExtensionCodec, ExtData } from '@msgpack/msgpack'

export const PROTOCOL_NAME = 'sinapsis-data'
export const PROTOCOL_MAJOR = 1
export const PROTOCOL_MINOR = 0
export const PROTOCOL_EXT_CODE = 42
export const MAX_FRAME_BYTES = 100 * 1024 * 1024 // Browser safety bound, local router event limit.
export enum SentinelCode {
  EmptyContainer = 1,
  EmptyPacket = 2,
  NullValue = 3,
  Heartbeat = 4,
  EndOfStream = 5,
}
export class ProtocolSentinel {
  constructor(readonly code: SentinelCode) {
    if (!Number.isInteger(code) || code < 1 || code > 5) throw new Error('Unknown Sinapsis sentinel')
  }
}
export interface WireDataclass {
  __type__: 'dataclass'
  name: string
  version: number
  fields: Record<string, unknown>
}
export interface WireDescriptor {
  __type__: string
  version: number
  library?: string
  codec?: string
  metadata?: Record<string, unknown>
  payload?: {
    kind: 'inline' | 'artifact'
    inline?: { data: Uint8Array; sha256?: string }
    artifact?: unknown
    extras?: unknown
  }
}
export interface EnvelopeError {
  code: string
  message: string
  details?: string | null
}
export interface SSEEnvelope {
  agent_id?: string | null
  job_id?: string | null
  agent_status?: string | null
  data?: unknown
  errors: EnvelopeError[]
  event_type: string
  request_type?: string | null
}
export interface EventMetadata {
  version: number
  stream_id: string
  cursor: number
  created_ns: bigint | number
  agent_id: string
  instance_id: string
  job_id?: string | null
  input_sequence?: number
}
export interface LocalJobEvent {
  metadata: EventMetadata
  envelope: SSEEnvelope
}

const extensions = new ExtensionCodec()
extensions.register({
  type: PROTOCOL_EXT_CODE,
  encode: (value: unknown) => (value instanceof ProtocolSentinel ? Uint8Array.of(value.code) : null),
  decode: (bytes: Uint8Array) => {
    if (bytes.length !== 1) throw new Error('Invalid Sinapsis sentinel')
    return new ProtocolSentinel(bytes[0] as SentinelCode)
  },
})
const options = { extensionCodec: extensions, useBigInt64: true }
export function isRecord(value: unknown): value is Record<string, unknown> {
  return (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    !(value instanceof Uint8Array) &&
    !(value instanceof ProtocolSentinel) &&
    !(value instanceof ExtData) &&
    !(value instanceof Date)
  )
}
function checkSize(bytes: Uint8Array): void {
  if (!bytes.length || bytes.length > MAX_FRAME_BYTES) throw new Error('Invalid or oversized Sinapsis frame')
}
function validateValues(value: unknown, depth = 0): void {
  if (depth > 64) throw new Error('Sinapsis nesting limit exceeded')
  if (value instanceof ExtData || value instanceof Date) throw new Error('Unsupported MessagePack extension')
  if (Array.isArray(value)) for (const item of value) validateValues(item, depth + 1)
  else if (isRecord(value)) for (const item of Object.values(value)) validateValues(item, depth + 1)
}
function wirePayload(value: unknown, kind: 'container' | 'sse-envelope'): unknown {
  if (
    !isRecord(value) ||
    value.protocol !== PROTOCOL_NAME ||
    value.major !== PROTOCOL_MAJOR ||
    value.kind !== kind ||
    !('payload' in value)
  ) {
    throw new Error(`Invalid or unsupported Sinapsis ${kind} envelope`)
  }
  validateValues(value.payload)
  return value.payload
}
export function serializeDataContainer(value: WireDataclass | ProtocolSentinel): Uint8Array {
  validateValues(value)
  const bytes = encode(
    value instanceof ProtocolSentinel
      ? value
      : {
          protocol: PROTOCOL_NAME,
          major: PROTOCOL_MAJOR,
          minor: PROTOCOL_MINOR,
          kind: 'container',
          payload: value,
        },
    options,
  )
  checkSize(bytes)
  return bytes
}
export function deserializeDataContainer(bytes: Uint8Array): unknown {
  checkSize(bytes)
  const value = decode(bytes, options)
  return value instanceof ProtocolSentinel ? value : wirePayload(value, 'container')
}
function parseEnvelope(value: unknown): SSEEnvelope {
  const payload = wirePayload(value, 'sse-envelope')
  if (
    !isRecord(payload) ||
    (payload.event_type !== undefined && typeof payload.event_type !== 'string') ||
    (payload.errors !== undefined && !Array.isArray(payload.errors))
  )
    throw new Error('Invalid SSEEnvelope payload')
  return { event_type: 'data', errors: [], ...payload } as SSEEnvelope
}
export function deserializeSSEEnvelope(bytes: Uint8Array): SSEEnvelope {
  checkSize(bytes)
  return parseEnvelope(decode(bytes, options))
}
export function decodeEventFrame(bytes: Uint8Array): LocalJobEvent {
  checkSize(bytes)
  const frames = decodeMulti(bytes, options)
  const first = frames.next()
  const second = frames.next()
  const end = frames.next()
  if (first.done || second.done || !end.done || !isRecord(first.value)) throw new Error('Invalid event framing')
  const raw = first.value
  const cursor = Number(raw.cursor)
  if (
    raw.version !== 1 ||
    !Number.isSafeInteger(cursor) ||
    cursor < 1 ||
    typeof raw.stream_id !== 'string' ||
    typeof raw.agent_id !== 'string' ||
    typeof raw.instance_id !== 'string' ||
    !['number', 'bigint'].includes(typeof raw.created_ns)
  )
    throw new Error('Invalid event metadata')
  if (raw.input_sequence !== undefined && !['number', 'bigint'].includes(typeof raw.input_sequence))
    throw new Error('Invalid input correlation')
  const inputSequence = raw.input_sequence === undefined ? undefined : Number(raw.input_sequence)
  if (inputSequence !== undefined && (!Number.isSafeInteger(inputSequence) || inputSequence < 1))
    throw new Error('Invalid input correlation')
  return {
    metadata: { ...raw, cursor, ...(inputSequence === undefined ? {} : { input_sequence: inputSequence }) } as unknown as EventMetadata,
    envelope: parseEnvelope(second.value),
  }
}
/** Replay uses a 4-byte network-order frame length followed by one WebSocket frame. */
export function decodeReplay(bytes: Uint8Array): LocalJobEvent[] {
  const events: LocalJobEvent[] = []
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let offset = 0
  while (offset < bytes.length) {
    if (bytes.length - offset < 4) throw new Error('Truncated replay length')
    const length = view.getUint32(offset)
    offset += 4
    if (!length || length > MAX_FRAME_BYTES || length > bytes.length - offset)
      throw new Error('Invalid replay frame length')
    events.push(decodeEventFrame(bytes.subarray(offset, offset + length)))
    offset += length
  }
  return events
}
const packetModule = 'sinapsis_core.data_containers.data_packet'
export function wireDataclass(name: string, fields: Record<string, unknown>, version = 1): WireDataclass {
  return { __type__: 'dataclass', name, version, fields }
}
export function createDataContainer(fields: Record<string, unknown>): WireDataclass {
  return wireDataclass(`${packetModule}.DataContainer`, fields)
}
export function createTextPacket(content: string): WireDataclass {
  return wireDataclass(`${packetModule}.TextPacket`, { content })
}
export function createBinaryPacket(content: Uint8Array): WireDataclass {
  return wireDataclass(`${packetModule}.BinaryPacket`, { content })
}
/** A browser image decoded into RGB pixels, converted to native OpenCV BGR uint8. */
export function createImagePacket(rgba: Uint8ClampedArray, width: number, height: number): WireDataclass {
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width < 1 ||
    height < 1 ||
    rgba.length !== width * height * 4 ||
    width * height * 3 > 16 * 1024 * 1024
  )
    throw new Error('Invalid or oversized image')
  const data = new Uint8Array(width * height * 3)
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    data[j] = rgba[i + 2]
    data[j + 1] = rgba[i + 1]
    data[j + 2] = rgba[i]
  }
  const content: WireDescriptor = {
    __type__: 'array',
    version: 1,
    library: 'numpy',
    codec: 'raw',
    metadata: { shape: [height, width, 3], dtype: '|u1', order: 'C' },
    payload: { kind: 'inline', inline: { data } },
  }
  return wireDataclass(`${packetModule}.ImagePacket`, { content })
}
export function toBase64(bytes: Uint8Array): string {
  const chunks: string[] = []
  for (let i = 0; i < bytes.length; i += 8192) chunks.push(String.fromCharCode(...bytes.subarray(i, i + 8192)))
  return btoa(chunks.join(''))
}
/** Projection for UI consumption; the original wire values remain accessible. */
export function dataclassFields(value: unknown): Record<string, unknown> | undefined {
  return isRecord(value) && value.__type__ === 'dataclass' && isRecord(value.fields) ? value.fields : undefined
}
