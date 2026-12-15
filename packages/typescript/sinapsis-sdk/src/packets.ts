import { createDataContainer, wireDataclass, type WireDataclass, type WireDescriptor } from './protocol.js'

/** Collection names are the native DataContainer fields, not UI-specific types. */
export const packetCollections = {
  AudioPacket: 'audios',
  BinaryPacket: 'binary_data',
  DataFramePacket: 'data_frames',
  FilePacket: 'files',
  ImagePacket: 'images',
  LLMConversationPacket: 'llm_conversations',
  TextPacket: 'texts',
  TimeSeriesPacket: 'time_series',
} as const

export type PacketName = keyof typeof packetCollections
export type DataFrameLibrary = 'pandas' | 'polars'
const packetModule = 'sinapsis_core.data_containers.data_packet'
const maxBytes = 16 * 1024 * 1024

/** Compose native packets without replacing any of the other collections. */
export function composeDataContainer(
  packets: readonly WireDataclass[],
  genericData: Record<string, unknown> = {},
): WireDataclass {
  const fields: Record<string, WireDataclass[]> = {}
  for (const packet of packets) {
    const name = packet.name.slice(packetModule.length + 1) as PacketName
    if (!Object.hasOwn(packetCollections, name) || packet.name !== `${packetModule}.${name}`) {
      throw new Error(`Unsupported packet: ${packet.name}`)
    }
    const collection = packetCollections[name]
    const items = (fields[collection] ??= [])
    items.push(packet)
  }
  return createDataContainer({ ...fields, generic_data: genericData })
}

function numericArray(values: readonly number[] | Float32Array, shape: number[], dtype: '<f4' | '<f8'): WireDescriptor {
  const width = dtype === '<f4' ? 4 : 8
  if (!values.length || values.length * width > maxBytes || shape.reduce((size, n) => size * n, 1) !== values.length) {
    throw new Error('Invalid or oversized numeric array')
  }
  const data = new Uint8Array(values.length * width)
  const view = new DataView(data.buffer)
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error('Array values must be finite numbers')
    if (dtype === '<f4') view.setFloat32(i * width, values[i], true)
    else view.setFloat64(i * width, values[i], true)
  }
  return {
    __type__: 'array',
    version: 1,
    library: 'numpy',
    codec: 'raw',
    metadata: { shape, dtype, order: 'C' },
    payload: { kind: 'inline', inline: { data } },
  }
}

/** Mono float32 PCM samples, not compressed browser recording bytes. */
export function createAudioPacket(samples: Float32Array, sampleRate: number): WireDataclass {
  if (!Number.isInteger(sampleRate) || sampleRate < 1 || sampleRate > 384000)
    throw new Error('Invalid audio sample rate')
  return wireDataclass(`${packetModule}.AudioPacket`, {
    content: numericArray(samples, [samples.length], '<f4'),
    sample_rate: sampleRate,
    audio_duration: samples.length / sampleRate,
  })
}

/** Numeric time series; optional covariates can be supplied with wireDataclass. */
export function createTimeSeriesPacket(values: readonly number[] | readonly (readonly number[])[]): WireDataclass {
  if (!Array.isArray(values) || !values.length) throw new Error('Enter at least one time-series value')
  if (Array.isArray(values[0])) {
    const rows = values as readonly (readonly number[])[]
    const columns = rows[0].length
    if (!columns || rows.some(row => !Array.isArray(row) || row.length !== columns))
      throw new Error('Time-series rows must have equal lengths')
    return wireDataclass(`${packetModule}.TimeSeriesPacket`, {
      content: numericArray(rows.flat(), [rows.length, columns], '<f8'),
    })
  }
  return wireDataclass(`${packetModule}.TimeSeriesPacket`, {
    content: numericArray(values as readonly number[], [values.length], '<f8'),
  })
}

export function createLLMConversationPacket(content: string, systemPrompt?: string): WireDataclass {
  return wireDataclass(`${packetModule}.LLMConversationPacket`, {
    content,
    ...(systemPrompt === undefined ? {} : { system_prompt: systemPrompt }),
  })
}

/** File contents travel as bytes; source carries the original basename. */
export function createFilePacket(bytes: Uint8Array, filename: string): WireDataclass {
  if (bytes.byteLength > maxBytes) {
    throw new Error('File exceeds 16 MB')
  }
  if (
    !filename.trim() ||
    filename.includes('/') ||
    filename.includes('\\') ||
    filename.includes('\0') ||
    filename === '.' ||
    filename === '..'
  ) {
    throw new Error('Invalid file name')
  }
  return wireDataclass(`${packetModule}.FilePacket`, {
    content: bytes,
    source: filename,
  })
}

/** Arrow IPC stream bytes, matching the canonical pandas/polars codecs. */
export function createDataFramePacket(arrowStream: Uint8Array, library: DataFrameLibrary = 'pandas'): WireDataclass {
  if (!arrowStream.length || arrowStream.length > maxBytes) throw new Error('Invalid or oversized Arrow IPC stream')
  if (library !== 'pandas' && library !== 'polars') throw new Error('Unsupported dataframe library')
  // Arrow file format is not the IPC stream consumed by Python ipc.open_stream.
  if (new TextDecoder().decode(arrowStream.subarray(0, 6)) === 'ARROW1')
    throw new Error('Use Arrow IPC stream format, not Arrow file format')
  const content: WireDescriptor = {
    __type__: 'dataframe',
    version: 1,
    library,
    codec: 'arrow',
    metadata: { format: 'arrow-ipc-stream' },
    payload: { kind: 'inline', inline: { data: arrowStream } },
  }
  return wireDataclass(`${packetModule}.DataFramePacket`, { content })
}
