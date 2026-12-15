import { createDataFramePacket, type DataFrameLibrary } from './packets.js'
import type { WireDataclass } from './protocol.js'
import { parseCsvRows } from './csv.js'

/** Convert tabular JSON to the same Arrow stream used by the Python codecs. */
export async function dataFrameFromRows(rows: unknown, library: DataFrameLibrary = 'pandas'): Promise<WireDataclass> {
  if (!Array.isArray(rows) || !rows.length || rows.length > 10000)
    throw new Error('Enter 1–10,000 rows as a JSON array of objects')
  if (rows.some(row => !row || Array.isArray(row) || typeof row !== 'object'))
    throw new Error('Every row must be an object')
  const records = rows as Record<string, unknown>[]
  const columns = Object.keys(records[0])
  if (
    !columns.length ||
    columns.length > 128 ||
    columns.some(key => ['__proto__', 'constructor', 'prototype'].includes(key))
  )
    throw new Error('Invalid dataframe column names or count')
  if (records.some(row => Object.keys(row).length !== columns.length || columns.some(key => !Object.hasOwn(row, key))))
    throw new Error('Every row must have the same columns')
  for (const key of columns) {
    const kinds = new Set(records.filter(row => row[key] !== null).map(row => typeof row[key]))
    if (kinds.size > 1 || [...kinds].some(kind => !['string', 'boolean', 'number'].includes(kind)))
      throw new Error(`Column ${key} must contain one scalar type (or null)`)
    if (records.some(row => typeof row[key] === 'number' && !Number.isFinite(row[key])))
      throw new Error(`Column ${key} contains an invalid number`)
  }
  const { tableFromJSON, tableToIPC } = await import('apache-arrow')
  return createDataFramePacket(tableToIPC(tableFromJSON(records), 'stream'), library)
}

/** Convert CSV into the same canonical Arrow IPC DataFrame packet as JSON rows. */
export async function dataFrameFromCsv(csv: string, library: DataFrameLibrary = 'pandas'): Promise<WireDataclass> {
  return dataFrameFromRows(parseCsvRows(csv), library)
}

/** Normalize either Arrow IPC file or stream input to the canonical stream. */
export async function dataFrameFromArrow(
  bytes: Uint8Array,
  library: DataFrameLibrary = 'pandas',
): Promise<WireDataclass> {
  if (!bytes.length || bytes.length > 16 * 1024 * 1024) throw new Error('Invalid or oversized Arrow input')
  const { tableFromIPC, tableToIPC } = await import('apache-arrow')
  return createDataFramePacket(tableToIPC(tableFromIPC(bytes), 'stream'), library)
}

export interface DataFramePreview {
  columns: string[]
  rows: unknown[][]
  rowCount: number
  columnCount: number
}

/** A bounded preview, while the original bytes remain available for download. */
export async function previewDataFrame(bytes: Uint8Array): Promise<DataFramePreview> {
  if (!bytes.length || bytes.length > 24 * 1024 * 1024) throw new Error('DataFrame exceeds the preview limit')
  const { tableFromIPC } = await import('apache-arrow')
  const table = tableFromIPC(bytes)
  const columns: string[] = table.schema.fields.slice(0, 30).map((field: { name: string }) => field.name)
  const rows: unknown[][] = []
  for (let i = 0; i < Math.min(50, table.numRows); i++) {
    rows.push(columns.map((_, column) => table.getChildAt(column)?.get(i) ?? null))
  }
  return { columns, rows, rowCount: table.numRows, columnCount: table.numCols }
}
