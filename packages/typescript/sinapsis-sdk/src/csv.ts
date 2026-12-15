/** CSV parsing and scalar inference, independent of browser APIs and Arrow. */
type CsvValue = string | number | boolean | null

const maxRows = 10_000
const maxColumns = 128
const maxBytes = 16 * 1024 * 1024

function parseRecords(input: string): string[][] {
  if (input.length > maxBytes || new TextEncoder().encode(input).byteLength > maxBytes) {
    throw new Error('CSV exceeds 16 MB')
  }

  const text = input.replace(/^\uFEFF/, '')
  const records: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  let closedQuote = false

  function appendField(): void {
    row.push(field)
    if (row.length > maxColumns) {
      throw new Error('CSV exceeds 128 columns')
    }
    field = ''
    closedQuote = false
  }

  function appendRow(): void {
    // Ignore physically blank lines, but preserve explicitly empty cells.
    if (row.length === 0 && field === '' && !closedQuote) {
      return
    }
    appendField()
    records.push(row)
    if (records.length > maxRows + 1) {
      throw new Error('CSV exceeds 10,000 data rows')
    }
    row = []
  }

  for (let i = 0; i < text.length; i++) {
    const char = text[i]
    if (quoted) {
      if (char !== '"') {
        field += char
      } else if (text[i + 1] === '"') {
        field += '"'
        i++
      } else {
        quoted = false
        closedQuote = true
      }
    } else if (char === ',') {
      appendField()
    } else if (char === '\r' || char === '\n') {
      appendRow()
      if (char === '\r' && text[i + 1] === '\n') {
        i++
      }
    } else if (closedQuote) {
      throw new Error('Unexpected character after closing CSV quote')
    } else if (char === '"') {
      if (field !== '') {
        throw new Error('Unexpected quote in unquoted CSV field')
      }
      quoted = true
    } else {
      field += char
    }
  }

  if (quoted) {
    throw new Error('Unclosed quoted CSV field')
  }
  appendRow()
  return records
}

function numericValue(value: string): number | null {
  // Preserve identifiers with leading zeroes and integers outside JS's safe range.
  const text = value.trim()
  if (!/^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) {
    return null
  }

  const result = Number(text)
  if (!Number.isFinite(result) || (Number.isInteger(result) && !Number.isSafeInteger(result))) {
    return null
  }
  return result
}

function inferColumn(values: string[]): CsvValue[] {
  const nonEmpty = values.filter(value => value.trim() !== '')
  const isBoolean = nonEmpty.length > 0 && nonEmpty.every(value => /^(true|false)$/i.test(value.trim()))
  const isNumber = nonEmpty.length > 0 && nonEmpty.every(value => numericValue(value) !== null)

  return values.map(value => {
    if (value.trim() === '') {
      return null
    }
    if (isBoolean) {
      return value.trim().toLowerCase() === 'true'
    }
    if (isNumber) {
      return numericValue(value)
    }
    return value
  })
}

/** Parse UTF-8 CSV with a header row into homogeneous scalar columns. */
export function parseCsvRows(input: string): Record<string, CsvValue>[] {
  const [header, ...rows] = parseRecords(input)
  if (!header || rows.length === 0) {
    throw new Error('CSV must contain a header and at least one data row')
  }

  const names = header.map(name => name.trim())
  const reserved = new Set(['__proto__', 'constructor', 'prototype'])
  if (new Set(names).size !== names.length || names.some(name => !name || reserved.has(name))) {
    throw new Error('CSV column names must be unique, nonempty and valid')
  }
  for (const [index, row] of rows.entries()) {
    if (row.length !== names.length) {
      throw new Error(`CSV data row ${index + 1} has ${row.length} fields; expected ${names.length}`)
    }
  }

  const columns = names.map((_, index) => inferColumn(rows.map(row => row[index])))
  return rows.map((_, index) => Object.fromEntries(names.map((name, column) => [name, columns[column][index]])))
}
