import assert from 'node:assert/strict'
import test from 'node:test'
import {
  composeDataContainer,
  createAudioPacket,
  createBinaryPacket,
  createImagePacket,
  createLLMConversationPacket,
  createTextPacket,
  createTimeSeriesPacket,
  dataFrameFromRows,
  deserializeDataContainer,
  previewDataFrame,
  serializeDataContainer,
} from '../dist/index.js'

test('all seven packet collections coexist in one canonical DataContainer', async () => {
  const frame = await dataFrameFromRows([
    { name: 'A', value: 2 },
    { name: 'B', value: 3 },
  ])
  const container = composeDataContainer(
    [
      createTextPacket('one'),
      createTextPacket('two'),
      createBinaryPacket(Uint8Array.of(1, 2)),
      createImagePacket(Uint8ClampedArray.of(1, 2, 3, 255), 1, 1),
      createAudioPacket(Float32Array.of(-0.5, 0.5), 16000),
      createTimeSeriesPacket([
        [1, 2],
        [3, 4],
      ]),
      createLLMConversationPacket('question', 'system'),
      frame,
    ],
    { task: 'compare', threshold: 0.5 },
  )
  const restored = deserializeDataContainer(serializeDataContainer(container)).fields
  assert.equal(restored.texts.length, 2)
  assert.equal(restored.images.length, 1)
  assert.equal(restored.binary_data.length, 1)
  assert.equal(restored.audios[0].fields.sample_rate, 16000)
  assert.equal(restored.audios[0].fields.audio_duration, 2 / 16000)
  assert.deepEqual(restored.time_series[0].fields.content.metadata.shape, [2, 2])
  assert.equal(restored.llm_conversations[0].fields.system_prompt, 'system')
  assert.deepEqual(restored.generic_data, { task: 'compare', threshold: 0.5 })
  const preview = await previewDataFrame(restored.data_frames[0].fields.content.payload.inline.data)
  assert.deepEqual(preview.columns, ['name', 'value'])
  assert.deepEqual(preview.rows, [
    ['A', 2],
    ['B', 3],
  ])
})

test('invalid numeric arrays and heterogeneous dataframe columns are rejected', async () => {
  assert.throws(() => createAudioPacket(Float32Array.of(1), 0), /sample rate/)
  assert.throws(() => createTimeSeriesPacket([[1], [2, 3]]), /equal lengths/)
  assert.throws(() => createTimeSeriesPacket([1, NaN]), /finite/)
  await assert.rejects(dataFrameFromRows([{ a: 1 }, { a: 'two' }]), /scalar type/)
})
