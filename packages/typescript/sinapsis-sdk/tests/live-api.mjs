/** Optional real-runtime smoke test: no mock agents, no fixed model. */
import { readFile } from 'node:fs/promises'
import { SinapsisAPIClient } from '../dist/index.js'
const file = process.env.SINAPSIS_AGENT_YAML
if (!file) throw new Error('Set SINAPSIS_AGENT_YAML to a real finite agent configuration that can run with empty input')
const client = new SinapsisAPIClient({ baseUrl: process.env.SINAPSIS_API_URL || 'http://127.0.0.1:8005/api/' })
console.log('Health:', await client.health())
const definition = await client.agents.validate(await readFile(file, 'utf8'))
if (definition.agent?.attributes) delete definition.agent.attributes.agent_id
const agent = await client.agents.start(definition)
try {
  console.log('Definition:', await client.agents.inspect(agent.agent_id))
  const job = await client.jobs.start({ agent_id: agent.agent_id })
  const final = await client.followJob(agent.agent_id, job.job_id, event =>
    console.log('Event:', event.metadata.cursor, event.envelope.event_type),
  )
  console.log('Final:', final)
  if (final.status !== 'completed') process.exitCode = 1
} finally {
  await client.agents.stop(agent.agent_id)
}
