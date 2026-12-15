/** Mirrors the local API Pydantic models and path constants. Python remains authoritative. */
export type AgentDefinition = Record<string, unknown>
export interface HealthResponse {
  status: string
  stream_id: string
}
export interface AgentResponse {
  agent_id: string
  status: string
  stream_id?: string | null
}
export interface AgentDetailResponse extends AgentResponse {
  definition: AgentDefinition
}
export interface AgentsResponse {
  agents: string[]
  stream_id: string
}
export type InputOverflowPolicy = 'block' | 'drop_oldest'
export interface InputStreamReady {
  type: 'ready'
  job_id: string
  agent_id: string
  max_frame_bytes: number
}
export interface InputAccepted {
  type: 'accepted'
  input_sequence: number
  dropped_sequence: number | null
}
export interface InputEnded {
  type: 'ended'
}
export interface InputStreamError {
  type: 'error'
  code: string
  detail: string
}
export interface StartJobRequest {
  agent_id: string
  job_id?: string
  payload?: string
}
export interface StartJobResponse {
  agent_id: string
  job_id: string
  status: string
}
export interface JobResponse {
  agent_id: string
  job_id: string
  instance_id: string
  status: string
  error?: string | null
}
export interface JobActionResponse {
  job_id: string
  accepted: boolean
}
export interface ApprovalRequest {
  request_id: string
  approved: boolean
}
export interface ApprovalResponse extends JobActionResponse {
  request_id: string
}
export interface LogEntry {
  cursor: number
  timestamp: string
  agent_id: string
  instance_id: string
  job_id: string | null
  level: string
  source: 'loguru' | 'stdout' | 'stderr' | 'runtime'
  message: string
  exception: string | null
  agent_name: string | null
  template_name: string | null
  template_class_name: string | null
  function: string | null
  line: number | null
}
export interface LogsResponse {
  stream_id: string
  entries: LogEntry[]
  oldest_cursor: number
  latest_cursor: number
  next_cursor: number
  truncated: boolean
  reset: boolean
  has_more: boolean
}
export const terminalJob = (status: string): boolean => ['completed', 'failed', 'cancelled'].includes(status)
const part = (id: string): string => encodeURIComponent(id)
export const paths = {
  health: 'v1/health',
  logs: 'v1/logs',
  agents: 'v1/agents',
  validateAgent: 'v1/agents/validate',
  jobs: 'v1/jobs',
  agent: (id: string) => `v1/agents/${part(id)}`,
  agentEvents: (id: string) => `v1/agents/${part(id)}/events`,
  agentSocket: (id: string) => `v1/agents/${part(id)}/events/ws`,
  agentInputSocket: (id: string) => `v1/agents/${part(id)}/input/ws`,
  job: (id: string) => `v1/jobs/${part(id)}`,
  cancel: (id: string) => `v1/jobs/${part(id)}/cancel`,
  feedback: (id: string) => `v1/jobs/${part(id)}/feedback`,
} as const

/** Local API access contract; distinct from the legacy cloud bearer session. */
export const localAccess = {
  tokenHeader: 'X-Sinapsis-Local-Token',
  websocketProtocol: 'sinapsis.local.v1',
  websocketTokenPrefix: 'sinapsis.token.',
} as const
