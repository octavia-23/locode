import type { OptimizationModeId } from '../PerfDashboard'
import type { PatchData } from '../Patch'
import type { ContextInspectorData } from '../ContextInspector'
import type { Step } from '../Workspace'

export type EngineConfig = {
  preferredEngine?: 'auto' | 'llamacpp' | 'strata'
  serverPath?: string
  device?: string
  nGpuLayers?: number
  cpuMoeLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  strictAccuracy?: boolean
  specType?: 'off' | 'ngram-simple' | 'draft-mtp' | 'ngram-mod'
  specDraftMax?: number
  reasoningBudget?: number
  extraArgs?: string
  optimizationMode?: OptimizationModeId
}

export type AgentMode =
  | 'auto'
  | 'ask'
  | 'plan'
  | 'build'
  | 'debug'
  | 'review'
  | 'refactor'
  | 'test'
  | 'research'

export type Provider = { name: string; defaultModel: string; type: string }
export type Config = { provider: string; model: string; endpoint: string; gguf?: string }
export type ChatImage = { url?: string; name?: string }

export type Message = {
  snapshotId?: string
  undone?: boolean
  patch?: PatchData
  status?: string
  changeId?: string
  type: string
  text: string
  images?: ChatImage[]
  name?: string
  before?: string | null
  after?: string | null
  failed?: boolean
  beforeTokens?: number
  afterTokens?: number
  turn?: number
}

export type Chat = {
  id: string
  cwd: string
  title: string
  messages: Message[]
  steps?: Step[]
  pinned?: boolean
  archived?: boolean
  updatedAt?: number
}

export type Demo = { cwd: string; prompt: string; file: string; title: string; summary: string }
export type Metrics = { tokens: number; prefillTps?: number; genTps?: number; liveGenTps?: number }

export type AgentEvent = Message & {
  id?: string
  chatId?: string
  transient?: boolean
  budget?: ContextInspectorData
  beforeTokens?: number
  afterTokens?: number
  turn?: number
  providers: Provider[]
  ticket: string
  reason: string
  cancelled: boolean
  tokens: number
  prefillTps?: number
  genTps?: number
  url?: string
  models: string[]
  endpoint: string
}

export type TriggerState = {
  kind: 'at' | 'slash'
  start: number
  end: number
  query: string
}

export type EditingTarget = {
  chatId: string
  index: number
  originalText: string
}
