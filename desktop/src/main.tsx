import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { open } from '@tauri-apps/plugin-dialog'
import Markdown from 'react-markdown'
import {
  Activity,
  ArrowUp,
  Box,
  Brain,
  Bug,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Cpu,
  FileCode2,
  Folder,
  FolderOpen,
  FolderPlus,
  GitBranch,
  ImagePlus,
  Layers,
  ListChecks,
  MessageSquare,
  Minus,
  Monitor,
  Moon,
  PanelLeft,
  Paperclip,
  Plus,
  Search,
  Settings2,
  ShieldCheck,
  Square,
  SquarePen,
  Sun,
  X,
  Zap,
} from 'lucide-react'
import '@fontsource-variable/inter/index.css'
import Landscape from './Landscape'
import {
  CONTEXT_PRESETS,
  Library,
  THINKING_LEVELS,
  type LibraryData,
  type LocalState,
  type ThinkingLevel,
} from './Library'
import { Hardware } from './Hardware'
import mark from '../mark.svg'
import './style.css'

type EngineConfig = {
  serverPath?: string
  device?: string
  nGpuLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  reasoningBudget?: number
  extraArgs?: string
}
type Provider = { name: string; defaultModel: string; type: string }
type Config = { provider: string; model: string; endpoint: string; gguf?: string }
type ChatImage = { url?: string; name?: string }
type Message = {
  type: string
  text: string
  images?: ChatImage[]
  name?: string
  after?: string
  failed?: boolean
}
type Chat = { id: string; cwd: string; title: string; messages: Message[] }
type Metrics = { tokens: number; prefillTps?: number; genTps?: number; liveGenTps?: number }
type AgentEvent = Message & {
  id?: string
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
const emptyMetrics: Metrics = { tokens: 0 }
const MAX_LOCALSTORAGE_IMAGE_LEN = 200_000
function persistChats(chats: Chat[]) {
  return chats.map((c) => ({
    ...c,
    messages: c.messages.map((m) =>
      m.images
        ? {
            ...m,
            images: m.images.map((img) =>
              img.url && img.url.length <= MAX_LOCALSTORAGE_IMAGE_LEN ? img : { name: img.name },
            ),
          }
        : m,
    ),
  }))
}
function savedContext(): number | undefined {
  const value = saved<unknown>('context', undefined)
  return typeof value === 'number' && Number.isInteger(value) && value >= 2048 && value <= 262144
    ? value
    : undefined
}
type ThemePref = 'system' | 'light' | 'dark'
function savedThinking(): ThinkingLevel {
  const value = saved<unknown>('thinking', 'medium')
  return THINKING_LEVELS.some((t) => t.id === value) ? (value as ThinkingLevel) : 'medium'
}
function savedTheme(): ThemePref {
  const value = saved<unknown>('theme', 'system')
  return value === 'light' || value === 'dark' ? value : 'system'
}
function resolvedDark(pref: ThemePref): boolean {
  return pref === 'dark' || (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
}
const formatCtx = (value?: number) => (value ? Math.round(value / 1024) + 'K' : 'Auto')
const defaults: Config = { provider: 'llamacpp', model: 'Choose model', endpoint: '' }
const labels: Record<string, string> = {
  lmstudio: 'LM Studio',
  ollama: 'Ollama',
  llamacpp: 'llama.cpp',
  nim: 'NVIDIA NIM',
  openai: 'OpenAI',
  openrouter: 'OpenRouter',
  vllm: 'vLLM',
}
const label = (name: string) => labels[name] || name[0].toUpperCase() + name.slice(1)
const basename = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() || path
const native = isTauri()
const send = (message: object) => invoke<void>('request', { message })
const suggestions = [
  {
    icon: GitBranch,
    title: 'Explore codebase',
    prompt: 'Walk me through the architecture of this project and its main entry points.',
  },
  { icon: Bug, title: 'Fix a bug', prompt: 'Help me diagnose and fix this bug: ' },
  {
    icon: ListChecks,
    title: 'Write tests',
    prompt: 'Find gaps in test coverage and write tests for ',
  },
]
function saved<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback
  } catch {
    return fallback
  }
}
function windowButton(action: 'close' | 'toggleMaximize' | 'minimize') {
  if (native) void getCurrentWindow()[action]()
}

function App() {
  const [projects, setProjects] = useState(() => saved<string[]>('projects', []))
  const [cwd, setCwd] = useState(projects[0] || '')
  const [chats, setChats] = useState(() => saved<Chat[]>('chats', []))
  const [selected, setSelected] = useState('')
  const [collapsed, collapse] = useState(false)
  const [modal, setModal] = useState('')
  const [query, setQuery] = useState('')
  const [config, setConfig] = useState(() => saved('model', defaults))
  const [engine, setEngine] = useState<EngineConfig>(() => saved<EngineConfig>('engine', {}))
  const [engineDraft, setEngineDraft] = useState<EngineConfig>({})
  const [library, setLibrary] = useState<LibraryData>()
  const [local, setLocal] = useState<LocalState>({})
  const [draft, setDraft] = useState(config)
  const [secret, setSecret] = useState('')
  const [credential, setCredential] = useState('')
  const [providers, setProviders] = useState<Provider[]>([])
  const [discovery, setDiscovery] = useState<AgentEvent>()
  const [prompt, setPrompt] = useState('')
  const [auto, setAuto] = useState(false)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [stream, setStream] = useState('')
  const [notice, setNotice] = useState('')
  const [approval, setApproval] = useState<AgentEvent>()
  const [metrics, setMetrics] = useState<Metrics>(emptyMetrics)
  const [reasoningStream, setReasoningStream] = useState('')
  const [reasoningSec, setReasoningSec] = useState(0)
  const [contextPref, setContextPref] = useState<number | undefined>(() => savedContext())
  const [thinkingPref, setThinkingPref] = useState<ThinkingLevel>(() => savedThinking())
  const [themePref, setThemePref] = useState<ThemePref>(() => savedTheme())
  const [dark, setDark] = useState(() => resolvedDark(savedTheme()))
  const [mmprojMap, setMmprojMap] = useState<Record<string, string | null>>(() =>
    saved<Record<string, string | null>>('mmprojByModel', {}),
  )
  const [pendingImages, setPendingImages] = useState<Array<{ url: string; name: string }>>([])
  const input = useRef<HTMLTextAreaElement>(null)
  const end = useRef<HTMLDivElement>(null)
  const running = useRef({ id: '', chat: '' })
  const contextRef = useRef(contextPref)
  const thinkingRef = useRef(thinkingPref)
  const engineRef = useRef(engine)
  const mmprojRef = useRef(mmprojMap)
  const streamTiming = useRef({ start: 0, chunks: 0 })
  const reasoningTiming = useRef({ start: 0, text: '' })
  const selectedChat = chats.find((c) => c.id === selected)
  const ready = providers.length > 0
  // Adapt available thinking levels strictly to what the active model natively supports.
  const localCaps = config.provider === 'llamacpp' && !local.loading ? local.thinkingCaps : undefined
  const availableThinking = (() => {
    if (localCaps) {
      if (!localCaps.supported) return []
      if (localCaps.efforts.length > 0) {
        return THINKING_LEVELS.filter((l) => l.id === 'off' || localCaps.efforts.includes(l.id))
      }
      return THINKING_LEVELS.filter((l) => l.id === 'off' || l.id === 'on')
    }
    return THINKING_LEVELS.filter((l) =>
      ['off', 'low', 'medium', 'high', 'max'].includes(l.id),
    )
  })()
  const effectiveThinking =
    availableThinking.length === 0
      ? undefined
      : availableThinking.find((t) => t.id === thinkingPref) ||
        availableThinking.find((t) => t.id === 'medium') ||
        availableThinking[availableThinking.length - 1]
  const thinkingSpec = effectiveThinking || THINKING_LEVELS[0]
  const activeContext =
    !local.loading && local.path && local.context
      ? local.context
      : contextPref ?? (config.provider === 'llamacpp' ? library?.hardware.context : undefined)
  contextRef.current = contextPref
  thinkingRef.current = thinkingSpec.id
  engineRef.current = engine
  mmprojRef.current = mmprojMap

  function finish() {
    running.current = { id: '', chat: '' }
    streamTiming.current = { start: 0, chunks: 0 }
    reasoningTiming.current = { start: 0, text: '' }
    setBusy(false)
    setStream('')
    setReasoningStream('')
    setReasoningSec(0)
    setApproval(undefined)
    setStatus('')
  }
  function append(id: string, message: Message) {
    setChats((prev) =>
      prev.map((c) => (c.id === id ? { ...c, messages: [...c.messages, message] } : c)),
    )
  }
  function handle(event: AgentEvent) {
    if (event.type === 'library') {
      setLibrary(event as unknown as LibraryData)
      return
    }
    if (event.type === 'localProgress') {
      setLocal({ ...event, loading: true })
      return
    }
    if (event.type === 'localReady') {
      const loaded = event as LocalState
      const next = { ...defaults, model: loaded.name!, gguf: loaded.path }
      setLocal(loaded)
      setConfig(next)
      setSecret('')
      setCredential('')
      localStorage.setItem('model', JSON.stringify(next))
      return
    }
    if (event.type === 'localError' || event.type === 'unloaded') {
      setLocal({ ...event, loading: false })
      return
    }
    if (event.type === 'models') {
      setDiscovery(event)
      return
    }
    if (event.type === 'imageData' && event.url) {
      setPendingImages((prev) => [...prev, { url: event.url!, name: event.name || 'image' }])
      setNotice('')
      return
    }
    if (event.type === 'imageError') {
      setNotice(event.text)
      return
    }
    if (event.type === 'ready') {
      setProviders(event.providers)
      if (config.provider === 'llamacpp' && config.gguf && !config.endpoint)
        command({
          type: 'load',
          path: config.gguf,
          context: contextRef.current,
          mmproj: mmprojRef.current[config.gguf],
          thinking: thinkingRef.current,
          engine: engineRef.current,
        })
      setNotice('')
      return
    }
    if (event.type === 'exit') {
      setLocal({})
      setNotice('Engine stopped. Restart Locode to reconnect.')
      setProviders([])
      finish()
      return
    }
    const run = running.current
    if (event.id !== run.id || !run.id) return
    switch (event.type) {
      case 'status':
        setStatus(event.text)
        return
      case 'reasoning': {
        const now = performance.now()
        if (!reasoningTiming.current.start) reasoningTiming.current.start = now
        reasoningTiming.current.text += event.text
        setReasoningStream(reasoningTiming.current.text)
        setReasoningSec(Math.max(0.1, (now - reasoningTiming.current.start) / 1000))
        return
      }
      case 'token': {
        const now = performance.now()
        if (!streamTiming.current.start) {
          streamTiming.current = { start: now, chunks: 1 }
        } else {
          streamTiming.current.chunks += 1
          const elapsed = (now - streamTiming.current.start) / 1000
          if (streamTiming.current.chunks >= 3 && elapsed >= 0.2) {
            const liveGenTps = Math.round((streamTiming.current.chunks / elapsed) * 10) / 10
            setMetrics((prev) => ({ ...prev, liveGenTps }))
          }
        }
        setStream((old) => old + event.text)
        return
      }
      case 'approval':
        setApproval(event)
        return
      case 'usage':
        streamTiming.current = { start: 0, chunks: 0 }
        setMetrics({
          tokens: event.tokens,
          prefillTps: event.prefillTps,
          genTps: event.genTps,
        })
        return
      case 'done':
        if (event.cancelled) append(run.chat, { type: 'warning', text: 'Stopped by user.' })
        finish()
        return
    }
    if (reasoningTiming.current.text && (event.type === 'assistant' || event.type === 'tool')) {
      const elapsed = reasoningTiming.current.start
        ? Math.max(0.1, (performance.now() - reasoningTiming.current.start) / 1000)
        : 0
      append(run.chat, {
        type: 'reasoning',
        text: reasoningTiming.current.text,
        name: 'Thought for ' + elapsed.toFixed(1) + 's',
      })
    }
    reasoningTiming.current = { start: 0, text: '' }
    setReasoningStream('')
    setReasoningSec(0)
    streamTiming.current = { start: 0, chunks: 0 }
    setStream('')
    const { type, name, text, after, failed } = event
    append(run.chat, { type, name, text, after, failed })
  }
  useEffect(() => {
    if (!native) {
      setNotice('Open the desktop app to connect to the agent.')
      return
    }
    const subscription = listen<AgentEvent>('agent', (e) => handle(e.payload))
    subscription.then(() => send({ type: 'init' })).catch((e) => setNotice(String(e)))
    return () => {
      void subscription.then((unlisten) => unlisten())
    }
  }, [])
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      const isDark = themePref === 'dark' || (themePref === 'system' && mq.matches)
      setDark(isDark)
      document.documentElement.dataset.theme = isDark ? 'dark' : 'light'
    }
    apply()
    localStorage.setItem('theme', JSON.stringify(themePref))
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [themePref])
  useEffect(() => {
    try {
      localStorage.setItem('chats', JSON.stringify(persistChats(chats)))
      localStorage.setItem('projects', JSON.stringify(projects))
    } catch {
      setNotice(
        'Chat storage is full. This conversation is only available until you close the app.',
      )
    }
  }, [chats, projects])
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [selectedChat, stream, approval])
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (e.key === 'Escape') setModal('')
      if (e.ctrlKey && e.key === 'k') {
        e.preventDefault()
        setQuery('')
        setModal('Search chats')
      }
      if (e.ctrlKey && e.key === 'n' && !busy) {
        e.preventDefault()
        newChat(cwd)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [busy, cwd])

  function newChat(path: string) {
    setCwd(path)
    setSelected('')
    setPrompt('')
    setPendingImages([])
    setModal('')
    setMetrics(emptyMetrics)
    setAuto(false)
    input.current?.focus()
  }
  function visit(chat: Chat) {
    newChat(chat.cwd)
    setSelected(chat.id)
  }
  async function chooseProject() {
    const path = await open({ directory: true, title: 'Open project folder' })
    if (!path) return
    setProjects((prev) => [path, ...prev.filter((p) => p !== path)])
    setCwd(path)
    setSelected('')
    setModal('')
    setAuto(false)
    setMetrics(emptyMetrics)
    return path
  }
  async function attach() {
    const folder = cwd || (await chooseProject())
    if (!folder) return
    const file = await open({ defaultPath: folder, title: 'Attach a project file' })
    if (file) setPrompt((p) => p + '@"' + file + '" ')
    input.current?.focus()
  }
  async function attachImage() {
    const file = await open({
      defaultPath: cwd || undefined,
      title: 'Attach an image',
      filters: [{ name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'webp', 'gif'] }],
    })
    if (file) void send({ type: 'readImage', path: file }).catch((e) => setNotice(String(e)))
    input.current?.focus()
  }
  function addImageFile(file: File) {
    if (!/^image\/(png|jpeg|webp|gif)$/i.test(file.type)) {
      setNotice('Unsupported image format. Choose PNG, JPEG, WebP, or GIF.')
      return
    }
    if (file.size > 8 * 1024 * 1024) {
      setNotice('Image must be under 8 MB.')
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPendingImages((prev) => [...prev, { url: reader.result as string, name: file.name || 'image' }])
        setNotice('')
      }
    }
    reader.readAsDataURL(file)
  }
  function settings() {
    setModal('Models')
  }
  function command(message: {
    type: string
    path?: string
    modelId?: string
    quantId?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
    engine?: EngineConfig
  }) {
    if (message.type === 'load') {
      const mmproj =
        message.mmproj !== undefined
          ? message.mmproj
          : message.path
            ? mmprojRef.current[message.path]
            : undefined
      const thinking = message.thinking ?? thinkingRef.current
      const engineCfg = message.engine ?? engineRef.current
      setLocal({ loading: true, text: 'Preparing model…' })
      void send({
        ...message,
        thinking,
        engine: engineCfg,
        ...(mmproj !== undefined ? { mmproj } : {}),
      }).catch((error) => setLocal({ text: String(error) }))
      return
    }
    void send(message).catch((error) => setLocal({ text: String(error) }))
  }
  function changeThinking(next: ThinkingLevel) {
    // Switched per-request on llama-server, OpenAI-compatible, Anthropic, Gemini, and Ollama — zero reload!
    thinkingRef.current = next
    setThinkingPref(next)
    localStorage.setItem('thinking', JSON.stringify(next))
  }
  function changeMmproj(modelPath: string, mmproj: string | null) {
    const next = { ...mmprojRef.current, [modelPath]: mmproj }
    mmprojRef.current = next
    setMmprojMap(next)
    localStorage.setItem('mmprojByModel', JSON.stringify(next))
    if (!busy && !local.loading && local.path === modelPath) {
      command({ type: 'load', path: modelPath, context: contextRef.current, mmproj })
    }
  }
  function changeContext(next?: number) {
    setContextPref(next)
    contextRef.current = next
    if (next === undefined) localStorage.removeItem('context')
    else localStorage.setItem('context', JSON.stringify(next))
    const target = next ?? library?.hardware.context
    if (
      !busy &&
      !local.loading &&
      local.path &&
      config.provider === 'llamacpp' &&
      target !== undefined &&
      local.context !== target
    ) {
      command({ type: 'load', path: local.path, context: next })
    }
  }
  function providerSettings() {
    setDiscovery(undefined)
    setDraft(config)
    setEngineDraft(engineRef.current)
    setSecret(credential)
    setModal('Model settings')
  }
  async function browseEngine() {
    const path = await open({
      title: 'Choose inference engine binary (e.g. llama-server.exe)',
      filters: [{ name: 'Executable', extensions: ['exe', 'bin'] }],
    })
    if (path) setEngineDraft((prev) => ({ ...prev, serverPath: path }))
  }
  const orderedProviders = [...providers].sort((a, b) => {
    const rank = (p: Provider) => {
      if (p.name === 'llamacpp') return 0
      if (p.name === 'lmstudio') return 1
      if (p.name === 'vllm') return 2
      if (p.name === 'ollama') return 9
      return p.type === 'local' ? 3 : 5
    }
    return rank(a) - rank(b)
  })
  async function submit() {
    const text = prompt.trim()
    if (!text || !ready || running.current.id) return
    if (local.loading || (config.provider === 'llamacpp' && !config.gguf && !config.endpoint))
      return settings()
    if (pendingImages.length > 0 && config.provider === 'llamacpp' && !local.vision) {
      setNotice('Attach a vision projector (mmproj) in Models to send images to this local model.')
      return settings()
    }
    const folder = cwd || (await chooseProject())
    if (!folder) return
    const chat = selectedChat || {
      id: crypto.randomUUID(),
      cwd: folder,
      title: text.slice(0, 64),
      messages: [],
    }
    const imagesToSend = pendingImages.length > 0 ? pendingImages : undefined
    const id = crypto.randomUUID()
    running.current = { id, chat: chat.id }
    setChats((prev) => [chat, ...prev.filter((c) => c.id !== chat.id)])
    append(chat.id, { type: 'user', text, ...(imagesToSend ? { images: imagesToSend } : {}) })
    setSelected(chat.id)
    setBusy(true)
    setPrompt('')
    setPendingImages([])
    setNotice('')
    setMetrics(emptyMetrics)
    streamTiming.current = { start: 0, chunks: 0 }
    setStatus('Starting agent…')
    reasoningTiming.current = { start: 0, text: '' }
    setReasoningStream('')
    setReasoningSec(0)
    try {
      await send({
        type: 'run',
        id,
        chat: chat.id,
        cwd: folder,
        prompt: text,
        ...(imagesToSend ? { images: imagesToSend } : {}),
        ...config,
        context: contextPref,
        thinking: thinkingSpec.id,
        engine,
        ...(config.gguf && mmprojRef.current[config.gguf] !== undefined
          ? { mmproj: mmprojRef.current[config.gguf] }
          : {}),
        key: credential,
        auto,
      })
    } catch (error) {
      append(chat.id, { type: 'error', text: String(error) })
      finish()
    }
  }
  function answer(allow: boolean) {
    void send({ type: 'answer', ticket: approval?.ticket, allow }).catch((e) =>
      setNotice(String(e)),
    )
    setApproval(undefined)
  }
  function listChat(chat: Chat) {
    return (
      <button
        disabled={busy}
        title={chat.title}
        key={chat.id}
        className={selected === chat.id ? 'active' : ''}
        onClick={() => visit(chat)}
      >
        <MessageSquare />
        <span>{chat.title}</span>
      </button>
    )
  }

  return (
    <main className={collapsed ? 'collapsed' : ''}>
      {!collapsed && (
        <aside>
          <div className="brand" data-tauri-drag-region>
            <img src={mark} />
            Locode
            <button title="Collapse sidebar" onClick={() => collapse(true)}>
              <PanelLeft />
            </button>
          </div>
          <button disabled={busy} className="new" onClick={() => newChat(cwd)}>
            <SquarePen />
            New chat<kbd>Ctrl N</kbd>
          </button>
          <button
            onClick={() => {
              setQuery('')
              setModal('Search chats')
            }}
          >
            <Search />
            Search<kbd>Ctrl K</kbd>
          </button>
          <section className="scroll">
            <h3>
              Projects
              <button disabled={busy} title="Open project" onClick={chooseProject}>
                <Plus />
              </button>
            </h3>
            {projects.map((p) => (
              <button
                key={p}
                disabled={busy}
                title={p}
                className={p === cwd ? 'active' : ''}
                onClick={() => newChat(p)}
              >
                <Folder />
                <span>{basename(p)}</span>
              </button>
            ))}
            {!projects.length && (
              <button onClick={chooseProject}>
                <FolderPlus />
                Open project
              </button>
            )}
            <h3>Recent</h3>
            {chats.map(listChat)}
            {!chats.length && <p className="empty">No chats yet</p>}
          </section>
          <button disabled={busy} onClick={settings}>
            <Box />
            Models
          </button>
          <button onClick={() => setModal('Hardware')}>
            <Activity />
            Hardware
          </button>
          <button onClick={() => setModal('Settings')}>
            <Settings2 />
            Settings
          </button>
          <button className="engine" disabled={busy} onClick={providerSettings} title="Inference engine settings">
            <Cpu />
            <span>
              {!ready
                ? 'Connecting…'
                : local.loading
                  ? 'Preparing model…'
                  : config.provider === 'llamacpp' && config.endpoint
                    ? 'External engine'
                    : label(config.provider)}
            </span>
            <ChevronRight />
          </button>
        </aside>
      )}
      <article>
        <header data-tauri-drag-region>
          {collapsed && (
            <button title="Show sidebar" onClick={() => collapse(false)}>
              <PanelLeft />
            </button>
          )}
          <button
            className="project"
            disabled={busy}
            onClick={() => (projects.length ? setModal('Switch project') : chooseProject())}
            title={cwd || 'Select project'}
          >
            <FolderOpen />
            {cwd ? basename(cwd) : 'Select project'}
            <ChevronDown size={13} />
          </button>
          <div className="window">
            <button aria-label="Minimize" onClick={() => windowButton('minimize')}>
              <Minus />
            </button>
            <button aria-label="Maximize" onClick={() => windowButton('toggleMaximize')}>
              <Square />
            </button>
            <button aria-label="Close" onClick={() => windowButton('close')}>
              <X />
            </button>
          </div>
        </header>
        {notice && (
          <div className="notice">
            <CircleAlert />
            {notice}
          </div>
        )}
        <div className={'workspace ' + (selectedChat ? 'conversation' : 'welcome')}>
          {!selectedChat && (
            <>
              <Landscape dark={dark} />
              <h1>What should we build?</h1>
            </>
          )}
          {selectedChat && (
            <div className="feed">
              <div className="column">
                {selectedChat.messages.map((m, i) => (
                  <MessageRow message={m} key={i} />
                ))}
                {reasoningStream && (
                  <details className="thinking">
                    <summary>
                      <Brain />
                      {stream
                        ? 'Thought for ' + reasoningSec.toFixed(1) + 's'
                        : 'Thinking… ' + reasoningSec.toFixed(1) + 's'}
                    </summary>
                    <pre>{reasoningStream}</pre>
                  </details>
                )}
                {stream && <div className="response">{stream}</div>}
                {approval && (
                  <div className="approval">
                    <strong>Allow {approval.name}?</strong>
                    <p>{approval.reason}</p>
                    <pre>{approval.text}</pre>
                    <div className="actions">
                      <button onClick={() => answer(false)}>Deny</button>
                      <button className="primary" onClick={() => answer(true)}>
                        Allow once
                      </button>
                    </div>
                  </div>
                )}
                {busy && !approval && (
                  <p className="progress">
                    <i />
                    {status}
                  </p>
                )}
                {(() => {
                  const parts: string[] = []
                  if (metrics.tokens > 0 && !busy)
                    parts.push(metrics.tokens.toLocaleString() + ' tokens')
                  if (metrics.prefillTps && metrics.prefillTps > 0)
                    parts.push(metrics.prefillTps.toFixed(1) + ' tok/s prefill')
                  const genSpeed =
                    busy && stream && metrics.liveGenTps
                      ? metrics.liveGenTps
                      : metrics.genTps || (busy ? metrics.liveGenTps : undefined)
                  if (genSpeed && genSpeed > 0) parts.push(genSpeed.toFixed(1) + ' tok/s gen')
                  return parts.length > 0 ? <small className="metrics">{parts.join(' · ')}</small> : null
                })()}
                <div ref={end} />
              </div>
            </div>
          )}
          <div className="column">
            <div
              className="composer"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                const files = Array.from(e.dataTransfer.files).filter((f) =>
                  f.type.startsWith('image/'),
                )
                if (files.length > 0) {
                  e.preventDefault()
                  files.forEach(addImageFile)
                }
              }}
            >
              {pendingImages.length > 0 && (
                <div className="attachments">
                  {pendingImages.map((img, i) => (
                    <div className="thumb" key={i} title={img.name}>
                      <img src={img.url} alt={img.name} />
                      <button
                        type="button"
                        aria-label="Remove image"
                        onClick={() =>
                          setPendingImages((prev) => prev.filter((_, idx) => idx !== i))
                        }
                      >
                        <X />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <textarea
                ref={input}
                autoFocus
                aria-label="Message Locode"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onPaste={(e) => {
                  const files = Array.from(e.clipboardData.items)
                    .filter((item) => item.kind === 'file' && item.type.startsWith('image/'))
                    .map((item) => item.getAsFile())
                    .filter((f): f is File => Boolean(f))
                  if (files.length > 0) {
                    e.preventDefault()
                    files.forEach(addImageFile)
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault()
                    void submit()
                  }
                }}
                placeholder="Ask Locode to build, fix, or explain anything…"
              />
              <div className="controls">
                <button title="Attach file" disabled={busy} onClick={attach}>
                  <Paperclip />
                </button>
                <button title="Attach image" disabled={busy} onClick={attachImage}>
                  <ImagePlus />
                </button>
                <button disabled={busy} className="model" onClick={settings} title={config.model}>
                  {local.path ? <i className="live" /> : <Box />}
                  <span>
                    {local.loading
                      ? local.total
                        ? 'Downloading ' +
                          Math.floor((100 * (local.bytes || 0)) / local.total) +
                          '%'
                        : 'Preparing model…'
                      : config.model}
                  </span>
                  <ChevronDown />
                </button>
                <button
                  disabled={busy || Boolean(local.loading)}
                  className="ctx"
                  title="Context window"
                  onClick={() => setModal('Context window')}
                >
                  <Layers />
                  <span>{formatCtx(activeContext)}</span>
                  <ChevronDown />
                </button>
                {availableThinking.length > 0 && (
                  <button
                    disabled={busy}
                    className="ctx"
                    title={'Thinking: ' + thinkingSpec.label + ' (' + thinkingSpec.detail + ')'}
                    onClick={() => setModal('Thinking level')}
                  >
                    <Brain />
                    <span>{thinkingSpec.short}</span>
                    <ChevronDown />
                  </button>
                )}
                <button
                  disabled={busy}
                  className="mode"
                  title="Tool approval settings"
                  onClick={() => setModal('Settings')}
                >
                  {auto ? <Zap /> : <ShieldCheck />}
                  {auto ? 'Auto approve' : 'Ask first'}
                  <ChevronDown />
                </button>
                {busy ? (
                  <button
                    className="submit"
                    title="Stop"
                    onClick={() => {
                      setStatus('Stopping…')
                      void send({ type: 'cancel' })
                    }}
                  >
                    <Square fill="currentColor" />
                  </button>
                ) : (
                  <button
                    className="submit"
                    disabled={!ready || !prompt.trim()}
                    title="Send message"
                    onClick={submit}
                  >
                    <ArrowUp />
                  </button>
                )}
              </div>
            </div>
            {!selectedChat && (
              <div className="suggestions">
                {suggestions.map(({ icon: Icon, title, prompt }) => (
                  <button
                    key={title}
                    onClick={() => {
                      setPrompt(prompt)
                      input.current?.focus()
                    }}
                  >
                    <Icon />
                    {title}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </article>
      {modal && (
        <div
          className="overlay"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setModal('')
          }}
        >
          <div
            role="dialog"
            aria-label={modal}
            className={
              modal === 'Models'
                ? 'dialog library'
                : modal === 'Hardware'
                  ? 'dialog hardware'
                  : 'dialog'
            }
          >
            <h2>
              {modal}
              <button aria-label="Close dialog" onClick={() => setModal('')}>
                <X />
              </button>
            </h2>
            {modal === 'Hardware' && <Hardware />}
            {modal === 'Models' && (
              <Library
                library={library}
                state={local}
                selected={config.gguf}
                contextPref={contextPref}
                onContextChange={changeContext}
                onMmprojChange={changeMmproj}
                command={command}
                providers={providerSettings}
              />
            )}
            {modal === 'Context window' && (
              <>
                <button
                  disabled={busy || Boolean(local.loading)}
                  onClick={() => {
                    changeContext(undefined)
                    setModal('')
                  }}
                >
                  <Layers />
                  Auto
                  {library?.hardware.context
                    ? ' (' + formatCtx(library.hardware.context) + ' recommended)'
                    : ''}
                  {contextPref === undefined && <Check />}
                </button>
                {CONTEXT_PRESETS.map((size) => (
                  <button
                    key={size}
                    disabled={busy || Boolean(local.loading)}
                    onClick={() => {
                      changeContext(size)
                      setModal('')
                    }}
                  >
                    <Layers />
                    {formatCtx(size)} ({size.toLocaleString()} tokens)
                    {contextPref === size && <Check />}
                  </button>
                ))}
                <p>
                  Larger context holds more code and history, and uses more memory on local models.
                  Changing this reloads the active local model.
                </p>
              </>
            )}
            {modal === 'Model settings' && (
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  const trimmedEndpoint = draft.endpoint.trim()
                  const isManagedLlama = draft.provider === 'llamacpp' && !trimmedEndpoint
                  const modelName = isManagedLlama
                    ? draft.model || config.model || 'Choose model'
                    : draft.model.trim()
                  if (!modelName) return
                  const next = {
                    ...draft,
                    model: modelName,
                    endpoint: trimmedEndpoint,
                  }
                  const nextEngine: EngineConfig = {
                    ...engineDraft,
                    serverPath: engineDraft.serverPath?.trim() || undefined,
                    device: engineDraft.device || undefined,
                    extraArgs: engineDraft.extraArgs?.trim() || undefined,
                  }
                  const engineChanged = JSON.stringify(nextEngine) !== JSON.stringify(engine)
                  setConfig(next)
                  setEngine(nextEngine)
                  engineRef.current = nextEngine
                  localStorage.setItem('model', JSON.stringify(next))
                  localStorage.setItem('engine', JSON.stringify(nextEngine))
                  setCredential(secret)
                  if (!isManagedLlama) {
                    if (local.path) command({ type: 'unload' })
                  } else if (engineChanged && (local.path || config.gguf)) {
                    command({
                      type: 'load',
                      path: local.path || config.gguf,
                      context: contextRef.current,
                      thinking: thinkingRef.current,
                      engine: nextEngine,
                    })
                  }
                  setModal('')
                }}
              >
                <label>
                  Provider
                  <select
                    value={draft.provider}
                    onChange={(e) => {
                      const provider = e.target.value
                      setDraft({
                        provider,
                        model:
                          provider === 'llamacpp'
                            ? config.provider === 'llamacpp'
                              ? config.model
                              : 'Choose model'
                            : providers.find((p) => p.name === provider)?.defaultModel || '',
                        endpoint: '',
                        ...(provider === 'llamacpp' && config.gguf ? { gguf: config.gguf } : {}),
                      })
                      setSecret('')
                    }}
                  >
                    {orderedProviders.map((p) => (
                      <option key={p.name} value={p.name}>
                        {label(p.name)} · {p.type}
                      </option>
                    ))}
                  </select>
                </label>
                {(draft.provider !== 'llamacpp' || draft.endpoint.trim()) && (
                  <label>
                    Model ID
                    <input
                      required
                      value={draft.model}
                      onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                    />
                  </label>
                )}
                {draft.provider === 'ollama' && (
                  <>
                    <button
                      type="button"
                      className="discover"
                      onClick={() => {
                        setDiscovery(undefined)
                        void send({ type: 'models', endpoint: draft.endpoint })
                      }}
                    >
                      <Search />
                      Find installed models
                    </button>
                    {discovery?.endpoint === draft.endpoint &&
                      (discovery.models.length ? (
                        <select
                          aria-label="Installed Ollama models"
                          value={draft.model}
                          onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                        >
                          <option value="" disabled>
                            Select an installed model
                          </option>
                          {discovery.models.map((model) => (
                            <option key={model}>{model}</option>
                          ))}
                        </select>
                      ) : (
                        <p role="status">
                          {discovery.text || 'No models installed on this server.'}
                        </p>
                      ))}
                  </>
                )}
                <label>
                  Server URL{draft.provider === 'llamacpp' ? ' · optional external engine' : ''}
                  <input
                    type="url"
                    placeholder={
                      draft.provider === 'ollama'
                        ? 'http://127.0.0.1:11434'
                        : draft.provider === 'llamacpp'
                          ? 'Leave blank to use managed binary'
                          : 'Provider default'
                    }
                    value={draft.endpoint}
                    onChange={(e) => {
                      setDraft({ ...draft, endpoint: e.target.value })
                      setSecret('')
                    }}
                  />
                </label>
                {draft.provider === 'llamacpp' && !draft.endpoint.trim() && (
                  <div className="engineBox">
                    <div className="engineBinary">
                      <span title={engineDraft.serverPath || 'Bundled llama.cpp (b13598)'}>
                        Engine: {engineDraft.serverPath ? basename(engineDraft.serverPath) : 'Bundled llama.cpp (b13598)'}
                      </span>
                      <button type="button" onClick={browseEngine}>
                        Browse…
                      </button>
                      {engineDraft.serverPath && (
                        <button
                          type="button"
                          onClick={() => setEngineDraft((prev) => ({ ...prev, serverPath: undefined }))}
                        >
                          Reset
                        </button>
                      )}
                    </div>
                    <div className="engineGrid">
                      <label>
                        Device
                        <select
                          value={engineDraft.device || 'auto'}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              device: e.target.value === 'auto' ? undefined : e.target.value,
                            }))
                          }
                        >
                          <option value="auto">Auto (Vulkan)</option>
                          {library?.hardware.devices?.map((d) => (
                            <option key={d.id} value={d.id}>
                              {d.id} · {d.name}
                            </option>
                          ))}
                          <option value="cpu">CPU only</option>
                        </select>
                      </label>
                      <label>
                        GPU layers (-ngl)
                        <input
                          type="number"
                          min={0}
                          placeholder="999"
                          value={engineDraft.nGpuLayers ?? ''}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              nGpuLayers: e.target.value === '' ? undefined : Number(e.target.value),
                            }))
                          }
                        />
                      </label>
                      <label>
                        KV cache
                        <select
                          value={engineDraft.cacheTypeK || 'auto'}
                          onChange={(e) => {
                            const val = e.target.value === 'auto' ? undefined : e.target.value
                            setEngineDraft((prev) => ({ ...prev, cacheTypeK: val, cacheTypeV: val }))
                          }}
                        >
                          <option value="auto">Auto (q8 → q4 → f16)</option>
                          <option value="f16">f16 (force default)</option>
                          <option value="q8_0">q8_0 (less VRAM)</option>
                          <option value="q4_0">q4_0 (smallest)</option>
                          <option value="bf16">bf16</option>
                        </select>
                      </label>
                      <label>
                        Threads (-t)
                        <input
                          type="number"
                          min={1}
                          placeholder="Auto"
                          value={engineDraft.threads ?? ''}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              threads: e.target.value === '' ? undefined : Number(e.target.value),
                            }))
                          }
                        />
                      </label>
                    </div>
                    <label>
                      Reasoning ceiling (tokens, -1 = unlimited)
                      <input
                        type="number"
                        min={-1}
                        placeholder="4096"
                        value={engineDraft.reasoningBudget ?? ''}
                        onChange={(e) =>
                          setEngineDraft((prev) => ({
                            ...prev,
                            reasoningBudget: e.target.value === '' ? undefined : Number(e.target.value),
                          }))
                        }
                      />
                    </label>
                    <label>
                      Extra server flags
                      <input
                        placeholder="--flash-attn on --mlock"
                        value={engineDraft.extraArgs ?? ''}
                        onChange={(e) =>
                          setEngineDraft((prev) => ({ ...prev, extraArgs: e.target.value }))
                        }
                      />
                    </label>
                  </div>
                )}
                {providers.find((p) => p.name === draft.provider)?.type === 'cloud' && (
                  <label>
                    API key · this session only
                    <input
                      type="password"
                      autoComplete="off"
                      value={secret}
                      placeholder="Use environment variable"
                      onChange={(e) => setSecret(e.target.value)}
                    />
                  </label>
                )}
                <p>
                  {draft.provider === 'llamacpp'
                    ? draft.endpoint.trim()
                      ? 'Connects directly to an external llama-server, Strata, or OpenAI-compatible endpoint.'
                      : 'Swap the engine binary (e.g. a CUDA llama.cpp build) or tune flags. For Strata, use Server URL above. Saving restarts the active model.'
                    : 'Use the model ID from your provider or local server.'}
                </p>
                <div className="actions">
                  <button type="button" onClick={() => setModal('')}>
                    Cancel
                  </button>
                  <button className="primary">
                    {draft.provider === 'llamacpp' && !draft.endpoint.trim() && local.path
                      ? 'Save & restart'
                      : 'Save model'}
                  </button>
                </div>
              </form>
            )}
            {modal === 'Thinking level' && (
              <>
                {availableThinking.map((level) => (
                  <button
                    key={level.id}
                    disabled={busy}
                    onClick={() => {
                      changeThinking(level.id)
                      setModal('')
                    }}
                  >
                    <Brain />
                    {level.label}
                    <span className="choiceHint">{level.detail}</span>
                    {thinkingSpec.id === level.id && <Check />}
                  </button>
                ))}
                <p>
                  {localCaps
                    ? localCaps.efforts.length > 0
                      ? 'Showing the native reasoning effort levels reported by this model. Switches apply per message with no reload.'
                      : 'This model supports toggling thinking on or off per message with no reload.'
                    : 'Switches thinking level per message for supported models.'}
                </p>
              </>
            )}
            {modal === 'Settings' && (
              <>
                <button disabled={busy} onClick={settings}>
                  <Box />
                  Models
                </button>
                <button disabled={busy} onClick={providerSettings}>
                  <Cpu />
                  Inference engine
                </button>
                <h3>Appearance</h3>
                {(
                  [
                    ['system', 'System', Monitor],
                    ['light', 'Light', Sun],
                    ['dark', 'Dark', Moon],
                  ] as const
                ).map(([value, name, Icon]) => (
                  <button key={value} onClick={() => setThemePref(value)}>
                    <Icon />
                    {name}
                    {themePref === value && <Check />}
                  </button>
                ))}
                <h3>Tool approvals</h3>
                {[false, true].map((value) => (
                  <button key={String(value)} disabled={busy} onClick={() => setAuto(value)}>
                    {value ? <Zap /> : <ShieldCheck />}
                    {value ? 'Auto approve' : 'Ask first'}
                    {auto === value && <Check />}
                  </button>
                ))}
                <p>
                  Ask first prompts for tools that require approval. Auto approve allows those tools
                  to proceed for this chat. Open only trusted projects. Automatic verification can
                  run project scripts.
                </p>
              </>
            )}
            {modal === 'Search chats' && (
              <>
                <input
                  autoFocus
                  placeholder="Search conversations…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                {chats
                  .filter((c) =>
                    c.messages.some((m) => m.text.toLowerCase().includes(query.toLowerCase())),
                  )
                  .map(listChat)}
                {!chats.some((c) =>
                  c.messages.some((m) => m.text.toLowerCase().includes(query.toLowerCase())),
                ) && <p>No matching chats</p>}
              </>
            )}
            {modal === 'Switch project' && (
              <>
                {projects.map((path) => (
                  <button key={path} onClick={() => newChat(path)}>
                    <Folder />
                    <span>{path}</span>
                  </button>
                ))}
                <button onClick={chooseProject}>
                  <FolderPlus />
                  Open another project
                </button>
              </>
            )}
          </div>
        </div>
      )}
    </main>
  )
}

function MessageRow({ message: m }: { message: Message }) {
  if (m.type === 'user')
    return (
      <div className="user">
        {m.images && m.images.length > 0 && (
          <div className="userImages">
            {m.images.map((img, i) =>
              img.url ? (
                <img key={i} src={img.url} alt={img.name || 'Attached image'} />
              ) : (
                <span className="imgTag" key={i}>
                  {img.name || 'image'}
                </span>
              ),
            )}
          </div>
        )}
        {m.text}
      </div>
    )
  if (m.type === 'assistant')
    return (
      <div className="assistant">
        <img src={mark} />
        <div>
          <Markdown components={{ img: () => null, a: ({ children }) => <span>{children}</span> }}>
            {m.text}
          </Markdown>
        </div>
      </div>
    )
  if (m.type === 'reasoning')
    return (
      <details className="thinking">
        <summary>
          <Brain />
          {m.name || 'Thought'}
        </summary>
        <pre>{m.text}</pre>
      </details>
    )
  if (m.type === 'tool' || m.type === 'diff')
    return (
      <details className={m.failed ? 'error' : ''}>
        <summary>
          <FileCode2 />
          {m.name}
        </summary>
        {m.type === 'diff' && <strong>Before</strong>}
        <pre>{m.text}</pre>
        {m.after !== undefined && (
          <>
            <strong>After</strong>
            <pre>{m.after}</pre>
          </>
        )}
      </details>
    )
  return <p className={m.type}>{m.text}</p>
}
createRoot(document.getElementById('root')!).render(<App />)
