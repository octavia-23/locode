import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { ChatMessage } from '../types.js';

export const PROJECT_INSTRUCTION_FILES = ['LOCODE.md', 'AGENTS.md', 'CLAUDE.md', '.locoderules'] as const;
export const EDITABLE_INSTRUCTION_FILES = ['LOCODE.md', 'AGENTS.md'] as const;
export type EditableInstructionFile = (typeof EDITABLE_INSTRUCTION_FILES)[number];

export interface InstructionFileInfo {
  filename: string;
  path: string;
  source: string;
  scope: 'global' | 'project';
  content: string;
  truncated: boolean;
}

export type ProjectMemoryKind = 'command' | 'convention' | 'note' | 'fact';
export type ProjectCommandCategory = 'build' | 'test' | 'lint' | 'typecheck' | 'dev';

export interface ProjectMemoryEntry {
  id: string;
  kind: ProjectMemoryKind;
  key: string;
  value: string;
  source: 'user' | 'learned' | 'auto';
  createdAt: string;
  updatedAt: string;
}

export interface ProjectMemoryStore {
  version: number;
  projectId: string;
  cwd: string;
  updatedAt: string;
  commands: Partial<Record<ProjectCommandCategory, string[]>>;
  conventions: string[];
  entries: ProjectMemoryEntry[];
}

function canonicalProjectPath(cwd: string): string {
  const resolved = path.resolve(cwd);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

export function computeProjectId(cwd: string): string {
  return crypto.createHash('sha256').update(canonicalProjectPath(cwd)).digest('hex').slice(0, 16);
}

function sanitizeSessionId(sessionId: string): string {
  const cleaned = sessionId.trim().replace(/[^a-zA-Z0-9._-]/g, '_');
  if (!cleaned || cleaned === '.' || cleaned === '..') {
    throw new Error(`Invalid session id: ${sessionId}`);
  }
  return cleaned;
}

function assertContainedInDir(baseDir: string, targetPath: string): string {
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(targetPath);
  const rel = path.relative(resolvedBase, resolvedTarget);
  if (rel.startsWith('..') || path.isAbsolute(rel)) {
    throw new Error(`Path escapes allowed directory: ${targetPath}`);
  }
  return resolvedTarget;
}

/**
 * Loads project and global instruction files (LOCODE.md, AGENTS.md, CLAUDE.md, .locoderules).
 * Walks upward from `cwd`, preserves both LOCODE.md and AGENTS.md when present at the same
 * directory level (unless `firstMatchOnly: true`), deduplicates identical files, and enforces
 * character budgets so huge rule files never crowd out small-model context.
 */
export async function loadInstructionFiles(
  cwd: string,
  options?: {
    includeGlobal?: boolean;
    globalDirs?: string[];
    firstMatchOnly?: boolean;
    maxDepth?: number;
    maxCharsPerFile?: number;
    maxTotalChars?: number;
  }
): Promise<InstructionFileInfo[]> {
  const includeGlobal = options?.includeGlobal ?? true;
  const firstMatchOnly = options?.firstMatchOnly ?? false;
  const maxDepth = options?.maxDepth ?? 16;
  const maxCharsPerFile = options?.maxCharsPerFile ?? 8000;
  const maxTotalChars = options?.maxTotalChars ?? 16000;

  const loaded: InstructionFileInfo[] = [];
  const seenFiles = new Set<string>();
  let usedChars = 0;

  const tryLoad = async (fullPath: string, filename: string, source: string, scope: 'global' | 'project'): Promise<boolean> => {
    if (usedChars >= maxTotalChars) return false;
    try {
      const real = await fs.realpath(fullPath);
      const dedupeKey = process.platform === 'win32' ? real.toLowerCase() : real;
      if (seenFiles.has(dedupeKey)) return false;

      const raw = await fs.readFile(fullPath, 'utf8');
      const trimmed = raw.trim();
      if (!trimmed) return false;

      seenFiles.add(dedupeKey);
      const remaining = Math.max(0, maxTotalChars - usedChars);
      const limit = Math.min(maxCharsPerFile, remaining);
      let content = trimmed;
      let truncated = false;
      if (content.length > limit) {
        if (limit < 64) return false;
        content = content.slice(0, limit - 48).trimEnd() + '\n... [instruction file truncated for budget]';
        truncated = true;
      }

      loaded.push({ filename, path: fullPath, source, scope, content, truncated });
      usedChars += content.length;
      return true;
    } catch {
      return false;
    }
  };

  if (includeGlobal) {
    const globalDirs = options?.globalDirs ?? [
      path.join(os.homedir(), '.locode'),
      path.join(os.homedir(), '.config', 'opencode')
    ];
    for (const gDir of globalDirs) {
      for (const filename of PROJECT_INSTRUCTION_FILES) {
        const fullPath = path.join(gDir, filename);
        const found = await tryLoad(fullPath, filename, `Global (${fullPath})`, 'global');
        if (found && firstMatchOnly) break;
      }
    }
  }

  const visitedDirs = new Set<string>();
  let currentDir = path.resolve(cwd);
  let depth = 0;

  while (currentDir && depth <= maxDepth) {
    const normDir = process.platform === 'win32' ? currentDir.toLowerCase() : currentDir;
    if (visitedDirs.has(normDir)) break;
    visitedDirs.add(normDir);

    for (const filename of PROJECT_INSTRUCTION_FILES) {
      const fullPath = path.join(currentDir, filename);
      const rel = path.relative(cwd, fullPath) || filename;
      const found = await tryLoad(fullPath, filename, rel, 'project');
      if (found && firstMatchOnly) break;
    }

    const parentDir = path.dirname(currentDir);
    if (parentDir === currentDir) break;
    currentDir = parentDir;
    depth++;
  }

  return loaded;
}

/**
 * Safely writes a user-editable project instruction file (LOCODE.md or AGENTS.md) inside `cwd`.
 */
export async function saveInstructionFile(
  cwd: string,
  filename: EditableInstructionFile,
  content: string
): Promise<string> {
  if (!(EDITABLE_INSTRUCTION_FILES as readonly string[]).includes(filename)) {
    throw new Error(`Unsupported instruction file: ${filename}`);
  }
  const target = assertContainedInDir(cwd, path.join(cwd, filename));
  await fs.mkdir(path.dirname(target), { recursive: true });
  await fs.writeFile(target, content, 'utf8');
  return target;
}

/**
 * Safely deletes a user-editable project instruction file (LOCODE.md or AGENTS.md) inside `cwd`.
 */
export async function deleteInstructionFile(
  cwd: string,
  filename: EditableInstructionFile
): Promise<boolean> {
  if (!(EDITABLE_INSTRUCTION_FILES as readonly string[]).includes(filename)) {
    throw new Error(`Unsupported instruction file: ${filename}`);
  }
  const target = assertContainedInDir(cwd, path.join(cwd, filename));
  try {
    await fs.unlink(target);
    return true;
  } catch (err: any) {
    if (err?.code === 'ENOENT') return false;
    throw err;
  }
}

/**
 * Project-isolated persistent memory for learned build/test commands, conventions, and user notes.
 * Guarantees strict project isolation via canonical cwd + SHA-256 projectId validation.
 */
export class ProjectMemory {
  private readonly cwd: string;
  private readonly projectId: string;
  private readonly memoryFile: string;

  constructor(cwd: string, options?: { storageDir?: string }) {
    this.cwd = path.resolve(cwd);
    this.projectId = computeProjectId(this.cwd);
    if (options?.storageDir) {
      const projectsDir = path.join(path.resolve(options.storageDir), 'projects');
      this.memoryFile = assertContainedInDir(projectsDir, path.join(projectsDir, `${this.projectId}.json`));
    } else {
      const locodeDir = path.join(this.cwd, '.locode');
      this.memoryFile = assertContainedInDir(locodeDir, path.join(locodeDir, 'project-memory.json'));
    }
  }

  getProjectId(): string {
    return this.projectId;
  }

  getMemoryFilePath(): string {
    return this.memoryFile;
  }

  private emptyStore(): ProjectMemoryStore {
    return {
      version: 1,
      projectId: this.projectId,
      cwd: this.cwd,
      updatedAt: new Date().toISOString(),
      commands: {},
      conventions: [],
      entries: []
    };
  }

  async load(): Promise<ProjectMemoryStore> {
    try {
      const raw = await fs.readFile(this.memoryFile, 'utf8');
      const parsed = JSON.parse(raw) as ProjectMemoryStore;
      if (!parsed || typeof parsed !== 'object') return this.emptyStore();

      // Strict project-isolation guard: refuse to load memory belonging to a different project
      if (parsed.projectId && parsed.projectId !== this.projectId) {
        return this.emptyStore();
      }
      if (parsed.cwd && canonicalProjectPath(parsed.cwd) !== canonicalProjectPath(this.cwd)) {
        return this.emptyStore();
      }

      return {
        version: 1,
        projectId: this.projectId,
        cwd: this.cwd,
        updatedAt: parsed.updatedAt || new Date().toISOString(),
        commands: parsed.commands && typeof parsed.commands === 'object' ? parsed.commands : {},
        conventions: Array.isArray(parsed.conventions) ? parsed.conventions.filter(c => typeof c === 'string') : [],
        entries: Array.isArray(parsed.entries) ? parsed.entries : []
      };
    } catch {
      return this.emptyStore();
    }
  }

  private async write(store: ProjectMemoryStore): Promise<void> {
    store.projectId = this.projectId;
    store.cwd = this.cwd;
    store.updatedAt = new Date().toISOString();
    // Re-derive commands & conventions from entries so CRUD stays consistent
    const commands: Partial<Record<ProjectCommandCategory, string[]>> = {};
    const conventions: string[] = [];
    for (const entry of store.entries) {
      if (entry.kind === 'command') {
        const cat = entry.key as ProjectCommandCategory;
        const list = commands[cat] || (commands[cat] = []);
        if (!list.includes(entry.value)) list.push(entry.value);
      } else if (entry.kind === 'convention') {
        if (!conventions.includes(entry.value)) conventions.push(entry.value);
      }
    }
    store.commands = commands;
    store.conventions = conventions;

    await fs.mkdir(path.dirname(this.memoryFile), { recursive: true });
    await fs.writeFile(this.memoryFile, JSON.stringify(store, null, 2), 'utf8');
  }

  async saveEntry(input: {
    id?: string;
    kind: ProjectMemoryKind;
    key: string;
    value: string;
    source?: 'user' | 'learned' | 'auto';
  }): Promise<ProjectMemoryEntry> {
    const key = input.key.trim();
    const value = input.value.trim();
    if (!key || !value) {
      throw new Error('Project memory entry requires non-empty key and value.');
    }
    const store = await this.load();
    const now = new Date().toISOString();

    const existing = store.entries.find(e =>
      (input.id && e.id === input.id) ||
      (e.kind === input.kind && e.key === key && (input.kind !== 'convention' && input.kind !== 'command' || e.value === value))
    );

    if (existing) {
      existing.value = value;
      existing.source = input.source ?? existing.source;
      existing.updatedAt = now;
      await this.write(store);
      return existing;
    }

    const entry: ProjectMemoryEntry = {
      id: input.id || `mem_${crypto.randomBytes(6).toString('hex')}`,
      kind: input.kind,
      key,
      value,
      source: input.source ?? 'user',
      createdAt: now,
      updatedAt: now
    };
    store.entries.push(entry);
    await this.write(store);
    return entry;
  }

  async deleteEntry(idOrKey: string): Promise<boolean> {
    const store = await this.load();
    const query = idOrKey.trim();
    const before = store.entries.length;
    store.entries = store.entries.filter(e => e.id !== query && e.key !== query);
    if (store.entries.length === before) return false;
    await this.write(store);
    return true;
  }

  async recordCommand(
    category: ProjectCommandCategory,
    command: string,
    source: 'user' | 'learned' | 'auto' = 'learned'
  ): Promise<ProjectMemoryEntry> {
    return this.saveEntry({ kind: 'command', key: category, value: command, source });
  }

  async addConvention(
    convention: string,
    source: 'user' | 'learned' | 'auto' = 'user'
  ): Promise<ProjectMemoryEntry> {
    const key = crypto.createHash('sha1').update(convention.trim().toLowerCase()).digest('hex').slice(0, 10);
    return this.saveEntry({ kind: 'convention', key: `conv_${key}`, value: convention, source });
  }

  async clear(options?: { keepUserEntries?: boolean }): Promise<void> {
    if (options?.keepUserEntries) {
      const store = await this.load();
      store.entries = store.entries.filter(e => e.source === 'user');
      await this.write(store);
      return;
    }
    try {
      await fs.unlink(this.memoryFile);
    } catch (err: any) {
      if (err?.code !== 'ENOENT') throw err;
    }
  }

  async formatForPrompt(maxChars: number = 800): Promise<string> {
    const store = await this.load();
    if (store.entries.length === 0) return '';

    const lines: string[] = ['## Project Memory:'];
    for (const [cat, cmds] of Object.entries(store.commands)) {
      if (cmds && cmds.length > 0) {
        lines.push(`- ${cat}: ${cmds.join(' | ')}`);
      }
    }
    for (const conv of store.conventions) {
      lines.push(`- convention: ${conv}`);
    }
    for (const entry of store.entries) {
      if (entry.kind === 'note' || entry.kind === 'fact') {
        lines.push(`- ${entry.key}: ${entry.value}`);
      }
    }

    const joined = lines.join('\n');
    if (joined.length <= maxChars) return joined;
    return joined.slice(0, Math.max(40, maxChars - 30)).trimEnd() + '\n... [memory truncated]';
  }
}

export interface SessionMetadata {
  id: string;
  name: string;
  createdAt: string;
  updatedAt: string;
  cwd: string;
  model: string;
  provider?: string;
  turns: number;
  summary?: string;
  objective?: string;
  checkpoint?: string;
  forkedFrom?: string;
  parentSessionId?: string;
  lastDecisions: string[];
  recentFiles: string[];
}

export interface SerializedSession extends SessionMetadata {
  version: number;
  messages: ChatMessage[];
}

/**
 * Persistent Multi-Session & Memory Manager
 *
 * Supports named sessions, session branching/forking (`/fork`), session switching (`/sessions`),
 * and transparent fallback to legacy `.locode/session.json`.
 */
export class SessionMemory {
  private cwd: string;
  private sessionDir: string;
  private sessionsDir: string;
  private legacySessionFile: string;
  private activeSessionFile: string;
  private activeSessionId: string = 'main';

  constructor(cwd: string, sessionDir = path.join(cwd, '.locode')) {
    this.cwd = cwd;
    this.sessionDir = sessionDir;
    this.sessionsDir = path.join(this.sessionDir, 'sessions');
    this.legacySessionFile = path.join(this.sessionDir, 'session.json');
    this.activeSessionFile = path.join(this.sessionDir, 'active_session');
  }

  getActiveSessionId(): string {
    return this.activeSessionId;
  }

  async setActiveSessionId(id: string): Promise<void> {
    this.activeSessionId = id;
    try {
      await fs.mkdir(this.sessionDir, { recursive: true });
      await fs.writeFile(this.activeSessionFile, id.trim(), 'utf8');
    } catch {}
  }

  private async resolveActiveSessionId(): Promise<string> {
    try {
      const stored = await fs.readFile(this.activeSessionFile, 'utf8');
      if (stored && stored.trim()) {
        this.activeSessionId = stored.trim();
      }
    } catch {
      this.activeSessionId = 'main';
    }
    return this.activeSessionId;
  }

  private getSessionFilePath(sessionId: string): string {
    const safeId = sanitizeSessionId(sessionId);
    return assertContainedInDir(this.sessionsDir, path.join(this.sessionsDir, `${safeId}.json`));
  }

  async hasPreviousSession(): Promise<boolean> {
    await this.resolveActiveSessionId();
    const activeFile = this.getSessionFilePath(this.activeSessionId);
    try {
      const stat = await fs.stat(activeFile);
      if (stat.isFile() && stat.size > 0) return true;
    } catch {}

    // Fallback to legacy session file
    try {
      const legacyStat = await fs.stat(this.legacySessionFile);
      return legacyStat.isFile() && legacyStat.size > 0;
    } catch {
      return false;
    }
  }

  async loadSession(sessionId?: string): Promise<SerializedSession | null> {
    if (!sessionId) {
      await this.resolveActiveSessionId();
    }
    const targetId = sessionId || this.activeSessionId;
    const targetFile = this.getSessionFilePath(targetId);

    try {
      let data: string | null = null;
      try {
        data = await fs.readFile(targetFile, 'utf8');
      } catch {
        // If not found in sessions/ and we are targeting 'main', try legacy session.json
        if (targetId === 'main') {
          data = await fs.readFile(this.legacySessionFile, 'utf8');
        }
      }

      if (!data) return null;

      const parsed = JSON.parse(data) as SerializedSession;
      if (parsed && Array.isArray(parsed.messages)) {
        // Strip any leading orphaned tool messages
        while (parsed.messages.length > 0 && parsed.messages[0].role === 'tool') {
          parsed.messages.shift();
        }

        // Fill in missing metadata defaults for legacy sessions
        if (!parsed.id) parsed.id = targetId;
        if (!parsed.name) parsed.name = targetId === 'main' ? 'Main Session' : targetId;
        if (!parsed.createdAt) parsed.createdAt = parsed.updatedAt || new Date().toISOString();
        if (typeof parsed.turns !== 'number') parsed.turns = parsed.messages.filter(m => m.role === 'user').length;

        return parsed;
      }
      return null;
    } catch {
      return null;
    }
  }

  async saveSession(sessionData: {
    model: string;
    messages: ChatMessage[];
    name?: string;
    sessionId?: string;
    lastDecisions?: string[];
    recentFiles?: string[];
    summary?: string;
    objective?: string;
    checkpoint?: string;
    provider?: string;
    forkedFrom?: string;
    parentSessionId?: string;
  }): Promise<void> {
    try {
      await fs.mkdir(this.sessionsDir, { recursive: true });
      const targetId = sessionData.sessionId || this.activeSessionId || 'main';

      // Keep recent messages without raw base64 image payloads so session files stay compact
      // and reloading a chat on a text-only model never replays unsupported image blocks.
      const nonSystemMessages = sessionData.messages.filter(m => m.role !== 'system');
      let savedMessages = nonSystemMessages.slice(-30).map(({ images, ...rest }) => rest);

      while (savedMessages.length > 0 && savedMessages[0].role === 'tool') {
        savedMessages.shift();
      }

      // Check if existing record has createdAt
      let createdAt = new Date().toISOString();
      let turns = savedMessages.filter(m => m.role === 'user').length;
      let sessionName = sessionData.name;

      try {
        const existing = await this.loadSession(targetId);
        if (existing) {
          if (existing.createdAt) createdAt = existing.createdAt;
          if (!sessionName && existing.name) sessionName = existing.name;
        }
      } catch {}

      if (!sessionName) {
        sessionName = targetId === 'main' ? 'Main Session' : targetId;
      }

      const record: SerializedSession = {
        version: 2,
        id: targetId,
        name: sessionName,
        createdAt,
        updatedAt: new Date().toISOString(),
        cwd: this.cwd,
        model: sessionData.model,
        provider: sessionData.provider,
        turns,
        summary: sessionData.summary,
        objective: sessionData.objective,
        checkpoint: sessionData.checkpoint,
        forkedFrom: sessionData.forkedFrom,
        parentSessionId: sessionData.parentSessionId,
        lastDecisions: sessionData.lastDecisions || [],
        recentFiles: sessionData.recentFiles || [],
        messages: savedMessages
      };

      const serialized = JSON.stringify(record, null, 2);

      // Save to sessions/
      await fs.writeFile(this.getSessionFilePath(targetId), serialized, 'utf8');

      // Sync active session if this is the active one
      if (targetId === this.activeSessionId) {
        await fs.writeFile(this.legacySessionFile, serialized, 'utf8');
      }
    } catch {
      // Silently ignore disk write issues
    }
  }

  /**
   * Forks the current session into an independent branch with identical conversation history.
   */
  async forkSession(options?: {
    name?: string;
    messages?: ChatMessage[];
    lastDecisions?: string[];
    recentFiles?: string[];
    summary?: string;
    checkpoint?: string;
    model?: string;
    provider?: string;
  }): Promise<SerializedSession> {
    await fs.mkdir(this.sessionsDir, { recursive: true });
    await this.resolveActiveSessionId();

    const parentId = this.activeSessionId;
    const parentSession = await this.loadSession(parentId);

    const now = new Date();
    const timeTag = `${now.getHours().toString().padStart(2, '0')}${now.getMinutes().toString().padStart(2, '0')}`;
    const randomSuffix = Math.random().toString(36).slice(2, 6);
    const newSessionId = `fork_${timeTag}_${randomSuffix}`;
    const newSessionName = options?.name || `Branch from ${parentSession?.name || parentId} (${now.toLocaleTimeString()})`;

    const messages = options?.messages || parentSession?.messages || [];
    const model = options?.model || parentSession?.model || 'default';
    const provider = options?.provider || parentSession?.provider;
    const lastDecisions = options?.lastDecisions || parentSession?.lastDecisions || [];
    const recentFiles = options?.recentFiles || parentSession?.recentFiles || [];
    const summary = options?.summary || parentSession?.summary;
    const checkpoint = options?.checkpoint || parentSession?.checkpoint;

    const forkedRecord: SerializedSession = {
      version: 2,
      id: newSessionId,
      name: newSessionName,
      createdAt: now.toISOString(),
      updatedAt: now.toISOString(),
      cwd: this.cwd,
      model,
      provider,
      turns: messages.filter(m => m.role === 'user').length,
      summary,
      objective: parentSession?.objective,
      checkpoint,
      forkedFrom: parentSession?.name || parentId,
      parentSessionId: parentId,
      lastDecisions: [...lastDecisions],
      recentFiles: [...recentFiles],
      messages: messages.map(m => ({ ...m }))
    };

    await fs.writeFile(this.getSessionFilePath(newSessionId), JSON.stringify(forkedRecord, null, 2), 'utf8');
    await this.setActiveSessionId(newSessionId);

    return forkedRecord;
  }

  /**
   * Lists all saved sessions ordered by most recently updated.
   */
  async listSessions(): Promise<SessionMetadata[]> {
    await fs.mkdir(this.sessionsDir, { recursive: true });
    await this.resolveActiveSessionId();

    const sessions: SessionMetadata[] = [];
    const seenIds = new Set<string>();

    try {
      const files = await fs.readdir(this.sessionsDir);
      for (const file of files) {
        if (!file.endsWith('.json')) continue;
        const sessionId = file.replace(/\.json$/, '');
        try {
          const content = await fs.readFile(path.join(this.sessionsDir, file), 'utf8');
          const parsed = JSON.parse(content) as SerializedSession;
          if (parsed) {
            seenIds.add(sessionId);
            sessions.push({
              id: parsed.id || sessionId,
              name: parsed.name || (sessionId === 'main' ? 'Main Session' : sessionId),
              createdAt: parsed.createdAt || parsed.updatedAt || new Date().toISOString(),
              updatedAt: parsed.updatedAt || new Date().toISOString(),
              cwd: parsed.cwd || this.cwd,
              model: parsed.model || 'unknown',
              provider: parsed.provider,
              turns: typeof parsed.turns === 'number' ? parsed.turns : (parsed.messages?.filter(m => m.role === 'user').length || 0),
              summary: parsed.summary,
              objective: parsed.objective,
              checkpoint: parsed.checkpoint,
              forkedFrom: parsed.forkedFrom,
              parentSessionId: parsed.parentSessionId,
              lastDecisions: parsed.lastDecisions || [],
              recentFiles: parsed.recentFiles || []
            });
          }
        } catch {}
      }
    } catch {}

    // Check if legacy session.json exists and hasn't been listed
    if (!seenIds.has('main')) {
      try {
        const legacyData = await fs.readFile(this.legacySessionFile, 'utf8');
        const parsed = JSON.parse(legacyData) as SerializedSession;
        if (parsed) {
          sessions.push({
            id: 'main',
            name: 'Main Session',
            createdAt: parsed.updatedAt || new Date().toISOString(),
            updatedAt: parsed.updatedAt || new Date().toISOString(),
            cwd: parsed.cwd || this.cwd,
            model: parsed.model || 'unknown',
            turns: parsed.messages?.filter(m => m.role === 'user').length || 0,
            summary: parsed.summary,
            lastDecisions: parsed.lastDecisions || [],
            recentFiles: parsed.recentFiles || []
          });
        }
      } catch {}
    }

    // Sort by most recently updated
    return sessions.sort((a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime());
  }

  /**
   * Switches the active session to target ID or Name.
   */
  async switchSession(idOrName: string): Promise<SerializedSession | null> {
    const list = await this.listSessions();
    const query = idOrName.trim().toLowerCase();

    // Match by exact ID, prefix ID, or case-insensitive name
    const match = list.find(s =>
      s.id.toLowerCase() === query ||
      s.id.toLowerCase().startsWith(query) ||
      s.name.toLowerCase() === query ||
      s.name.toLowerCase().includes(query)
    );

    if (!match) return null;

    const session = await this.loadSession(match.id);
    if (session) {
      await this.setActiveSessionId(match.id);
    }
    return session;
  }

  /**
   * Deletes a session by ID or name.
   */
  async deleteSession(idOrName: string): Promise<boolean> {
    const list = await this.listSessions();
    const query = idOrName.trim().toLowerCase();

    const match = list.find(s =>
      s.id.toLowerCase() === query ||
      s.name.toLowerCase() === query
    );

    if (!match) return false;

    try {
      await fs.rm(this.getSessionFilePath(match.id), { force: true });
      if (this.activeSessionId === match.id) {
        await this.setActiveSessionId('main');
      }
      return true;
    } catch {
      return false;
    }
  }

  async clearSession(): Promise<void> {
    try {
      await fs.rm(this.getSessionFilePath(this.activeSessionId), { force: true });
      await fs.rm(this.legacySessionFile, { force: true });
    } catch {}
  }
}
