import { ReviewSession, reviewTools } from './review.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { confirm } from '@inquirer/prompts';
import chalk from 'chalk';
import { theme } from '../ui/theme.js';
import { AgentContext, ChatImage, ChatMessage } from '../types.js';
import { allTools, toolRegistry, registerDynamicTool, unregisterDynamicTools } from '../tools/index.js';
import { redactSecrets, redactSecretsFromMessages } from '../utils/secret-redactor.js';
import { ILLMProvider, getModelCapabilities } from '../providers/types.js';
import { createLLMProvider, isCloudProvider, resolveProvider } from '../providers/factory.js';
import { estimateUsageCost, estimatePreflightCost, reconcileUsageCost } from '../runtime/pricing.js';
import { ContextEngine, ContextBudgetBreakdown, ContextCompactionEvent } from './context.js';
import { TerminalRenderer } from '../ui/renderer.js';
import { buildSystemPrompt } from './prompt.js';
import {
  AgentTaskMode,
  ToolCallRecord,
  collectKnownPaths,
  compactModel,
  explicitlyDisablesTools,
  inferTaskMode,
  inspectSmallModelToolCall,
  requestTools
} from './small-model.js';
import { InvalidToolArguments } from '../providers/tool-arguments.js';
import { CheckpointManager } from '../git/checkpoint.js';
import { resolveFileMentions } from './mentions.js';
import { MCPManager } from '../mcp/manager.js';
import { CodeVerifier } from './verifier.js';
import { ArchitectEngine } from './architect.js';
import { ProjectCommandCategory, ProjectMemory, SessionMemory, SessionMetadata, SerializedSession } from './memory.js';
import { extractToolCalls } from '../utils/tool-parser.js';
import {
  StagnationDetector,
  StagnationDiagnosis,
  StagnationThresholds,
  DEFAULT_STAGNATION_THRESHOLDS,
  CLOUD_STAGNATION_THRESHOLDS
} from './stagnation.js';
import { ToolDispatcher } from '../engine/tool-dispatcher.js';
import { PermissionEngine } from '../engine/permission-engine.js';
import { RecoveryController } from '../engine/recovery-controller.js';
import { ExecutionState, DurableToolResult } from '../engine/types.js';
import { HarnessExecutionProfile, resolveExecutionProfile } from '../runtime/profiles.js';
import { ExecutionJournal } from '../journal/journal.js';
import { JournalRecoveryManager, RecoveryInspectionReport } from '../journal/recovery.js';
import { SessionRunner } from '../engine/session-runner.js';
import { TurnExecutor, isReadOnlyTool, NormalizedGeneration, GenerationOutcomeType, TurnBatchProgressTracker as ProgressTracker } from '../engine/turn-executor.js';
import { RepairCoordinator } from '../engine/repair-coordinator.js';

export interface SessionStats {
  turns: number;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  totalDurationMs: number;
  modelCalls: number;
  toolCalls: number;
  successfulToolCalls: number;
  failedToolCalls: number;
  emptyGenerations: number;
  recoveries: number;
  retries: number;
  progressLoopsDetected: number;
  verificationRuns: number;
  tokensSavedByCompression: number;
  tokensAvoidedByDeduplication: number;
}

export type { GenerationOutcomeType, NormalizedGeneration, TurnBatchProgressTracker as ProgressTracker } from '../engine/turn-executor.js';

export interface CycleInfo {
  detected: boolean;
  period: number;
  repetitions: number;
  summary: string;
}

/**
 * Detects if recent tool execution signatures form a repeating periodic cycle.
 * Traps period 1 (identical call), period 2 (A-B-A-B ping-pong), period 3, and period 4.
 */
export function detectToolExecutionCycle(signatures: string[]): CycleInfo {
  return RecoveryController.detectToolCycle(signatures);
}

function isToolActionPreamble(text: string): boolean {
  const preamble = text.replace(/^\s*<think>[\s\S]*?<\/think>/i, '').trim();
  // Recover only from a brief promise of workspace work. Completed answers can contain the same wording.
  if (preamble.length > 240 || /[\r\n]|[.!?:]\s+\S/.test(preamble)) return false;
  return /^(?:let me|let's|i will|i['’]ll|i(?:['’]m| am) going to|next i need to|proceeding to)\s+(?:now\s+)?(?:read|check|run|inspect|look|see|fix|examine|edit|write|test|verify|update|modify|create)\b/i.test(preamble) &&
    /\b(?:files?|repo(?:sitory)?|workspace|code(?:base)?|project|tests?|commands?|logs?|diff|build|lint)\b|\b[\w-]+\.[\w-]+\b/i.test(preamble);
}

export class AgentLoop {
  private messages: ChatMessage[] = [];
  private provider: ILLMProvider;
  private renderer: TerminalRenderer;
  private contextEngine: ContextEngine;
  private context: AgentContext;
  private checkpointManager: CheckpointManager;
  private mcpManager: MCPManager;
  private stats: SessionStats = {
    turns: 0,
    totalTokens: 0,
    promptTokens: 0,
    completionTokens: 0,
    totalDurationMs: 0,
    modelCalls: 0,
    toolCalls: 0,
    successfulToolCalls: 0,
    failedToolCalls: 0,
    emptyGenerations: 0,
    recoveries: 0,
    retries: 0,
    progressLoopsDetected: 0,
    verificationRuns: 0,
    tokensSavedByCompression: 0,
    tokensAvoidedByDeduplication: 0
  };

  private sessionMemory: SessionMemory;
  private projectMemory: ProjectMemory;
  private projectMemorySummary: string = '';
  private projectMemoryLoadedForCwd: string = '';
  private pinnedMode?: AgentTaskMode;
  private activeMode?: AgentTaskMode;
  private lastPromptKey: string = '';
  private smallModelHistory: ToolCallRecord[] = [];
  private onCompactedCallback?: (evt: ContextCompactionEvent) => void;
  private stagnationDetector: StagnationDetector;
  private state: ExecutionState = 'idle';
  private executionProfile: HarnessExecutionProfile;
  private toolDispatcher: ToolDispatcher;
  private recoveryController: RecoveryController;
  private permissionEngine: PermissionEngine;
  private journal: ExecutionJournal;
  private sessionRunner: SessionRunner;
  private repairCoordinator: RepairCoordinator;
  private turnExecutor: TurnExecutor;
  private pendingPromptRefresh: Promise<void> | null = null;
  private currentWatchdog?: { pause: () => void; resume: () => void };

  constructor(context: AgentContext, renderer: TerminalRenderer, customProvider?: ILLMProvider) {
    this.context = context;
    if (!this.context.provider) {
      this.context.provider = resolveProvider(context);
    }
    this.renderer = renderer;
    this.provider = customProvider || createLLMProvider(context);
    const effectiveNumCtx = context.numCtx || this.provider.getNumCtx?.() || 8192;
    this.context.numCtx = effectiveNumCtx;
    this.contextEngine = new ContextEngine(effectiveNumCtx, context.cwd);
    this.context.contextEngine = this.contextEngine;
    this.checkpointManager = new CheckpointManager(context.cwd);
    this.mcpManager = new MCPManager(context.cwd, { trusted: context.trustProjectMcp ?? false });
    this.sessionMemory = new SessionMemory(context.cwd, context.sessionDir);
    this.projectMemory = new ProjectMemory(context.cwd, context.sessionDir ? { storageDir: context.sessionDir } : undefined);
    this.journal = new ExecutionJournal({ cwd: context.cwd, journalDir: context.sessionDir });
    this.sessionRunner = new SessionRunner(context.cwd, this.journal, this.sessionMemory);

    const isCloud = isCloudProvider(this.context.provider);
    const defaultThresholds = isCloud ? CLOUD_STAGNATION_THRESHOLDS : DEFAULT_STAGNATION_THRESHOLDS;
    this.stagnationDetector = new StagnationDetector({ ...defaultThresholds, ...context.stagnationThresholds });
    this.repairCoordinator = new RepairCoordinator(context.cwd, this.checkpointManager, this.stagnationDetector);

    this.executionProfile = resolveExecutionProfile(isCloud);
    this.permissionEngine = new PermissionEngine({
      autoApprove: this.context.autoApprove,
      allowNetwork: this.executionProfile.privacyPolicy.allowWebAccess
    });
    this.toolDispatcher = new ToolDispatcher(
      this.permissionEngine,
      {
        onBeforeApproval: () => {
          this.renderer.stopSpinner();
        },
        confirmApproval: async (toolName, args, reason) => {
          this.renderer.stopSpinner();
          this.currentWatchdog?.pause();
          try {
            if (this.context.confirmTool) return await this.context.confirmTool(toolName, args, reason);
            const detail = args?.command ? ` [${args.command}]` : (args?.path ? ` [${args.path}]` : '');
            return await confirm({
              message: `approve ${theme.accent(toolName)}${theme.secondary(detail)}?${reason ? ` (${reason})` : ''}`,
              default: true
            });
          } catch {
            return false;
          } finally {
            this.currentWatchdog?.resume();
          }
        },
        onExecutionStarted: (toolName, args) => {
          const detail = toolName === 'run_command' && args?.command ? ` (${args.command.slice(0, 45)})` : '';
          this.renderer.startSpinner(`Executing ${toolName}${detail}...`);
        },
        onProgress: (prog) => {
          const sec = Math.floor(prog.elapsedMs / 1000);
          const hint = prog.lastOutput ? ` · ${prog.lastOutput.slice(0, 45)}` : '';
          this.renderer.startSpinner(`Executing... (${sec}s${hint})`);
        }
      },
      this.journal
    );
    this.turnExecutor = new TurnExecutor(
      this.toolDispatcher,
      this.permissionEngine,
      this.journal,
      this.renderer,
      this.checkpointManager
    );
    this.recoveryController = new RecoveryController(
      this.stagnationDetector,
      isCloud ? 10 : 5
    );
  }

  getJournal(): ExecutionJournal {
    return this.journal;
  }

  getSessionRunner(): SessionRunner {
    return this.sessionRunner;
  }

  getRepairCoordinator(): RepairCoordinator {
    return this.repairCoordinator;
  }

  getTurnExecutor(): TurnExecutor {
    return this.turnExecutor;
  }

  /**
   * Resumes an interrupted task from the durable execution journal.
   * Performs workspace hash verification and reconciles interrupted tool calls safely.
   */
  async resumeTask(): Promise<RecoveryInspectionReport> {
    const recoveryManager = new JournalRecoveryManager(this.context.cwd, this.journal.getJournalDir());
    const report = await recoveryManager.inspectWorkspaceAndJournal();

    if (report.canSafelyResume) {
      await recoveryManager.applyRecoveryToAgent(this, report);
      this.renderer.printSuccess(
        `[Durable Journal Resume] Restored previous task: "${report.snapshot?.objective || 'unspecified'}"`
      );
      if (report.reconciledTools.length > 0) {
        this.renderer.printWarning(
          `Reconciled ${report.reconciledTools.length} tool calls (${report.reconciledTools.filter(t => t.resolution === 'applied_verified').length} verified edits on disk, 0 duplicated side effects).`
        );
      }
    } else if (report.hasJournal) {
      this.renderer.printWarning(
        `[Durable Journal Warning] Cannot automatically resume task: ${report.reason || 'Uncertain state detected.'}`
      );
      for (const rec of report.reconciledTools.filter(t => t.requiresUserConfirmation)) {
        this.renderer.printWarning(`- ${rec.toolName} (${rec.toolCallId}): ${rec.details}`);
      }
      for (const div of report.divergences) {
        this.renderer.printError(`- ${div}`);
      }
    }

    return report;
  }

  getState(): ExecutionState {
    return this.state;
  }

  getExecutionProfile(): HarnessExecutionProfile {
    return this.executionProfile;
  }

  private classifyVerifiedCommand(command: string): ProjectCommandCategory | null {
    if (/\b(tsc|typecheck|mypy|py_compile)\b/i.test(command)) return 'typecheck';
    if (/\b(eslint|lint|ruff|clippy|flake8)\b/i.test(command)) return 'lint';
    if (/\b(test|pytest|vitest|jest|mocha|cargo\s+test|go\s+test)\b/i.test(command)) return 'test';
    if (/\b(build|tsup|vite\s+build|cargo\s+build|go\s+build)\b/i.test(command)) return 'build';
    return null;
  }

  private async ensureProjectMemoryLoaded(): Promise<string> {
    if (this.projectMemoryLoadedForCwd === this.context.cwd) {
      return this.projectMemorySummary;
    }
    try {
      this.projectMemorySummary = await this.projectMemory.formatForPrompt(800);
    } catch {
      this.projectMemorySummary = '';
    }
    this.projectMemoryLoadedForCwd = this.context.cwd;
    return this.projectMemorySummary;
  }

  private async buildCurrentSystemPrompt(mode?: AgentTaskMode): Promise<string> {
    const isCloud = isCloudProvider(this.context.provider);
    const allowFullRepo = this.executionProfile.privacyPolicy.allowFullRepoContext;
    const compact = compactModel(this.context);
    const projectMemorySummary = await this.ensureProjectMemoryLoaded();
    const effectiveMode = mode ?? this.pinnedMode ?? this.activeMode;
    const focusFiles = this.contextEngine.getTaskState().relevantFiles;
    const prompt = await buildSystemPrompt(this.context.cwd, isCloud, allowFullRepo, compact, {
      mode: effectiveMode,
      focusFiles: focusFiles.length > 0 ? focusFiles : undefined,
      projectMemorySummary: projectMemorySummary || undefined
    });
    this.lastPromptKey = `${this.context.cwd}|${isCloud}|${allowFullRepo}|${compact}|${effectiveMode || ''}|${projectMemorySummary}`;
    return prompt;
  }

  private async recordVerifiedCommandMemory(command?: string): Promise<void> {
    if (!command || !command.trim()) return;
    const category = this.classifyVerifiedCommand(command);
    if (!category) return;
    try {
      await this.projectMemory.recordCommand(category, command.trim(), 'learned');
      this.projectMemorySummary = await this.projectMemory.formatForPrompt(800);
      this.projectMemoryLoadedForCwd = this.context.cwd;
    } catch {}
  }

  setMode(mode: AgentTaskMode | undefined): void {
    this.pinnedMode = mode;
    this.activeMode = mode;
    this.pendingPromptRefresh = this.refreshSystemPrompt();
  }

  getMode(): AgentTaskMode | undefined {
    return this.pinnedMode ?? this.activeMode;
  }

  getProjectMemory(): ProjectMemory {
    return this.projectMemory;
  }

  getContextBudget(): ContextBudgetBreakdown {
    const mode = this.getMode();
    const objective = this.contextEngine.getTaskState().objective || '';
    const activeTools = requestTools(
      this.context,
      allTools,
      this.executionProfile.privacyPolicy.allowWebAccess,
      objective,
      mode
    );
    return this.contextEngine.getBudgetBreakdown(this.messages, activeTools);
  }

  setOnCompacted(cb: ((evt: ContextCompactionEvent) => void) | undefined): void {
    this.onCompactedCallback = cb;
  }

  /**
   * Returns a redacted, bounded snapshot of the current model context for the Context Inspector Raw tab.
   */
  getRawContextPreview(maxCharsPerMessage = 4000, maxMessages = 60): {
    system: string;
    toolNames: string[];
    messagesCount: number;
    breakdown: ContextBudgetBreakdown;
    messages: Array<{ role: ChatMessage['role']; name?: string; content: string; truncated?: boolean }>;
  } {
    const mode = this.getMode();
    const objective = this.contextEngine.getTaskState().objective || '';
    const activeTools = requestTools(
      this.context,
      allTools,
      this.executionProfile.privacyPolicy.allowWebAccess,
      objective,
      mode
    );
    const breakdown = this.contextEngine.getBudgetBreakdown(this.messages, activeTools);
    const redacted = redactSecretsFromMessages(this.messages);
    const sysMsg = redacted.find(m => m.role === 'system')?.content || '';
    const nonSys = redacted.filter(m => m.role !== 'system');
    const sliced = nonSys.slice(-Math.max(1, maxMessages)).map(m => {
      const content = m.content || '';
      if (content.length > maxCharsPerMessage) {
        return {
          role: m.role,
          ...(m.name ? { name: m.name } : {}),
          content: content.slice(0, maxCharsPerMessage) + '\n... [truncated for preview]',
          truncated: true
        };
      }
      return {
        role: m.role,
        ...(m.name ? { name: m.name } : {}),
        content
      };
    });

    return {
      system: sysMsg.length > maxCharsPerMessage * 2
        ? sysMsg.slice(0, maxCharsPerMessage * 2) + '\n... [truncated for preview]'
        : sysMsg,
      toolNames: activeTools.map(t => t.name),
      messagesCount: this.messages.length,
      breakdown,
      messages: sliced
    };
  }

  /**
   * Runs compaction immediately on demand (e.g. from the Context Inspector Compact button)
   * and records/emits a compaction event when tokens are actually reclaimed.
   */
  forceCompact(options?: { keepRecentMessages?: number; synthesizedFindings?: string }): {
    beforeTokens: number;
    afterTokens: number;
    compacted: boolean;
    event: ContextCompactionEvent;
    breakdown: ContextBudgetBreakdown;
  } {
    const mode = this.getMode();
    const objective = this.contextEngine.getTaskState().objective || '';
    const activeTools = requestTools(
      this.context,
      allTools,
      this.executionProfile.privacyPolicy.allowWebAccess,
      objective,
      mode
    );
    const toolTokens = this.contextEngine.estimateToolsTokens(activeTools);
    const beforeTokens = this.contextEngine.estimateMessagesTokens(this.messages);
    const runsBefore = this.contextEngine.getStats().compactionRuns;

    const pruned = this.contextEngine.compact(this.messages, {
      keepRecentMessages: options?.keepRecentMessages ?? 6,
      synthesizedFindings: options?.synthesizedFindings,
      toolOverhead: toolTokens,
      activeGoal: objective || undefined
    });
    if (pruned !== this.messages) {
      this.messages = pruned;
    }

    let afterTokens = this.contextEngine.estimateMessagesTokens(this.messages);
    // If history was still below automatic threshold, still allow manual stale-output pruning + folding when > 4 msgs
    if (afterTokens >= beforeTokens && this.messages.length > 6) {
      const keepRecent = options?.keepRecentMessages ?? 4;
      const checkpoint = this.contextEngine.generateCheckpoint(options?.synthesizedFindings);
      const sys = this.messages[0];
      const firstUser = this.messages.find(m => m.role === 'user');
      let tailStart = Math.max(1, this.messages.length - keepRecent);
      while (tailStart > 1 && this.messages[tailStart].role === 'tool') tailStart--;
      const tail = this.messages.slice(tailStart).filter(m => m !== sys && m !== firstUser && m.role !== 'system');
      this.messages = [
        ...(sys ? [sys] : []),
        ...(firstUser ? [firstUser] : []),
        { role: 'user', content: `[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n${checkpoint}` },
        ...tail
      ];
      afterTokens = this.contextEngine.estimateMessagesTokens(this.messages);
    }

    const compacted = this.contextEngine.getStats().compactionRuns > runsBefore || afterTokens < beforeTokens;
    if (compacted) {
      this.smallModelHistory = [];
    }
    const event = this.contextEngine.recordCompactionEvent({
      turn: this.stats.turns || this.stats.modelCalls || 0,
      beforeTokens,
      afterTokens
    });
    this.onCompactedCallback?.(event);
    return {
      beforeTokens,
      afterTokens,
      compacted,
      event,
      breakdown: this.contextEngine.getBudgetBreakdown(this.messages, activeTools)
    };
  }

  private async refreshSystemPrompt(mode?: AgentTaskMode): Promise<void> {
    if (this.messages.length > 0 && this.messages[0].role === 'system') {
      try {
        const prompt = await this.buildCurrentSystemPrompt(mode);
        if (this.messages[0]?.role === 'system') {
          this.messages[0].content = prompt;
        }
      } catch {}
    }
  }

  setExecutionProfile(profile: Partial<HarnessExecutionProfile>) {
    this.executionProfile = {
      ...this.executionProfile,
      ...profile,
      privacyPolicy: {
        ...this.executionProfile.privacyPolicy,
        ...profile.privacyPolicy
      },
      costPolicy: {
        ...this.executionProfile.costPolicy,
        ...profile.costPolicy
      }
    };

    // Coherent transition: update permission engine network and approval policies
    this.permissionEngine.setPolicy({
      allowNetwork: this.executionProfile.privacyPolicy.allowWebAccess,
      autoApprove: this.context.autoApprove
    });

    // Synchronize system prompt with updated privacy settings
    this.pendingPromptRefresh = this.refreshSystemPrompt();
  }

  getToolDispatcher(): ToolDispatcher {
    return this.toolDispatcher;
  }

  getPermissionEngine(): PermissionEngine {
    return this.permissionEngine;
  }

  getRecoveryController(): RecoveryController {
    return this.recoveryController;
  }

  async init() {
    this.state = 'initializing';
    await this.journal.init();
    this.messages = [{
      role: 'system',
      content: await this.buildCurrentSystemPrompt()
    }];

    // Restore previous session memory if available
    const prevSession = await this.sessionMemory.loadSession();
    if (prevSession && prevSession.messages.length > 0) {
      // Rehydrate durable decisions and task state
      if (prevSession.lastDecisions && prevSession.lastDecisions.length > 0) {
        for (const dec of prevSession.lastDecisions) {
          this.contextEngine.addDecision(dec);
        }
      }

      // Rehydrate previous non-system messages into context
      this.messages.push(...prevSession.messages);

      const turnCount = prevSession.messages.filter(m => m.role === 'user').length;
      const fileCount = prevSession.recentFiles?.length || 0;
      this.renderer.printSuccess(
        `Restored session memory: ${turnCount} previous turns reloaded (${fileCount} relevant files tracked)`
      );
    }

    // Connect MCP servers if configured
    const mcpTools = await this.mcpManager.init();
    for (const tool of mcpTools) {
      registerDynamicTool(tool);
    }

    if (mcpTools.length > 0) {
      const servers = this.mcpManager.getActiveServers().join(', ');
      this.renderer.printSuccess(`Connected to MCP servers [${servers}] with ${mcpTools.length} tools`);
    }
  }

  getMCPManager(): MCPManager {
    return this.mcpManager;
  }

  getContextEngine(): ContextEngine {
    return this.contextEngine;
  }

  async close() {
    const unregisterToolNames = await this.mcpManager.closeAll();
    unregisterDynamicTools(unregisterToolNames);
  }

  setContext(context: Partial<AgentContext>) {
    if (context.cwd && context.cwd !== this.context.cwd) {
      this.projectMemory = new ProjectMemory(context.cwd, (context.sessionDir ?? this.context.sessionDir) ? { storageDir: context.sessionDir ?? this.context.sessionDir } : undefined);
      this.projectMemoryLoadedForCwd = '';
      this.lastPromptKey = '';
    }
    this.context = { ...this.context, ...context };
    if (context.autoApprove !== undefined) {
      this.permissionEngine.setPolicy({ autoApprove: context.autoApprove });
    }
    if (context.model) {
      this.provider.setModel(context.model);
    }
    if (context.numCtx) {
      if (this.provider.setNumCtx) {
        this.provider.setNumCtx(context.numCtx);
      }
      this.contextEngine.setMaxTokens(context.numCtx);
    }
    if (context.stagnationThresholds) {
      this.stagnationDetector = new StagnationDetector(context.stagnationThresholds);
    } else if (context.provider) {
      const isCloud = isCloudProvider(context.provider);
      const defaultThresholds = isCloud ? CLOUD_STAGNATION_THRESHOLDS : DEFAULT_STAGNATION_THRESHOLDS;
      this.stagnationDetector = new StagnationDetector(defaultThresholds);
      this.recoveryController = new RecoveryController(this.stagnationDetector, isCloud ? 10 : 5);
      this.executionProfile = resolveExecutionProfile(isCloud);
      this.permissionEngine.setPolicy({
        allowNetwork: this.executionProfile.privacyPolicy.allowWebAccess,
        autoApprove: this.context.autoApprove
      });
    }
    this.context.contextEngine = this.contextEngine;
  }

  setProvider(provider: ILLMProvider, providerType?: import('../types.js').ProviderType) {
    this.provider = provider;
    if (providerType) {
      this.context.provider = providerType;
      if (this.context.apiKey && !isCloudProvider(providerType)) {
        this.context.apiKey = undefined;
      }
      const isCloud = isCloudProvider(providerType);
      const defaultThresholds = isCloud ? CLOUD_STAGNATION_THRESHOLDS : DEFAULT_STAGNATION_THRESHOLDS;
      this.stagnationDetector = new StagnationDetector(defaultThresholds);
      this.recoveryController = new RecoveryController(this.stagnationDetector, isCloud ? 10 : 5);
      this.executionProfile = resolveExecutionProfile(isCloud);
      this.permissionEngine.setPolicy({
        allowNetwork: this.executionProfile.privacyPolicy.allowWebAccess,
        autoApprove: this.context.autoApprove
      });
      this.pendingPromptRefresh = this.refreshSystemPrompt();
    }
  }

  getStagnationDetector(): StagnationDetector {
    return this.stagnationDetector;
  }

  getProvider(): ILLMProvider {
    return this.provider;
  }

  getContext(): AgentContext {
    return this.context;
  }

  getStats(): SessionStats {
    const engineStats = this.contextEngine.getStats();
    return {
      ...this.stats,
      tokensSavedByCompression: engineStats.tokensSavedByCompression,
      tokensAvoidedByDeduplication: engineStats.tokensAvoidedByDeduplication
    };
  }

  async clearHistory() {
    this.smallModelHistory = [];
    this.contextEngine.resetTelemetry();
    this.messages = [{
      role: 'system',
      content: await this.buildCurrentSystemPrompt()
    }];
    await this.sessionMemory.clearSession();
  }

  getSessionMemory(): SessionMemory {
    return this.sessionMemory;
  }

  async forkSession(name?: string): Promise<{ id: string; name: string }> {
    const forked = await this.sessionMemory.forkSession({
      name,
      messages: this.messages,
      lastDecisions: this.contextEngine.getTaskState().decisions,
      recentFiles: this.contextEngine.getTaskState().relevantFiles,
      summary: this.contextEngine.getTaskState().objective,
      checkpoint: this.contextEngine.getLatestCheckpoint(),
      model: this.context.model,
      provider: this.context.provider
    });
    return { id: forked.id, name: forked.name };
  }

  async listSessions(): Promise<SessionMetadata[]> {
    return this.sessionMemory.listSessions();
  }

  async switchSession(idOrName: string): Promise<{ success: boolean; session?: SerializedSession; message: string }> {
    const session = await this.sessionMemory.switchSession(idOrName);
    if (!session) {
      return { success: false, message: `Session matching "${idOrName}" not found.` };
    }
    this.messages = session.messages ? session.messages.map(m => ({ ...m })) : [];
    if (session.model && session.model !== this.context.model) {
      this.context.model = session.model;
      this.provider.setModel(session.model);
    }
    await this.refreshSystemPrompt();
    return { success: true, session, message: `Switched to session "${session.name}" (${session.id})` };
  }

  getMessages(): ChatMessage[] {
    return this.messages;
  }

  async undo(): Promise<{ success: boolean; message: string }> {
    return await this.checkpointManager.undo();
  }

  /**
   * Enforces cloud privacy and secret-redaction policies at every outgoing request boundary.
   */
  private prepareMessagesForProvider(messages: ChatMessage[]): ChatMessage[] {
    if (this.executionProfile.privacyPolicy.redactSecrets || isCloudProvider(this.context.provider)) {
      return redactSecretsFromMessages(messages);
    }
    return messages;
  }

  /**
   * Generates a clean Conventional Commit message based on git diff
   */
  async generateCommitMessage(diffText: string): Promise<string> {
    const prompt = `Based on the following git diff, generate a concise Conventional Commit message (e.g. "feat: add user auth" or "fix(parser): handle empty strings"). Output ONLY the commit message without any quotes or explanations.\n\nGit diff:\n${diffText.slice(0, 4000)}`;

    try {
      const res = await this.provider.chat(this.prepareMessagesForProvider([
        { role: 'user', content: prompt }
      ]), []);
      return res.content.trim().replace(/^["']|["']$/g, '');
    } catch {
      return 'chore: update project files';
    }
  }

  /**
   * Normalizes raw LLM generation results into structured outcomes,
   * cleanly distinguishing text responses, tool calls, empty responses, and provider errors.
   */
  public normalizeResponse(response: any, rawError?: any): NormalizedGeneration {
    return TurnExecutor.normalizeResponse(response, rawError);
  }

  async step(userInput?: string): Promise<NormalizedGeneration> {
    if (this.pendingPromptRefresh) {
      await this.pendingPromptRefresh;
      this.pendingPromptRefresh = null;
    }

    if (this.messages.length === 0) {
      await this.init();
    }

    if (userInput) {
      const { processedPrompt, injectedFiles } = await resolveFileMentions(userInput, this.context.cwd);
      if (injectedFiles.length > 0) {
        this.renderer.printMentionedFiles(injectedFiles);
      }
      this.contextEngine.setObjective(userInput);
      this.messages.push({
        role: 'user',
        content: processedPrompt
      });
    }

    const effectiveMode = this.pinnedMode ?? (userInput ? inferTaskMode(userInput) : this.activeMode);
    this.activeMode = effectiveMode;
    await this.refreshSystemPrompt(effectiveMode);
    const activeTools = requestTools(
      this.context,
      allTools,
      this.executionProfile.privacyPolicy.allowWebAccess,
      userInput ?? '',
      effectiveMode
    );

    const outgoingMessages = this.prepareMessagesForProvider(this.messages);
    const chatOpts: import('../providers/types.js').ChatOptions = {
      signal: this.context.signal
    };
    if (this.context.maxOutputTokens) {
      chatOpts.maxTokens = this.context.maxOutputTokens;
    }

    let rawResponse: any;
    let rawError: any;
    try {
      rawResponse = await this.provider.chat(outgoingMessages, activeTools, undefined, chatOpts);
    } catch (err: any) {
      rawError = err;
    }

    const outcome = this.normalizeResponse(rawResponse, rawError);

    if (outcome.toolCalls && outcome.toolCalls.length > 0) {
      this.messages.push({
        role: 'assistant',
        content: outcome.cleanedText || '',
        tool_calls: outcome.toolCalls
      });

      const batchOutcome = await this.turnExecutor.executeTurnBatch(
        outcome.toolCalls,
        this.context,
        {
          profile: this.executionProfile,
          signal: this.context.signal,
          checkpointManager: this.checkpointManager,
          renderer: this.renderer,
          stagnationDetector: this.stagnationDetector,
          recoveryController: this.recoveryController,
          contextEngine: this.contextEngine
        }
      );

      for (const msg of batchOutcome.toolMessages) {
        this.messages.push(msg);
      }
    } else if (outcome.type === 'TEXT_FINAL' || !outcome.toolCalls || outcome.toolCalls.length === 0) {
      this.messages.push({
        role: 'assistant',
        content: outcome.rawContent || ''
      });
    }

    return outcome;
  }

  async run(userInput: string, images?: ChatImage[]) {
    if (this.pendingPromptRefresh) {
      await this.pendingPromptRefresh;
      this.pendingPromptRefresh = null;
    }

    if (this.messages.length === 0) {
      await this.init();
    }

    // 1. Create a git checkpoint prior to making any modifications
    await this.checkpointManager.createCheckpoint(this.context.fileCheckpointsOnly);

    // 2. Resolve any @file references in user prompt
    const { processedPrompt, injectedFiles } = await resolveFileMentions(userInput, this.context.cwd);
    if (injectedFiles.length > 0) {
      this.renderer.printMentionedFiles(injectedFiles);
    }

    this.contextEngine.setObjective(userInput);
    const effectiveMode = this.pinnedMode ?? inferTaskMode(userInput);
    const toolsDisabled = explicitlyDisablesTools(userInput);
    this.activeMode = effectiveMode;
    const review = !toolsDisabled && effectiveMode === "review" ? new ReviewSession(this.context.cwd) : undefined;
    const isReadOnlyMode = effectiveMode === 'ask' || effectiveMode === 'plan' || effectiveMode === 'review' || effectiveMode === 'research';
    this.smallModelHistory = [];

    // Ensure system prompt reflects active mode and project memory before starting turn
    const memSummary = await this.ensureProjectMemoryLoaded();
    const expectedPromptKey = `${this.context.cwd}|${isCloudProvider(this.context.provider)}|${this.executionProfile.privacyPolicy.allowFullRepoContext}|${compactModel(this.context)}|${effectiveMode}|${memSummary}`;
    if (this.lastPromptKey !== expectedPromptKey) {
      await this.refreshSystemPrompt(effectiveMode);
    }

    await this.journal.init();
    await this.journal.recordEvent('task_started', {
      objective: userInput,
      model: this.context.model,
      provider: this.context.provider,
      executionProfile: this.executionProfile,
      cwd: this.context.cwd
    });

    // Colloquial Nudge Transformer:
    // When the user inputs brief colloquial continuation nudges (e.g. "continue", "work", "proceed", "next"),
    // open-weights models often reply with conversational affirmations instead of invoking tools.
    // Transform colloquial nudges into an explicit action directive while preserving conversational history.
    const colloquialNudgeRegex = /^(continue|continu3|proceed|go on|work|work man|more|next|do it|keep going|carry on)[\s.!]*/i;
    let finalUserPrompt = processedPrompt;
    if (!toolsDisabled && this.messages.length > 2 && colloquialNudgeRegex.test(userInput.trim())) {
      finalUserPrompt = `[USER DIRECTIVE] ${userInput.trim()}. Resume pending milestones immediately. You MUST call the required tool now rather than outputting conversational status updates.`;
    }

    this.messages.push({
      role: 'user',
      content: finalUserPrompt,
      ...(images && images.length > 0 ? { images } : {})
    });

    const reviewGoal = this.messages.at(-1)!;
    let reviewCompleted = false;
    let reviewFailure = "the review stopped before a final answer";

    // Adaptive execution budget governed by active HarnessExecutionProfile:
    // Strictly bounded by ABSOLUTE_MAX_STEPS to prevent runaway loops.
    const isCloud = isCloudProvider(this.context.provider);
    const ABSOLUTE_MAX_STEPS = isCloud ? 250 : 120;
    let safetyCeiling = Math.min(this.executionProfile.safetyCeiling, ABSOLUTE_MAX_STEPS);
    let stepCount = 0;
    let retriedArguments = false;
    let argumentCorrection: string | undefined;
    let consecutiveGuardBlocks = 0;
    let readStepCount = 0;
    let hasModifiedCode = false;
    let disableThinkingForNextCall = false;
    let repairAttempts = 0;
    const maxRepairAttempts = 3;
    let turnCost = 0;
    let endedWithFinalAssistantText = false;

    // Whole-task timeout enforcement from active execution profile
    const profileTimeoutMs = this.executionProfile.timeoutMs;
    const taskAbortController = new AbortController();
    let taskTimeoutTimer: NodeJS.Timeout | undefined;
    let timerRemainingMs = profileTimeoutMs;
    let timerStartTime = Date.now();

    const pauseWatchdog = () => {
      if (taskTimeoutTimer) {
        clearTimeout(taskTimeoutTimer);
        taskTimeoutTimer = undefined;
        const elapsed = Date.now() - timerStartTime;
        timerRemainingMs = Math.max(1000, timerRemainingMs - elapsed);
      }
    };

    const resumeWatchdog = () => {
      if (profileTimeoutMs > 0 && timerRemainingMs > 0 && !taskAbortController.signal.aborted) {
        timerStartTime = Date.now();
        taskTimeoutTimer = setTimeout(() => {
          taskAbortController.abort(new Error(`Task timeout: Exceeded execution profile timeout of ${profileTimeoutMs}ms`));
        }, timerRemainingMs);
      }
    };

    if (profileTimeoutMs > 0) {
      resumeWatchdog();
    }

    this.currentWatchdog = { pause: pauseWatchdog, resume: resumeWatchdog };

    const effectiveSignal = this.context.signal
      ? AbortSignal.any([this.context.signal, taskAbortController.signal])
      : taskAbortController.signal;

    try {

    const progress: ProgressTracker = {
      recentToolSignatures: [],
      recentFailureSignatures: [],
      filesModified: new Set<string>(),
      fileReadTurns: new Map<string, number>(),
      fileEditCounts: new Map<string, number>(),
      fileContentHashes: new Map<string, string[]>(),
      fastLintFailuresPerFile: new Map<string, number>(),
      consecutiveCycleDetections: 0,
      consecutiveToolFailures: 0,
      successfulToolCount: 0,
      failedToolCount: 0,
      consecutiveNoProgressCount: 0,
      consecutiveEmptyResponses: 0,
      consecutiveFluffCount: 0,
      actionNudgeGiven: false
    };

    const taskRequestsModification = !toolsDisabled && !isReadOnlyMode && /\b(add|fix|edit|modify|update|change|create|implement|style|improve|refactor|remove|delete|write|build|setup|redesign)\b/i.test(userInput);

    while (stepCount < safetyCeiling) {
      if (effectiveSignal.aborted) {
        this.renderer.printWarning('Execution cancelled or timed out.');
        break;
      }
      stepCount++;

      // Run working synthesis when approaching context boundary
      let synthesizedFindings: string | undefined;
      const currentMsgTokens = this.contextEngine.estimateMessagesTokens(this.messages);
      let activeTools = requestTools(
        this.context,
        allTools,
        this.executionProfile.privacyPolicy.allowWebAccess,
        userInput,
        effectiveMode
      );
      const reviewReadDeadline = profileTimeoutMs > 0 &&
        timerRemainingMs - (Date.now() - timerStartTime) < 120_000;
      const assessingReview = review?.needsAssessment === true;
      if (review && !assessingReview && (review.exhausted || stepCount >= 24 || reviewReadDeadline)) {
        const summary = review.report();
        this.renderer.printAssistantMessage(summary);
        this.messages.push({ role: 'assistant', content: summary });
        await this.journal.recordEvent('task_completed', {
          finalStatus: 'success', totalTurns: stepCount, totalToolCalls: this.stats.toolCalls, summary
        });
        reviewCompleted = true;
        break;
      }
      if (review) {
        activeTools = assessingReview
          ? []
          : allTools.filter(tool => reviewTools.has(tool.name));
      }
      const toolTokens = this.contextEngine.estimateToolsTokens(activeTools);
      const maxTokens = this.contextEngine.getMaxTokens();
      const hasSynthesisHeadroom = currentMsgTokens + toolTokens < maxTokens - 1500;

      if (
        !review && this.contextEngine.shouldCompact(this.messages, toolTokens) &&
        this.messages.length > 6 &&
        hasSynthesisHeadroom &&
        progress.consecutiveNoProgressCount === 0
      ) {
        this.renderer.startSpinner('Saving working state before memory fold...');
        try {
          const synthesisPrompt: ChatMessage = {
            role: 'user',
            content: '[DIRECTIVE] Working state fold. State in 1 concise sentence what file inspection or code modification you will perform next. Then immediately execute it with the appropriate tool.'
          };
          const preFoldTurn = [...this.messages, synthesisPrompt];
          const digest = await this.provider.chat(this.prepareMessagesForProvider(preFoldTurn), [], undefined, { toolChoice: 'none' });
          if (digest.content && digest.content.trim()) {
            synthesizedFindings = digest.content.trim();
          }
        } catch {
          // Graceful fallback
        } finally {
          this.renderer.stopSpinner();
        }
      }

      // Compact context respecting prefix stability
      const compactionRunsBefore = this.contextEngine.getStats().compactionRuns;
      const tokensBeforeCompaction = this.contextEngine.estimateMessagesTokens(this.messages);
      const compacted = review ? this.messages : this.contextEngine.compact(this.messages, {
        synthesizedFindings,
        toolOverhead: toolTokens,
        activeGoal: userInput
      });
      if (compacted !== this.messages) {
        this.messages = compacted;
      }
      // If compaction folded earlier file views out of context, the model legitimately has to re-read them.
      // Don't count those re-reads as "obsession"/inspection streaks, otherwise the action gate withdraws
      // view_file (leaving only edit tools) and the model can never recover the contents it just lost.
      const justCompacted = this.contextEngine.getStats().compactionRuns > compactionRunsBefore;
      if (justCompacted) {
        const tokensAfterCompaction = this.contextEngine.estimateMessagesTokens(this.messages);
        const compactionEvent = this.contextEngine.recordCompactionEvent({
          turn: stepCount,
          beforeTokens: tokensBeforeCompaction,
          afterTokens: tokensAfterCompaction
        });
        this.onCompactedCallback?.(compactionEvent);
        progress.fileReadTurns.clear();
        progress.singleFileObsession = false;
        progress.obsessedFilePath = '';
        readStepCount = 0;
        progress.recentToolSignatures = [];
        this.smallModelHistory = [];
      }

      // AUTONOMOUS ACTION GATE & POST-VERIFICATION TOOL RESTRICTION:
      // 1. If code was modified and verification has already PASSED with 0 errors,
      //    strictly withdraw passive inspection tools (view_file, search_code, list_dir, etc.)
      //    so the model has no choice but to provide its final response!
      // 2. If the model is obsessively reading the same file repeatedly (2+ reads),
      //    or has reached a high exploration ceiling (8+ reads) without making edits,
      //    temporarily withdraw passive reads and shell commands so only edit_file/write_file can count as progress.
      const lastVerifPassed = hasModifiedCode && this.contextEngine.getTaskState().lastVerification?.status === 'passed';
      const shouldForceMutationTools = this.executionProfile.forceMutationAfterReads &&
        taskRequestsModification &&
        !lastVerifPassed &&
        (Boolean(progress.singleFileObsession) || readStepCount >= this.executionProfile.maxExplorationReads);

      if (lastVerifPassed) {
        // A passed verification belongs to the current file contents. Expose no tools:
        // post-verification edits or shell commands would invalidate the result.
        activeTools = [];
      } else if (shouldForceMutationTools) {
        activeTools = activeTools.filter(t => t.name === 'edit_file' || t.name === 'write_file');
      }

      this.renderer.startSpinner(`thinking (${this.context.model})...`);

      let rawResponse: any;
      let rawError: any;
      let streamedTokens = 0;
      const modelCaps = getModelCapabilities(this.provider);
      // Local llama.cpp can take more than two minutes to stream a full response.
      const requestTimeoutMs = this.context.provider === 'llamacpp' && profileTimeoutMs > 0
        ? profileTimeoutMs
        : Math.min(profileTimeoutMs || 120000, 120000);
      const chatOpts: import('../providers/types.js').ChatOptions = {
        signal: effectiveSignal,
        timeoutMs: requestTimeoutMs,
        ...(this.context.onReasoning ? { onReasoning: this.context.onReasoning } : {})
      };
      if (this.context.maxOutputTokens) {
        chatOpts.maxTokens = this.context.maxOutputTokens;
      }
      if (review) chatOpts.maxTokens = Math.min(chatOpts.maxTokens ?? 256, assessingReview ? 128 : 256);
      if (assessingReview) chatOpts.toolChoice = 'none';
      if (lastVerifPassed || toolsDisabled) chatOpts.toolChoice = 'none';

      // Explicit thinkingLevel always overrides the profile default (including 'off' and 'max').
      const explicitLevel = this.context.thinkingLevel;
      if (disableThinkingForNextCall) {
        disableThinkingForNextCall = false;
        chatOpts.thinking = { type: 'disabled', budget_tokens: 0, effort: 'none' };
      } else if (explicitLevel === 'off') {
        chatOpts.thinking = { type: 'disabled', budget_tokens: 0, effort: 'none' };
      } else if (explicitLevel) {
        const levelBudgets: Record<string, number> = {
          minimal: 256,
          low: 512,
          medium: 1024,
          high: 4096,
          xhigh: 8192,
          on: this.context.reasoningBudget || 2048
        };
        const budget = explicitLevel === 'max' ? -1 : (levelBudgets[explicitLevel] ?? 1024);
        chatOpts.thinking = {
          type: 'enabled',
          ...(explicitLevel !== 'on' ? { effort: explicitLevel } : {}),
          ...(budget > 0 ? { budget_tokens: budget } : {})
        };
      } else if (this.executionProfile.enableThinking && modelCaps.supportsThinking) {
        chatOpts.thinking = { type: 'enabled', budget_tokens: this.context.reasoningBudget || 2048 };
      }

      if (progress.consecutiveCycleDetections > 0 || this.stagnationDetector.getRecoveryAttempts() > 0) {
        chatOpts.temperature = 0.25;
        chatOpts.repeatPenalty = 1.05;
        chatOpts.frequencyPenalty = 0.1;
        chatOpts.presencePenalty = 0.05;
      }

      // Pre-flight spending control: evaluate conservative projected request cost BEFORE dispatching
      const reviewBudget = Math.max(128, Math.min(maxTokens, 4096) - toolTokens - 768);
      const outgoingMessages = review
        ? review.messages(this.messages[0]?.content ?? '', reviewGoal, reviewBudget,
          messages => this.contextEngine.estimateMessagesTokens(messages))
        : [...this.prepareMessagesForProvider(compacted)];
      if (argumentCorrection && !review) {
        outgoingMessages.push({ role: 'user', content: argumentCorrection });
        argumentCorrection = undefined;
      }
      // Post-Compaction Handshake:
      // If compaction occurred in this turn, inject an imperative resumption directive
      // to keep open-weights models strictly in tool-calling mode.
      if (justCompacted && !toolsDisabled) {
        outgoingMessages.push({
          role: 'user',
          content: `[RESUMPTION DIRECTIVE] Context was just compacted to preserve budget. You have pending milestones in the checkpoint above. You MUST immediately invoke the next tool call to proceed with execution. Do NOT output conversational status updates or explanations without a tool call.`
        });
      }
      const estPromptTokens = this.contextEngine.estimateMessagesTokens(outgoingMessages);
      if (review && estPromptTokens > reviewBudget) {
        reviewFailure = 'the prompt exceeded the review context budget';
        break;
      }
      let requestedOutputTokens = chatOpts.maxTokens || modelCaps.defaultOutputTokens || 4096;
      let preflightCost = estimatePreflightCost(
        estPromptTokens,
        requestedOutputTokens,
        turnCost,
        this.context.model,
        this.context.provider,
        this.executionProfile.costPolicy.maxCostPerTurn
      );

      // Reduce output allowance when prospective request would exceed budget (Requirement B.3)
      if (preflightCost.isKnown && preflightCost.isExceeded) {
        if (preflightCost.canReduceOutputAllowance && preflightCost.maxAllowableOutputTokens) {
          const originalTokens = requestedOutputTokens;
          chatOpts.maxTokens = preflightCost.maxAllowableOutputTokens;
          this.renderer.printWarning(
            `[Cost Control] Reduced output allowance from ${originalTokens} to ${chatOpts.maxTokens} tokens to fit within turn budget ($${this.executionProfile.costPolicy.maxCostPerTurn?.toFixed(2)}).`
          );
          preflightCost = estimatePreflightCost(
            estPromptTokens,
            chatOpts.maxTokens,
            turnCost,
            this.context.model,
            this.context.provider,
            this.executionProfile.costPolicy.maxCostPerTurn
          );
        }
      }

      await this.journal.recordEvent('model_request_started', {
        turn: stepCount,
        messageCount: outgoingMessages.length,
        estimatedPromptTokens: estPromptTokens,
        bufferedPromptTokens: preflightCost.bufferedPromptTokens,
        projectedCost: preflightCost.projectedTurnCost
      });

      // Stop before sending a request that cannot fit within configured budget (Requirements B.3 & B.4)
      if (preflightCost.isKnown && preflightCost.isExceeded) {
        let overrideApproved = false;
        if (this.context.interactive !== false && this.toolDispatcher) {
          overrideApproved = await this.toolDispatcher.requestApproval(
            'budget_limit',
            { projectedCost: preflightCost.projectedTurnCost, maxCostPerTurn: this.executionProfile.costPolicy.maxCostPerTurn },
            `Projected turn cost ($${preflightCost.projectedTurnCost?.toFixed(4)}) exceeds configured turn limit ($${this.executionProfile.costPolicy.maxCostPerTurn?.toFixed(2)}). Authorize request?`
          );
        }

        if (!overrideApproved) {
          this.renderer.printError(`[Pre-Flight Spending Block]: ${preflightCost.reason}`);
          this.messages.push({
            role: 'assistant',
            content: `[EXECUTION BLOCKED: PRE-FLIGHT COST LIMIT] ${preflightCost.reason}`
          });
          await this.journal.recordEvent('task_failed', {
            error: `Pre-flight cost limit exceeded: ${preflightCost.reason}`,
            consecutiveFailures: 1
          });
          break;
        }
      }

      try {
        rawResponse = await this.provider.chat(
          outgoingMessages,
          activeTools,
          (token) => {
            this.context.onToken?.(token);
            streamedTokens++;
            if (streamedTokens === 1) {
              this.renderer.startSpinner(`generating (${this.context.model})...`);
            } else if (streamedTokens % 15 === 0) {
              this.renderer.startSpinner(`generating (${this.context.model} · ${streamedTokens} tokens)...`);
            }
          },
          chatOpts
        );
      } catch (err: any) {
        rawError = err;
      } finally {
        // Guarantee spinner is ALWAYS stopped upon completion of model invocation
        this.renderer.stopSpinner();
      }

      this.stats.modelCalls++;

      // Normalize generation outcome
      const outcome = this.normalizeResponse(rawResponse, rawError);
      const proposedToolCallsCount = outcome.toolCalls?.length || 0;
      if (toolsDisabled && outcome.type === 'TOOL_CALLS') {
        // A provider may propose a tool even with tool_choice set to none.
        outcome.toolCalls = undefined;
        outcome.rawContent = outcome.cleanedText;
        outcome.type = outcome.cleanedText ? 'TEXT_FINAL' : 'EMPTY_RESPONSE';
      }

      // Reconcile estimates against actual reported usage after each request (Requirement B.6)
      const reconciled = reconcileUsageCost(
        preflightCost,
        outcome.usage,
        turnCost,
        this.context.model,
        this.context.provider
      );

      await this.journal.recordEvent('model_response_received', {
        turn: stepCount,
        stopReason: outcome.stopReason,
        usage: outcome.usage ? {
          promptTokens: outcome.usage.promptTokens,
          completionTokens: outcome.usage.completionTokens,
          totalTokens: outcome.usage.totalTokens
        } : undefined,
        reconciledCost: reconciled.actualCost,
        costVariance: reconciled.variance,
        proposedToolCallsCount,
        hasTextContent: Boolean(outcome.cleanedText),
        ...(outcome.reasoningContent ? { hasReasoningContent: true } : {})
      });

      // Accumulate usage telemetry and enforce CostPolicy
      if (outcome.usage) {
        this.stats.turns++;
        this.stats.totalTokens += outcome.usage.totalTokens;
        this.stats.promptTokens += outcome.usage.promptTokens;
        this.stats.completionTokens += outcome.usage.completionTokens;
        this.stats.totalDurationMs += outcome.usage.durationMs;

        // Capture real KV/prompt cache stats & per-turn category breakdown
        const rawCached =
          (outcome.usage as any).cachedTokens ??
          (outcome.usage as any).promptTokensDetails?.cachedTokens ??
          rawResponse?.timings?.cache_n;
        const turnBreakdown = this.contextEngine.getBudgetBreakdown(this.messages, activeTools);
        this.contextEngine.recordTurnSnapshot({
          turn: this.stats.turns,
          totalTokens: turnBreakdown.usedTokens,
          byCategory: turnBreakdown.sessionTokens,
          cachedTokens: typeof rawCached === 'number' && Number.isFinite(rawCached) ? rawCached : undefined,
          promptTokens: outcome.usage.promptTokens
        });

        this.context.onUsage?.(outcome.usage);

        if (reconciled.isKnown) {
          turnCost = reconciled.reconciledTurnCost;
          if (this.executionProfile.costPolicy.alertOnCostThreshold && turnCost >= 0.5) {
            this.renderer.printWarning(`[Cost Alert] Turn cost reached $${turnCost.toFixed(4)}.`);
          }
          if (this.executionProfile.costPolicy.requireConfirmationAboveCost && turnCost >= this.executionProfile.costPolicy.requireConfirmationAboveCost) {
            if (this.context.interactive !== false && this.toolDispatcher) {
              const approved = await this.toolDispatcher.requestApproval('cost_limit', { turnCost }, `Estimated turn cost $${turnCost.toFixed(4)} exceeds confirmation threshold ($${this.executionProfile.costPolicy.requireConfirmationAboveCost})`);
              if (!approved) {
                this.renderer.printWarning(`Turn execution halted: Cost confirmation declined by user ($${turnCost.toFixed(4)}).`);
                break;
              }
            }
          }
          if (this.executionProfile.costPolicy.maxCostPerTurn && turnCost >= this.executionProfile.costPolicy.maxCostPerTurn) {
            this.renderer.printError(`[Cost Exceeded] Turn cost $${turnCost.toFixed(4)} exceeded maximum allowed cost per turn ($${this.executionProfile.costPolicy.maxCostPerTurn}). Halting turn.`);
            this.messages.push({
              role: 'assistant',
              content: `[EXECUTION HALTED: COST CEILING] The turn exceeded the maximum cost budget of $${this.executionProfile.costPolicy.maxCostPerTurn.toFixed(2)} ($${turnCost.toFixed(4)} spent).`
            });
            break;
          }
        }
      }

      // STATE MACHINE ROUTING

      // Outcome A: Provider Error
      if (rawError instanceof InvalidToolArguments && !retriedArguments && !effectiveSignal.aborted && stepCount < safetyCeiling) {
        retriedArguments = true;
        this.stats.retries++;
        this.renderer.printWarning('Invalid tool call. Retrying once without executing it.');
        argumentCorrection = toolsDisabled
          ? 'Answer directly in text without making a tool call.'
          : rawError.message + ' No tool ran. Retry using the available tools or answer directly.';
        continue;
      }
      if (outcome.type === 'PROVIDER_ERROR_RETRYABLE' || outcome.type === 'PROVIDER_ERROR_FATAL') {
        if (review) {
          reviewFailure = outcome.errorMessage || 'the model request failed';
          break;
        }
        if (outcome.type === 'PROVIDER_ERROR_RETRYABLE' && progress.consecutiveNoProgressCount < 3) {
          progress.consecutiveNoProgressCount++;
          this.stats.retries++;
          const backoffMs = Math.min(6000, 1500 * Math.pow(2, progress.consecutiveNoProgressCount - 1));
          this.renderer.printWarning(`Model connection interrupted (${outcome.errorMessage}). Retrying in ${(backoffMs / 1000).toFixed(1)}s (${progress.consecutiveNoProgressCount}/3)...`);
          await new Promise(r => setTimeout(r, backoffMs));
          continue;
        } else {
          this.renderer.printError(`Model request failed: ${outcome.errorMessage}`);
          break;
        }
      }

      if (review && assessingReview && outcome.type === 'EMPTY_RESPONSE') {
        review.recordAssessmentText('', false);
        continue;
      }

      // Outcome B: Empty / Quiet Generation Recovery (Authoritative RecoveryController)
      if (outcome.type === 'EMPTY_RESPONSE') {
        this.stats.emptyGenerations++;
        const lastToolMsg = [...this.messages].reverse().find(m => m.role === 'tool');
        const lastOutcomeText = typeof lastToolMsg?.content === 'string' ? lastToolMsg.content : undefined;
        const action = this.recoveryController.handleEmptyResponse(userInput, lastOutcomeText);

        if (action.type === 'warn') {
          this.stats.recoveries++;
          const hitOutputLimit =
            outcome.stopReason === 'length' &&
            ((outcome.usage?.completionTokens || 0) > 0 || Boolean(outcome.reasoningContent));
          if (hitOutputLimit) {
            if (outcome.reasoningContent) {
              disableThinkingForNextCall = true;
            }
            this.renderer.printWarning(
              outcome.reasoningContent
                ? 'Model used its output token budget on reasoning before answering. Requesting a concise reply...'
                : 'Model hit the output token limit before emitting a reply or tool call. Requesting a concise reply...'
            );
            this.messages.push({
              role: 'user',
              content:
                `[OUTPUT LIMIT REACHED]\n` +
                `Your previous turn consumed ${outcome.usage?.completionTokens || 'all'} output tokens` +
                `${outcome.reasoningContent ? ' on internal reasoning' : ''} without returning a final answer or tool call. ` +
                (toolsDisabled
                  ? 'Respond concisely in text without tools or extended reasoning.'
                  : 'Respond concisely right now with your answer or next tool call—do not restart extended reasoning.')
            });
          } else {
            this.renderer.printWarning(
              action.message || 'Model generated an empty response without tool calls. Issuing bounded continuation directive...'
            );
            this.messages.push({
              role: 'user',
              content: toolsDisabled
                ? 'Answer directly in text without making a tool call.'
                : action.directive || `[CONTINUATION INSTRUCTION]\nPlease proceed with the next tool call.`
            });
          }
          continue;
        } else {
          this.renderer.printError(action.message || 'Model returned empty responses repeatedly without progressing. Terminating turn cleanly.');
          break;
        }
      }

      // Reset empty response / transient-error counters on productive generation
      this.recoveryController.resetEmptyResponseCount();
      progress.consecutiveEmptyResponses = 0;
      progress.consecutiveNoProgressCount = 0;

      // Print assistant textual thoughts if available
      if (outcome.cleanedText && !review) {
        this.renderer.printAssistantMessage(outcome.cleanedText);
      }

      if (review && assessingReview) {
        const note = outcome.cleanedText || outcome.rawContent || '';
        review.recordAssessmentText(note, outcome.stopReason === 'length');
        continue;
      }

      // Outcome C: Text Only (No Tool Calls Requested)
      if (outcome.type === 'TEXT_FINAL' || !outcome.toolCalls || outcome.toolCalls.length === 0) {
        const cleanedText = outcome.cleanedText || outcome.rawContent || '';
        const canNudgeTools = activeTools.length > 0 && outcome.stopReason !== 'length';

        if (
          !review && canNudgeTools &&
          isToolActionPreamble(cleanedText) &&
          (progress.consecutiveFluffCount || 0) < 2
        ) {
          progress.consecutiveFluffCount = (progress.consecutiveFluffCount || 0) + 1;
          this.renderer.printWarning('Model promised action but emitted no tool calls. Intercepting Intent-Action gap...');
          this.messages.push({
            role: 'assistant',
            content: outcome.rawContent || ''
          });
          this.messages.push({
            role: 'user',
            content: '[ACTION REQUIRED] You stated an intention to act without calling a tool. If the user’s task requires that workspace action, invoke an available tool now. Otherwise give the requested answer directly.'
          });
          continue;
        }

        // Anti-Procrastination Nudge: If user requested code modification on a local model, but model only returned text without edits
        if (canNudgeTools && !isCloud && taskRequestsModification && !hasModifiedCode && readStepCount >= 1 && !progress.actionNudgeGiven) {
          progress.actionNudgeGiven = true;
          this.renderer.printWarning('Model described modifications without invoking edit tools. Nudging to apply changes...');
          this.messages.push({
            role: 'assistant',
            content: outcome.rawContent || ''
          });
          this.messages.push({
            role: 'user',
            content: `[ACTION DIRECTIVE] Do not just describe the plan or findings. Please execute 'edit_file' or 'write_file' now to apply these concrete changes to the codebase.`
          });
          continue;
        }

        if (review) this.renderer.printAssistantMessage(review.report());

        // Push assistant turn message ONCE before entering repair / verification branches
        this.messages.push({
          role: 'assistant',
          content: review?.report() ?? outcome.rawContent ?? ''
        });

        // Autonomous Verification & Self-Repair Gate
        if (hasModifiedCode && this.repairCoordinator.getRepairAttempts() < maxRepairAttempts) {
          this.renderer.startSpinner('Running automated verification & health check...');
          this.stats.verificationRuns++;
          const repairResult = await this.repairCoordinator.runVerificationAndDiagnosis(
            userInput,
            stepCount,
            this.messages,
            this.context,
            this.provider,
            this.journal
          );
          this.renderer.stopSpinner();

          if (repairResult.vResult) {
            this.contextEngine.recordVerificationResult(
              repairResult.passed,
              repairResult.vResult.command || 'verify',
              repairResult.vResult.errorOutput,
              repairResult.vResult.status
            );
          }

          if (repairResult.status === 'passed') {
            if (repairResult.vResult?.command) {
              this.renderer.printSuccess(`Verification passed: \`${repairResult.vResult.command}\` exited with 0 errors.`);
              await this.recordVerifiedCommandMemory(repairResult.vResult.command);
            }
          } else if (repairResult.status === 'inconclusive') {
            if (repairResult.vResult?.command) {
              this.renderer.printWarning(`Verification inconclusive for \`${repairResult.vResult.command}\`: ${repairResult.vResult.reason || 'Execution timed out'}`);
            }
          } else if (repairResult.status === 'stagnation_halt') {
            this.stats.progressLoopsDetected++;
            this.stats.recoveries++;
            this.renderer.printWarning(
              `Terminating: test failure stagnation limit exceeded. Halting cleanly with evidence.`
            );
            this.messages.push({
              role: 'user',
              content: `[VERIFICATION STAGNATION TERMINATION]\n${repairResult.reason || 'Verification failure stagnation limit exceeded.'}\nUnresolved blocker: ${repairResult.vResult?.errorOutput?.slice(0, 500)}`
            });
            break;
          } else if (repairResult.status === 'architect_escalated') {
            this.stats.progressLoopsDetected++;
            const archModel = this.context.architectModel || this.context.model;
            this.renderer.printWarning(`escalating to architect mode (${archModel}) for diagnosis...`);
            console.log(`\n  ${theme.strong('architect directive:')}\n  ${theme.muted(repairResult.architectDiagnosis || '')}\n`);
            this.messages.push({
              role: 'user',
              content: repairResult.feedbackDirective || '[ARCHITECT REPAIR DIRECTIVE]'
            });
            continue;
          } else if (repairResult.status === 'repair_feedback') {
            this.renderer.printWarning(
              `self-repair [attempt ${this.repairCoordinator.getRepairAttempts()}/${maxRepairAttempts}]: \`${repairResult.vResult?.command}\` failed. feeding error trace to model...`
            );
            this.messages.push({
              role: 'user',
              content: repairResult.feedbackDirective || '[VERIFICATION FAILED]'
            });
            continue;
          }
        }

        if (review) reviewCompleted = Boolean(cleanedText.trim());

        // Clean completion
        const estTokens = this.contextEngine.estimateMessagesTokens(this.messages);
        const maxTokens = this.contextEngine.getMaxTokens();
        this.renderer.printTelemetry(outcome.usage, {
          usedTokens: estTokens,
          maxTokens: maxTokens
        });

        // Save session memory for instant recall next time
        const checkpointSummary = this.contextEngine.getLatestCheckpoint();
        await this.sessionMemory.saveSession({
          model: this.context.model,
          messages: this.messages,
          lastDecisions: this.contextEngine.getTaskState().decisions,
          recentFiles: this.contextEngine.getTaskState().relevantFiles,
          summary: outcome.rawContent,
          checkpoint: checkpointSummary
        });

        await this.journal.recordEvent('task_completed', {
          finalStatus: 'success',
          totalTurns: stepCount,
          totalToolCalls: this.stats.toolCalls,
          summary: outcome.rawContent
        });
        await this.journal.createSnapshot({
          pendingObjectives: this.contextEngine.getTaskState().pendingObjectives,
          completedObjectives: this.contextEngine.getTaskState().completedObjectives,
          decisions: this.contextEngine.getTaskState().decisions,
          checkpoint: checkpointSummary
        });
        break;
      }

      // Outcome D: Tool Calls
      const toolCalls = outcome.toolCalls;
      progress.consecutiveFluffCount = 0;

      // Persist model's tool-call proposals BEFORE performing side effects (Phase 2 requirement)
      for (const call of toolCalls) {
        await this.journal.recordEvent('tool_call_proposed', {
          toolCallId: call.id || `call_${Date.now()}`,
          toolName: call.function.name,
          arguments: call.function.arguments || {}
        }, call.id);
      }

      // Add assistant's action to message history
      this.messages.push({
        role: 'assistant',
        content: outcome.cleanedText || '',
        tool_calls: toolCalls
      });

      // Progress Guard 1: Authoritative cycle and stagnation evaluation via RecoveryController
      const recoveryAction = review ? { type: "continue" as const } : this.recoveryController.evaluateToolCalls(toolCalls, userInput);

      if (recoveryAction.type === 'halt') {
        this.stats.progressLoopsDetected++;
        this.renderer.printWarning(
          recoveryAction.message || 'Model entered persistent stagnation. Halting execution cleanly.'
        );
        this.messages.push({
          role: 'assistant',
          content: recoveryAction.directive || `[STAGNATION TERMINATION REPORT]\nReason: Model entered persistent stagnation.`
        });
        break;
      } else if (recoveryAction.type === 'block_repetition') {
        this.stats.progressLoopsDetected++;
        this.stats.recoveries++;
        this.renderer.printWarning(
          recoveryAction.message || 'Repeated execution cycle detected. Blocking repeated tool actions and enforcing alternative action.'
        );
        for (const call of toolCalls) {
          this.messages.push({
            role: 'tool',
            name: call.function.name,
            tool_call_id: call.id,
            content: recoveryAction.directive || '[EXECUTION BLOCKED - CYCLE DETECTED] This tool call was BLOCKED.'
          });
        }
        continue;
      } else if (recoveryAction.type === 'warn') {
        this.stats.progressLoopsDetected++;
        this.stats.recoveries++;
        this.renderer.printWarning(
          recoveryAction.message || 'Detected repetitive tool execution loop. Intervening with recovery directive...'
        );
        for (const call of toolCalls) {
          this.messages.push({
            role: 'tool',
            name: call.function.name,
            tool_call_id: call.id,
            content: recoveryAction.directive || '[PROGRESS GUARD WARNING] Please avoid repeating this tool action.'
          });
        }
        continue;
      }

      // Progress Guard 0: Small-model pre-dispatch check (duplicate reads, repetition loops, placeholder paths)
      let dispatchCalls = toolCalls;
      if (review) {
        review.beginBatch();
        dispatchCalls = toolCalls.filter(call => {
          const message = review.prepare(call.function.name, call.function.arguments || {});
          if (!message) return true;
          review.observe(message, true);
          this.messages.push({ role: 'tool', name: call.function.name, tool_call_id: call.id, content: message });
          return false;
        });
        if (dispatchCalls.length === 0) continue;
      } else if (compactModel(this.context)) {
        const knownPaths = collectKnownPaths(
          this.messages,
          this.contextEngine.getTaskState().relevantFiles,
          this.context.cwd
        );
        const allowedCalls: typeof toolCalls = [];
        const blockedResponses: ChatMessage[] = [];
        for (const call of toolCalls) {
          const inspection = inspectSmallModelToolCall({
            history: this.smallModelHistory,
            toolName: call.function.name,
            args: (call.function.arguments || {}) as Record<string, unknown>,
            knownPaths,
            cwd: this.context.cwd
          });
          if (inspection.action === 'block') {
            this.stats.progressLoopsDetected++;
            this.stats.recoveries++;
            this.stats.failedToolCalls++;
            const msg = `[SMALL-MODEL GUARD BLOCKED] ${inspection.message || 'Repeated or invalid tool call blocked.'} Choose a different action or answer directly.`;
            this.renderer.printWarning(`Blocked ${call.function.name}: ${inspection.message || 'guard triggered'}`);
            blockedResponses.push({
              role: 'tool',
              name: call.function.name,
              tool_call_id: call.id,
              content: msg
            });
          } else {
            allowedCalls.push(call);
          }
        }
        if (blockedResponses.length > 0) {
          for (const resp of blockedResponses) {
            this.messages.push(resp);
          }
          if (allowedCalls.length === 0) {
            consecutiveGuardBlocks++;
            if (consecutiveGuardBlocks >= 3) {
              const haltMsg = '[SMALL-MODEL GUARD HALT] Stopped after repeated blocked tool calls (duplicate reads, loop, or placeholder path). Review the latest observations before retrying.';
              this.renderer.printWarning(haltMsg);
              this.messages.push({ role: 'assistant', content: haltMsg });
              break;
            }
            continue;
          }
          consecutiveGuardBlocks = 0;
          dispatchCalls = allowedCalls;
        } else {
          consecutiveGuardBlocks = 0;
        }
      }

      // Delegate tool batch execution to TurnExecutor
      const batchOutcome = await this.turnExecutor.executeTurnBatch(dispatchCalls, this.context, {
        profile: this.executionProfile,
        progress,
        stepCount,
        userInput,
        hasModifiedCode,
        readStepCount,
        safetyCeiling,
        signal: effectiveSignal,
        usage: outcome.usage,
        stopReason: outcome.stopReason,
        checkpointManager: this.checkpointManager,
        renderer: this.renderer,
        stagnationDetector: this.stagnationDetector,
        recoveryController: this.recoveryController,
        contextEngine: this.contextEngine
      });

      for (const res of batchOutcome.results) {
        review?.observe(res.output, res.isError);
        this.smallModelHistory.push({
          name: res.toolName,
          args: (res.arguments || {}) as Record<string, unknown>,
          result: res.output,
          isError: res.isError
        });
        if (res.toolName === 'run_command' && !res.isError && typeof res.arguments?.command === 'string') {
          await this.recordVerifiedCommandMemory(res.arguments.command);
        }
      }

      hasModifiedCode = batchOutcome.hasModifiedCode;
      readStepCount = batchOutcome.readStepCount;
      safetyCeiling = batchOutcome.safetyCeiling;
      this.stats.toolCalls += batchOutcome.toolCallsCount;
      this.stats.successfulToolCalls += batchOutcome.successfulToolCalls;
      this.stats.failedToolCalls += batchOutcome.failedToolCalls;

      for (const msg of batchOutcome.toolMessages) {
        this.messages.push(msg);
      }

      if (batchOutcome.shouldTerminateTurn) {
        break;
      }
    }

    const lastMessage = this.messages[this.messages.length - 1];
    endedWithFinalAssistantText = Boolean(lastMessage?.role === 'assistant' && !lastMessage.tool_calls);
    if (stepCount >= safetyCeiling && !endedWithFinalAssistantText) {
      const stopReport = `[EXECUTION STOPPED: STEP CEILING] Locode reached its ${safetyCeiling}-step safety ceiling without producing a normal completion. Further tool execution was halted to prevent a runaway loop. Review the latest tool results and unresolved task state before retrying.`;
      this.renderer.printWarning(`Safety ceiling reached (${safetyCeiling} steps) to prevent runaway execution.`);
      this.renderer.printAssistantMessage(stopReport);
      this.messages.push({ role: 'assistant', content: stopReport });
    }
  } finally {
    if (review && !reviewCompleted) {
      const reason = taskAbortController.signal.aborted ? 'the task reached its time limit'
        : effectiveSignal.aborted ? 'the task was cancelled' : reviewFailure;
      const partial = review.report(reason);
      this.renderer.printAssistantMessage(partial);
      this.messages.push({ role: 'assistant', content: partial });
    }
    this.currentWatchdog = undefined;
    if (taskTimeoutTimer) clearTimeout(taskTimeoutTimer);
    if (this.journal.getSnapshot().taskState === 'running') {
      const isInterrupted = effectiveSignal?.aborted || (review && !reviewCompleted) ||
        (stepCount >= safetyCeiling && !endedWithFinalAssistantText);
      if (isInterrupted) {
        await this.journal.recordEvent('task_interrupted', {
          reason: effectiveSignal?.aborted ? 'Aborted by signal' : review ? reviewFailure : 'Safety ceiling reached',
          lastSequence: this.journal.getSnapshot().lastSeq,
          interruptedToolCalls: []
        }).catch(() => {});
      }
    }
  }
}
}
