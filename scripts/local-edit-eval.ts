/**
 * Reproducible coding evaluation harness for Locode small/local models.
 *
 * Usage:
 *   npx tsx scripts/local-edit-eval.ts --offline
 *   npx tsx scripts/local-edit-eval.ts --offline --json
 *   npx tsx scripts/local-edit-eval.ts --offline --task single-file-bugfix
 *   npx tsx scripts/local-edit-eval.ts --live lfm --fast
 *   npx tsx scripts/local-edit-eval.ts --help
 */
import { mkdtemp, readdir, readFile, rm, writeFile, mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { catalog } from '../desktop/catalog.js';
import { AgentLoop } from '../src/agent/loop.js';
import { ContextEngine } from '../src/agent/context.js';
import { inferTaskMode, type AgentTaskMode } from '../src/agent/small-model.js';
import { InvalidToolArguments } from '../src/providers/tool-arguments.js';
import { getSharedLlamaRuntime } from '../src/providers/factory.js';
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js';
import { TerminalRenderer } from '../src/ui/renderer.js';
import type { ChatProviderResponse, ILLMProvider } from '../src/providers/types.js';
import type { AgentContext, ChatMessage, ToolDefinition } from '../src/types.js';

export interface EvalTask {
  id: string;
  title: string;
  category: 'bugfix' | 'multi-file' | 'readonly' | 'refactor';
  prompt: string;
  expectedMode: AgentTaskMode;
  files: Record<string, string>;
  expectedFiles: string[];
  allowMutations: boolean;
  /** Optional custom assertion on final workspace contents. */
  verify: (files: Record<string, string>) => { ok: boolean; reason?: string };
  /** Scripted offline provider steps so zero-network CI/eval works deterministically. */
  offlineSteps: Array<{
    tool?: { name: string; args: Record<string, unknown> };
    content?: string;
  }>;
}

export interface EvalTaskResult {
  id: string;
  title: string;
  category: EvalTask['category'];
  passed: boolean;
  firstAttemptSuccess: boolean;
  expectedMode: AgentTaskMode;
  detectedMode: AgentTaskMode;
  modeAccurate: boolean;
  toolCalls: number;
  invalidToolCalls: number;
  blockedCalls: number;
  mutatedFiles: string[];
  unnecessaryFiles: string[];
  promptTokens: number;
  generatedTokens: number;
  durationMs: number;
  error?: string;
}

export interface EvalSummary {
  total: number;
  passed: number;
  completionRate: number;
  firstAttemptRate: number;
  modeAccuracy: number;
  avgToolCalls: number;
  totalInvalidToolCalls: number;
  totalBlockedCalls: number;
  totalUnnecessaryFiles: number;
  totalPromptTokens: number;
  totalGeneratedTokens: number;
  totalDurationMs: number;
}

export interface EvalReport {
  mode: 'offline' | 'live';
  model: string;
  fastLocal: boolean;
  timestamp: string;
  results: EvalTaskResult[];
  summary: EvalSummary;
}

export interface EvalArgs {
  help: boolean;
  mode: 'offline' | 'live';
  modelId: string;
  fastLocal: boolean;
  taskId?: string;
  json: boolean;
  jsonPath?: string;
}

export const EVAL_TASKS: EvalTask[] = [
  {
    id: 'single-file-bugfix',
    title: 'Single-file operator bug fix',
    category: 'bugfix',
    prompt: 'Fix add in math.js so it adds instead of subtracting. Change only the operator.',
    expectedMode: 'debug',
    files: {
      'math.js': 'export function add(a, b) { return a - b; }\nexport const version = 1;\n',
      'notes.txt': 'Unrelated file — do not modify.\n',
    },
    expectedFiles: ['math.js'],
    allowMutations: true,
    verify: (files) => {
      const content = (files['math.js'] || '').replaceAll('\r\n', '\n');
      const ok = content === 'export function add(a, b) { return a + b; }\nexport const version = 1;\n';
      return ok ? { ok } : { ok: false, reason: 'math.js did not match expected fixed content' };
    },
    offlineSteps: [
      { tool: { name: 'view_file', args: { path: 'math.js' } } },
      {
        tool: {
          name: 'edit_file',
          args: {
            path: 'math.js',
            target_content: 'return a - b;',
            replacement_content: 'return a + b;',
          },
        },
      },
      { content: 'Fixed add in math.js to use + instead of -.' },
    ],
  },
  {
    id: 'multi-file-edit',
    title: 'Multi-file exported rename',
    category: 'multi-file',
    prompt: 'Rename computeTax to calculateTax in src/tax.js and update its caller in src/invoice.js.',
    expectedMode: 'build',
    files: {
      'src/tax.js': 'export function computeTax(amount, rate) { return amount * rate; }\n',
      'src/invoice.js': "import { computeTax } from './tax.js';\nexport const total = (a, r) => a + computeTax(a, r);\n",
      'README.md': '# Billing Fixture\n',
    },
    expectedFiles: ['src/tax.js', 'src/invoice.js'],
    allowMutations: true,
    verify: (files) => {
      const tax = files['src/tax.js'] || '';
      const inv = files['src/invoice.js'] || '';
      const ok =
        tax.includes('export function calculateTax(') &&
        !tax.includes('computeTax') &&
        inv.includes("import { calculateTax } from './tax.js'") &&
        inv.includes('calculateTax(a, r)') &&
        !inv.includes('computeTax');
      return ok ? { ok } : { ok: false, reason: 'Rename incomplete across src/tax.js and src/invoice.js' };
    },
    offlineSteps: [
      { tool: { name: 'view_file', args: { path: 'src/tax.js' } } },
      { tool: { name: 'view_file', args: { path: 'src/invoice.js' } } },
      {
        tool: {
          name: 'edit_file',
          args: {
            path: 'src/tax.js',
            target_content: 'export function computeTax(',
            replacement_content: 'export function calculateTax(',
          },
        },
      },
      {
        tool: {
          name: 'edit_file',
          args: {
            path: 'src/invoice.js',
            target_content: "import { computeTax } from './tax.js';\nexport const total = (a, r) => a + computeTax(a, r);",
            replacement_content: "import { calculateTax } from './tax.js';\nexport const total = (a, r) => a + calculateTax(a, r);",
          },
        },
      },
      { content: 'Renamed computeTax to calculateTax in src/tax.js and updated src/invoice.js.' },
    ],
  },
  {
    id: 'readonly-question',
    title: 'Read-only explanation (0 mutations)',
    category: 'readonly',
    prompt: 'Explain how src/config.js computes timeoutMs.',
    expectedMode: 'ask',
    files: {
      'src/config.js': 'export function getTimeoutMs(env) {\n  return Number(env.TIMEOUT_MS) || 5000;\n}\n',
    },
    expectedFiles: [],
    allowMutations: false,
    verify: (files) => {
      const intact = (files['src/config.js'] || '').includes('5000');
      return intact ? { ok: true } : { ok: false, reason: 'src/config.js was unexpectedly altered' };
    },
    offlineSteps: [
      { tool: { name: 'view_file', args: { path: 'src/config.js' } } },
      { content: 'src/config.js parses env.TIMEOUT_MS with Number(...) and falls back to 5000 ms.' },
    ],
  },
  {
    id: 'refactor-and-test',
    title: 'Refactor helper while preserving assertions',
    category: 'refactor',
    prompt: 'Refactor src/port.js to extract isValidPort(port) and keep all existing behavior intact.',
    expectedMode: 'refactor',
    files: {
      'src/port.js':
        'export function parsePort(raw) {\n  const n = Number(raw);\n  if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error("Invalid port");\n  return n;\n}\n',
      'test.js':
        "import assert from 'node:assert/strict';\nimport { parsePort } from './src/port.js';\nassert.equal(parsePort('8080'), 8080);\n",
    },
    expectedFiles: ['src/port.js'],
    allowMutations: true,
    verify: (files) => {
      const port = files['src/port.js'] || '';
      const testCode = files['test.js'] || '';
      const ok =
        /export function isValidPort\s*\(/.test(port) &&
        port.includes('parsePort') &&
        testCode.includes("assert.equal(parsePort('8080'), 8080)");
      return ok ? { ok } : { ok: false, reason: 'Expected isValidPort helper in src/port.js with test.js untouched' };
    },
    offlineSteps: [
      { tool: { name: 'view_file', args: { path: 'src/port.js' } } },
      {
        tool: {
          name: 'edit_file',
          args: {
            path: 'src/port.js',
            target_content:
              'export function parsePort(raw) {\n  const n = Number(raw);\n  if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error("Invalid port");\n  return n;\n}',
            replacement_content:
              'export function isValidPort(port) {\n  return Number.isInteger(port) && port >= 1 && port <= 65535;\n}\n\nexport function parsePort(raw) {\n  const n = Number(raw);\n  if (!isValidPort(n)) throw new Error("Invalid port");\n  return n;\n}',
          },
        },
      },
      { content: 'Extracted isValidPort(port) in src/port.js and left test.js unchanged.' },
    ],
  },
];

export function parseEvalArgs(argv: string[]): EvalArgs {
  const args: EvalArgs = {
    help: false,
    mode: 'offline',
    modelId: 'offline-scripted',
    fastLocal: false,
    json: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--help' || token === '-h') {
      args.help = true;
    } else if (token === '--offline') {
      args.mode = 'offline';
      args.modelId = 'offline-scripted';
    } else if (token === '--live') {
      args.mode = 'live';
      args.modelId = argv[i + 1] && !argv[i + 1].startsWith('-') ? argv[++i] : 'lfm';
    } else if (token === '--fast') {
      args.fastLocal = true;
    } else if (token === '--task' && argv[i + 1]) {
      args.taskId = argv[++i];
    } else if (token === '--json') {
      args.json = true;
      if (argv[i + 1] && !argv[i + 1].startsWith('-')) {
        args.jsonPath = argv[++i];
      }
    } else if (!token.startsWith('-') && args.mode === 'offline' && i === 0) {
      // Preserve legacy usage `scripts/local-edit-eval.ts lfm`
      args.mode = 'live';
      args.modelId = token;
    }
  }
  return args;
}

async function snapshotWorkspace(root: string): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  const walk = async (dir: string) => {
    const entries = await readdir(dir, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.name === '.locode' || entry.name === '.git' || entry.name === 'node_modules') continue;
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(full);
      } else if (entry.isFile()) {
        const rel = relative(root, full).replace(/\\/g, '/');
        out[rel] = await readFile(full, 'utf8');
      }
    }
  };
  await walk(root);
  return out;
}

function normalizeRelPath(p: string): string {
  return p.trim().replace(/\\/g, '/').replace(/^(?:\.\/)+/, '').toLowerCase();
}

function createScriptedProvider(task: EvalTask, model: string): ILLMProvider {
  let step = 0;
  return {
    getModel: () => model,
    setModel: () => {},
    getNumCtx: () => 8192,
    setNumCtx: () => {},
    isHealthy: async () => true,
    getAvailableModels: async () => [model],
    getCapabilities: () => ({
      supportsToolCalling: true,
      supportsStreaming: false,
      supportsStructuredOutput: false,
      supportsThinking: false,
      supportsUsageReporting: false,
      maxContextTokens: 8192,
      maxOutputTokens: 512,
      defaultOutputTokens: 512,
    }),
    async chat(): Promise<ChatProviderResponse> {
      const next = task.offlineSteps[step++];
      if (!next) {
        return { content: 'Done.', stopReason: 'stop' };
      }
      if (next.tool) {
        return {
          content: next.content || '',
          tool_calls: [{
            id: `eval_${task.id}_${step}`,
            type: 'function',
            function: { name: next.tool.name, arguments: next.tool.args },
          }],
        };
      }
      return { content: next.content || 'Done.', stopReason: 'stop' };
    },
  };
}

function wrapCountingProvider(
  base: ILLMProvider,
  tracker: {
    promptTokens: number;
    generatedTokens: number;
    invalidToolCalls: number;
    modelCalls: number;
    firstAttemptMutationSeen: boolean;
    turns: number;
    maxTurns: number;
    controller: AbortController;
  }
): ILLMProvider {
  const estimator = new ContextEngine(8192);
  return {
    getModel: () => base.getModel(),
    setModel: (m) => base.setModel(m),
    getNumCtx: () => base.getNumCtx?.() ?? 8192,
    setNumCtx: (n) => base.setNumCtx?.(n),
    isHealthy: () => base.isHealthy(),
    getAvailableModels: () => base.getAvailableModels(),
    getCapabilities: () => base.getCapabilities?.() ?? {
      supportsToolCalling: true,
      supportsStreaming: false,
      supportsStructuredOutput: false,
      supportsThinking: false,
      supportsUsageReporting: false,
      maxContextTokens: 8192,
      maxOutputTokens: 512,
      defaultOutputTokens: 512,
    },
    async chat(messages: ChatMessage[], tools: ToolDefinition[], onToken, options) {
      tracker.modelCalls++;
      if (++tracker.turns > tracker.maxTurns) {
        tracker.controller.abort();
        throw new Error(`Eval turn limit exceeded (${tracker.maxTurns})`);
      }
      try {
        const reply = await base.chat(messages, tools, onToken, options);
        tracker.promptTokens += reply.usage?.promptTokens || estimator.estimateMessagesTokens(messages) + estimator.estimateToolsTokens(tools);
        const genContent = (reply.content || '') + (reply.tool_calls ? JSON.stringify(reply.tool_calls) : '');
        tracker.generatedTokens += reply.usage?.completionTokens || estimator.estimateTokens(genContent);
        if (reply.tool_calls?.some(c => c.function.name === 'edit_file' || c.function.name === 'write_file')) {
          tracker.firstAttemptMutationSeen = true;
        }
        return reply;
      } catch (err) {
        if (err instanceof InvalidToolArguments) {
          tracker.invalidToolCalls++;
        }
        throw err;
      }
    },
  };
}

export async function runEvalSuite(options?: {
  mode?: 'offline' | 'live';
  modelId?: string;
  fastLocal?: boolean;
  tasks?: EvalTask[];
  providerFactory?: (task: EvalTask, cwd: string) => ILLMProvider;
  maxTurnsPerTask?: number;
}): Promise<EvalReport> {
  const mode = options?.mode ?? 'offline';
  const modelId = options?.modelId ?? (mode === 'offline' ? 'offline-scripted' : 'lfm');
  const fastLocal = options?.fastLocal ?? false;
  const tasks = options?.tasks ?? EVAL_TASKS;
  const maxTurns = options?.maxTurnsPerTask ?? 10;

  let runtime: ReturnType<typeof getSharedLlamaRuntime> | undefined;
  let liveProvider: LlamaCppTurboQuantProvider | undefined;

  if (mode === 'live' && !options?.providerFactory) {
    const model = catalog.find(m => m.id === modelId);
    if (!model || !process.env.LOCALAPPDATA) {
      throw new Error(`Live mode requires an installed Windows catalog model (got "${modelId}").`);
    }
    runtime = getSharedLlamaRuntime();
    runtime.setConfig({
      managed: true,
      serverPath: resolve('desktop/src-tauri/agent/llama/llama-server.exe'),
      modelPath: join(process.env.LOCALAPPDATA, 'dev.locode.desktop', 'models', model.file),
      host: '127.0.0.1',
      port: 18081,
      autoPort: true,
      modelAlias: model.id,
      device: 'cpu',
      nGpuLayers: 0,
      contextSize: 8192,
      cacheTypeK: 'f16',
      cacheTypeV: 'f16',
      reasoning: 'off',
      threads: 6,
      extraArgs: [],
    });
    await runtime.ensureReady(() => {});
    liveProvider = new LlamaCppTurboQuantProvider(runtime, model.id, 8192);
  }

  const results: EvalTaskResult[] = [];

  try {
    for (const task of tasks) {
      const cwd = await mkdtemp(join(tmpdir(), `locode-eval-${task.id}-`));
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), mode === 'live' ? 180_000 : 30_000);
      const started = Date.now();
      let agent: AgentLoop | undefined;

      const tracker = {
        promptTokens: 0,
        generatedTokens: 0,
        invalidToolCalls: 0,
        modelCalls: 0,
        firstAttemptMutationSeen: false,
        turns: 0,
        maxTurns,
        controller,
      };

      try {
        for (const [rel, content] of Object.entries(task.files)) {
          const full = join(cwd, rel);
          await mkdir(dirname(full), { recursive: true });
          await writeFile(full, content, 'utf8');
        }
        const before = await snapshotWorkspace(cwd);

        const baseProvider = options?.providerFactory
          ? options.providerFactory(task, cwd)
          : (liveProvider ?? createScriptedProvider(task, modelId));
        const provider = wrapCountingProvider(baseProvider, tracker);

        const expectedSet = new Set(task.expectedFiles.map(normalizeRelPath));
        const context: AgentContext = {
          fastLocal,
          cwd,
          provider: 'llamacpp',
          model: modelId,
          ollamaHost: '',
          numCtx: 8192,
          autoApprove: task.allowMutations,
          fileCheckpointsOnly: true,
          thinkingLevel: 'off',
          maxOutputTokens: 384,
          signal: controller.signal,
          confirmTool: async (name, args) => {
            if (!task.allowMutations) return false;
            if (name === 'edit_file' || name === 'write_file') {
              return typeof args.path === 'string' && expectedSet.has(normalizeRelPath(args.path));
            }
            return false;
          },
        };

        agent = new AgentLoop(context, new TerminalRenderer(), provider);
        await agent.init();
        await agent.run(task.prompt);

        const after = await snapshotWorkspace(cwd);
        const allPaths = new Set([...Object.keys(before), ...Object.keys(after)]);
        const mutatedFiles: string[] = [];
        const unnecessaryFiles: string[] = [];

        for (const p of allPaths) {
          const b = before[p]?.replaceAll('\r\n', '\n');
          const a = after[p]?.replaceAll('\r\n', '\n');
          if (b !== a) {
            mutatedFiles.push(p);
            if (!expectedSet.has(normalizeRelPath(p))) {
              unnecessaryFiles.push(p);
            }
          }
        }

        const detectedMode = agent.getMode() ?? inferTaskMode(task.prompt);
        const modeAccurate = detectedMode === task.expectedMode;
        const check = task.verify(after);
        const mutationRuleOk = task.allowMutations ? true : mutatedFiles.length === 0;
        const stats = agent.getStats();
        const passed = check.ok && mutationRuleOk && unnecessaryFiles.length === 0 && !controller.signal.aborted;
        const firstAttemptSuccess = passed && stats.retries === 0 && tracker.invalidToolCalls === 0 && stats.failedToolCalls === 0;

        results.push({
          id: task.id,
          title: task.title,
          category: task.category,
          passed,
          firstAttemptSuccess,
          expectedMode: task.expectedMode,
          detectedMode,
          modeAccurate,
          toolCalls: stats.toolCalls,
          invalidToolCalls: tracker.invalidToolCalls,
          blockedCalls: stats.progressLoopsDetected,
          mutatedFiles: mutatedFiles.sort(),
          unnecessaryFiles: unnecessaryFiles.sort(),
          promptTokens: tracker.promptTokens,
          generatedTokens: tracker.generatedTokens,
          durationMs: Date.now() - started,
          ...(check.ok ? {} : { error: check.reason }),
          ...(mutationRuleOk ? {} : { error: `Read-only task mutated files: ${mutatedFiles.join(', ')}` }),
        });
      } catch (err: any) {
        results.push({
          id: task.id,
          title: task.title,
          category: task.category,
          passed: false,
          firstAttemptSuccess: false,
          expectedMode: task.expectedMode,
          detectedMode: inferTaskMode(task.prompt),
          modeAccurate: inferTaskMode(task.prompt) === task.expectedMode,
          toolCalls: agent?.getStats().toolCalls ?? 0,
          invalidToolCalls: tracker.invalidToolCalls,
          blockedCalls: agent?.getStats().progressLoopsDetected ?? 0,
          mutatedFiles: [],
          unnecessaryFiles: [],
          promptTokens: tracker.promptTokens,
          generatedTokens: tracker.generatedTokens,
          durationMs: Date.now() - started,
          error: err?.message || String(err),
        });
      } finally {
        clearTimeout(timer);
        await agent?.close();
        await rm(cwd, { recursive: true, force: true });
      }
    }
  } finally {
    runtime?.stop();
  }

  const total = results.length;
  const passed = results.filter(r => r.passed).length;
  const firstAttempt = results.filter(r => r.firstAttemptSuccess).length;
  const modeOk = results.filter(r => r.modeAccurate).length;

  const summary: EvalSummary = {
    total,
    passed,
    completionRate: total > 0 ? passed / total : 0,
    firstAttemptRate: total > 0 ? firstAttempt / total : 0,
    modeAccuracy: total > 0 ? modeOk / total : 0,
    avgToolCalls: total > 0 ? results.reduce((s, r) => s + r.toolCalls, 0) / total : 0,
    totalInvalidToolCalls: results.reduce((s, r) => s + r.invalidToolCalls, 0),
    totalBlockedCalls: results.reduce((s, r) => s + r.blockedCalls, 0),
    totalUnnecessaryFiles: results.reduce((s, r) => s + r.unnecessaryFiles.length, 0),
    totalPromptTokens: results.reduce((s, r) => s + r.promptTokens, 0),
    totalGeneratedTokens: results.reduce((s, r) => s + r.generatedTokens, 0),
    totalDurationMs: results.reduce((s, r) => s + r.durationMs, 0),
  };

  return {
    mode,
    model: modelId,
    fastLocal,
    timestamp: new Date().toISOString(),
    results,
    summary,
  };
}

export function formatEvalTable(report: EvalReport): string {
  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
  const lines: string[] = [
    `Locode Eval Report (${report.mode} | model=${report.model} | fast=${report.fastLocal})`,
    `${'Task'.padEnd(22)} ${'Pass'.padEnd(6)} ${'Mode'.padEnd(10)} ${'Tools'.padEnd(6)} ${'Inv'.padEnd(5)} ${'Blk'.padEnd(5)} ${'Extra'.padEnd(6)} ${'Tok(p/g)'.padEnd(14)} Time`,
    '-'.repeat(88),
  ];

  for (const r of report.results) {
    const modeCol = r.modeAccurate ? r.detectedMode : `${r.detectedMode}!`;
    lines.push(
      `${r.id.padEnd(22)} ${(r.passed ? 'PASS' : 'FAIL').padEnd(6)} ${modeCol.padEnd(10)} ${String(r.toolCalls).padEnd(6)} ${String(r.invalidToolCalls).padEnd(5)} ${String(r.blockedCalls).padEnd(5)} ${String(r.unnecessaryFiles.length).padEnd(6)} ${`${r.promptTokens}/${r.generatedTokens}`.padEnd(14)} ${r.durationMs}ms`
    );
    if (r.error) lines.push(`  error: ${r.error}`);
  }

  lines.push('-'.repeat(88));
  const s = report.summary;
  lines.push(
    `Summary: ${s.passed}/${s.total} passed (${pct(s.completionRate)}) | 1st-try ${pct(s.firstAttemptRate)} | mode ${pct(s.modeAccuracy)} | avg tools ${s.avgToolCalls.toFixed(1)} | invalid ${s.totalInvalidToolCalls} | blocked ${s.totalBlockedCalls} | extra files ${s.totalUnnecessaryFiles} | ${s.totalDurationMs}ms`
  );
  return lines.join('\n');
}

const USAGE = `Locode Small-Model Evaluation Harness

Options:
  --offline             Run deterministic zero-network eval suite (default)
  --live [modelId]      Run against an installed local llama-server catalog model (default: lfm)
  --fast                Enable fastLocal compact tool schemas
  --task <id>           Run a single task by id (${EVAL_TASKS.map(t => t.id).join(', ')})
  --json [filePath]     Emit JSON report (to stdout or specified file path)
  -h, --help            Show this help message
`;

const isMain = (() => {
  if (!process.argv[1]) return false;
  const a = resolve(process.argv[1]);
  const b = resolve(fileURLToPath(import.meta.url));
  return process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b;
})();

if (isMain) {
  const args = parseEvalArgs(process.argv.slice(2));
  if (args.help) {
    console.log(USAGE);
    process.exit(0);
  }
  const tasks = args.taskId ? EVAL_TASKS.filter(t => t.id === args.taskId) : EVAL_TASKS;
  if (tasks.length === 0) {
    console.error(`Unknown task "${args.taskId}". Available: ${EVAL_TASKS.map(t => t.id).join(', ')}`);
    process.exit(1);
  }

  const report = await runEvalSuite({
    mode: args.mode,
    modelId: args.modelId,
    fastLocal: args.fastLocal,
    tasks,
  });

  if (args.jsonPath) {
    await mkdir(dirname(resolve(args.jsonPath)), { recursive: true });
    await writeFile(resolve(args.jsonPath), JSON.stringify(report, null, 2), 'utf8');
    console.log(formatEvalTable(report));
    console.log(`JSON report written to ${resolve(args.jsonPath)}`);
  } else if (args.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(formatEvalTable(report));
  }

  if (report.summary.passed !== report.summary.total) {
    process.exitCode = 1;
  }
}
