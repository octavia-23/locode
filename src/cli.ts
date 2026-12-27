import path from 'node:path';
import fs from 'node:fs/promises';
import { Agent, setGlobalDispatcher } from 'undici';
import { Command } from 'commander';

// Remove Node.js default 300s fetch headers timeout for large-context local LLM prefill & generations
try {
  setGlobalDispatcher(
    new Agent({
      headersTimeout: 0,
      bodyTimeout: 0,
      connectTimeout: 60000,
      keepAliveTimeout: 300000,
      keepAliveMaxTimeout: 600000
    })
  );
} catch {}
import { readInteractivePrompt } from './ui/prompt.js';
import chalk from 'chalk';
import { theme } from './ui/theme.js';
import { AgentContext } from './types.js';
import { AgentLoop } from './agent/loop.js';
import { TerminalRenderer } from './ui/renderer.js';
import { handleSlashCommand } from './ui/commands.js';
import { HardwareDetector } from './hardware/detector.js';
import {
  DEFAULT_QWEN_MODEL_PATH,
  DEFAULT_QWEN_MODEL_ALIAS,
  INFERENCE_PROFILES,
  InferenceProfileName,
  resolveProfileForHardware
} from './runtime/profiles.js';
import { RuntimeDetector } from './runtime/detector.js';
import { getSharedLlamaRuntime, isCloudProvider, resolveProvider, getDefaultModelForProvider } from './providers/factory.js';
import {
  loadEnvironmentVariables,
  getApiKeyForProvider,
  promptAndSaveApiKey,
  saveApiKeyToGlobalEnv,
  getEnvKeyNameForProvider
} from './utils/config.js';
import { LOCODE_VERSION } from './version.js';

const program = new Command();

program
  .name('locode')
  .description('Local-First AI Developer CLI (Node.js & Local LLM)')
  .version(LOCODE_VERSION)
  .argument('[prompt...]', 'Initial coding instruction to execute')
  .option('-m, --model <name>', 'Model to use (or alias for local TurboQuant model)')
  .option('-p, --provider <type>', 'Provider: gemini | anthropic | apinex | openai | openrouter | groq | nim | nvidia | llamacpp | ollama | lmstudio | vllm')
  .option('-c, --ctx <number_or_size>', 'Context window size (e.g. 32k, 64k, 128k, 262k)')
  .option('--profile <name>', 'Inference profile: ultra-context | performance | large-context | balanced')
  .option('--model-path <path>', 'Absolute path to local .gguf model file')
  .option('--llama-server <path>', 'Path to llama-server.exe')
  .option('--port <number>', 'Port for local model server (default: 8081 or auto-selected)')
  .option('--no-auto-start', 'Disable automatic start of llama-server')
  .option('--api-base <url>', 'Base URL for OpenAI-compatible provider (e.g. http://localhost:1234/v1)')
  .option('--api-key <key>', 'API key for cloud or OpenAI-compatible provider')
  .option('-y, --yes', 'Automatically approve all tool executions without prompting', false)
  .option('--auto', 'Run in Autonomous Mode (alias for -y, --yes)', false)
  .option('--resume', 'Resume interrupted task from durable execution journal', false)
  .option('-f, --file <path>', 'Load prompt from a text/markdown file')
  .option('-d, --dir <path>', 'Workspace directory', process.cwd())
  .option('--architect <model>', 'Secondary deep reasoning / architect model for complex bug escalation')
  .option('--allow-test-edits', 'Allow modifying or deleting test assertions (disabled by default to prevent test tampering)', false)
  .option('--mode <type>', 'Initial execution mode: worker | architect', 'worker')
  .option('--host <url>', 'Ollama API host URL', 'http://127.0.0.1:11434');

program.parse(process.argv);

const options = program.opts();
let promptArgs = program.args.join(' ').trim();
const targetCwd = path.resolve(options.dir);

const renderer = new TerminalRenderer();

function parseContextOption(ctxOpt?: string): number | undefined {
  if (!ctxOpt) return undefined;
  const lower = ctxOpt.toLowerCase().trim();
  if (lower === '8k') return 8192;
  if (lower === '16k') return 16384;
  if (lower === '32k') return 32768;
  if (lower === '64k') return 65536;
  if (lower === '128k') return 131072;
  if (lower === '192k') return 196608;
  if (lower === '256k' || lower === '262k') return 262144;
  const num = parseInt(lower, 10);
  return isNaN(num) ? undefined : num;
}

async function main() {
  loadEnvironmentVariables(targetCwd);
  if (options.file) {
    try {
      const filePath = path.resolve(process.cwd(), options.file);
      promptArgs = (await fs.readFile(filePath, 'utf8')).trim();
    } catch (err: any) {
      renderer.printError(`Failed to load prompt file "${options.file}": ${err.message}`);
      process.exit(1);
    }
  }

  // 1. Detect Host Hardware Architecture & Specs
  const hardwareProfile = await HardwareDetector.getProfile();

  // 2. Check for local TurboQuant Qwen model presence
  const configuredModelPath =
    options.modelPath || process.env.LOCODE_LOCAL_MODEL_PATH || DEFAULT_QWEN_MODEL_PATH;
  const isLocalModelPresent = await RuntimeDetector.isExecutableValid(configuredModelPath);

  // 3. Determine Provider:
  // If provider explicitly specified on CLI or env: use it.
  // Otherwise, if local TurboQuant Qwen model is available: default to 'llamacpp'.
  // Otherwise fallback to 'ollama'.
  let chosenProvider = options.provider || process.env.LOCODE_PROVIDER || resolveProvider({ model: options.model, apiKey: options.apiKey });
  if (chosenProvider === 'ollama' && isLocalModelPresent) {
    chosenProvider = 'llamacpp';
  }

  let activeApiKey = options.apiKey;
  if (isCloudProvider(chosenProvider)) {
    activeApiKey = getApiKeyForProvider(chosenProvider, options.apiKey);
    if (!activeApiKey) {
      activeApiKey = await promptAndSaveApiKey(chosenProvider);
    } else if (options.apiKey) {
      saveApiKeyToGlobalEnv(getEnvKeyNameForProvider(chosenProvider), options.apiKey);
    }
  }

  // 4. Determine Context Window & Inference Profile
  const profileName: InferenceProfileName =
    (options.profile as InferenceProfileName) ||
    (process.env.LOCODE_INFERENCE_PROFILE as InferenceProfileName) ||
    resolveProfileForHardware(hardwareProfile).profileName;

  const cliCtx = parseContextOption(options.ctx) || parseContextOption(process.env.LOCODE_LOCAL_MODEL_CONTEXT);

  let numCtx: number;
  if (cliCtx) {
    numCtx = cliCtx;
  } else if (chosenProvider === 'gemini') {
    numCtx = 1048576;
  } else if (chosenProvider === 'anthropic' || chosenProvider === 'apinex') {
    numCtx = 200000;
  } else if (chosenProvider === 'groq' || chosenProvider === 'nim' || chosenProvider === 'nvidia') {
    numCtx = 131072;
  } else if (chosenProvider === 'openai' || chosenProvider === 'openrouter') {
    numCtx = 128000;
  } else if (chosenProvider === 'llamacpp') {
    numCtx = INFERENCE_PROFILES[profileName]?.contextSize || hardwareProfile.recommendedCtx;
  } else {
    numCtx = hardwareProfile.recommendedCtx;
  }

  // Determine active model name / alias
  let modelName = options.model;
  if (!modelName) {
    modelName = getDefaultModelForProvider(chosenProvider);
  }

  const llamaConfig = {
    profileName,
    modelPath: configuredModelPath,
    modelAlias: modelName,
    serverPath: options.llamaServer || process.env.LOCODE_LLAMA_SERVER_PATH,
    port: options.port ? parseInt(options.port, 10) : (process.env.LOCODE_LOCAL_MODEL_PORT ? parseInt(process.env.LOCODE_LOCAL_MODEL_PORT, 10) : 8081),
    autoStart: options.autoStart !== false && process.env.LOCODE_LOCAL_MODEL_AUTO_START !== 'false',
    ...(INFERENCE_PROFILES[profileName] || INFERENCE_PROFILES.performance),
    contextSize: numCtx // Explicitly ensure user-configured numCtx overrides profile default!
  };

  const isAutoMode = Boolean(options.yes || (options as any).auto);

  const context: AgentContext = {
    cwd: targetCwd,
    autoApprove: isAutoMode,
    allowTestEdits: Boolean(options.allowTestEdits),
    model: modelName,
    ollamaHost: options.host,
    provider: chosenProvider as any,
    apiBase: options.apiBase,
    apiKey: activeApiKey || options.apiKey,
    numCtx,
    hardwareProfile,
    architectModel: options.architect,
    mode: (options.mode as 'worker' | 'architect') || 'worker',
    llamaConfig
  };

  // If using llamacpp provider and auto-start is enabled, ensure server readiness first
  if (context.provider === 'llamacpp' && llamaConfig.autoStart) {
    console.log(`\n  ${theme.diamond} ${theme.strong('Initializing Local Runtime')}\n`);
    console.log(`    ${theme.muted('gpu'.padEnd(10))} ${theme.secondary(hardwareProfile.deviceName)} ${theme.dim(`[${(hardwareProfile.totalVramMb / 1024).toFixed(1)} GB VRAM]`)}`);
    console.log(`    ${theme.muted('profile'.padEnd(10))} ${theme.accent(profileName)} ${theme.faint('·')} ${theme.dim(`${numCtx.toLocaleString()} tokens`)}`);
    console.log(`    ${theme.muted('model'.padEnd(10))} ${theme.secondary(modelName)}\n`);

    const runtime = getSharedLlamaRuntime(context);
    try {
      renderer.startSpinner('loading model weights into memory...');
      const readyResult = await runtime.ensureReady((msg) => {
        renderer.startSpinner(msg);
      });
      renderer.stopSpinner();
      context.apiBase = readyResult.apiBase;
      // Synchronize context.numCtx with actual server context!
      const activeCtx = runtime.getConfig().contextSize;
      if (activeCtx) {
        context.numCtx = activeCtx;
        llamaConfig.contextSize = activeCtx;
      }
      renderer.printSuccess(`model ready at ${readyResult.apiBase} (${(context.numCtx || 262144).toLocaleString()} ctx)`);
    } catch (err: any) {
      renderer.stopSpinner();
      renderer.printError(`failed to initialize local runtime: ${err.message}`);
      process.exit(1);
    }
  }

  const agent = new AgentLoop(context, renderer);
  const provider = agent.getProvider();

  let activeAbortController: AbortController | null = null;
  process.on('SIGINT', () => {
    if (activeAbortController) {
      renderer.stopSpinner();
      console.log(theme.warning('\nCancelling current operation (SIGINT)...'));
      activeAbortController.abort();
      activeAbortController = null;
    } else {
      console.log(theme.muted('\nExiting Locode.'));
      process.exit(0);
    }
  });

  await agent.init();

  // Check Provider health
  const isHealthy = await provider.isHealthy();
  if (!isHealthy) {
    if (isCloudProvider(context.provider)) {
      renderer.printError(
        `unable to authenticate or connect to ${context.provider}.\n` +
        `  ensure your API key is configured in ~/.locode/.env and check your network connection.`
      );
    } else {
      const provName = context.provider === 'llamacpp' ? 'llama-server' : (context.provider || 'ollama');
      renderer.printError(
        `unable to connect to ${provName} at ${context.apiBase || context.ollamaHost}.\n` +
        `  ensure local LLM backend is running.`
      );
    }
  }

  // Resume task if requested via CLI
  if (options.resume) {
    renderer.printHeader(context.model, context.cwd, context.autoApprove, context.hardwareProfile, context.numCtx, context.provider);
    console.log(`  ${theme.promptGlyph} ${theme.strong('Resuming interrupted task from execution journal...')}\n`);
    const report = await agent.resumeTask();
    if (report.canSafelyResume && report.snapshot?.objective && !promptArgs) {
      await agent.run(`Continue previous task: ${report.snapshot.objective}`);
      renderer.stopSpinner();
      return;
    }
  }

  // If one-shot prompt was passed via CLI: e.g. locode "check git status and test"
  if (promptArgs) {
    renderer.printHeader(context.model, context.cwd, context.autoApprove, context.hardwareProfile, context.numCtx, context.provider);
    console.log(`  ${theme.promptGlyph} ${theme.strong(promptArgs)}\n`);
    activeAbortController = new AbortController();
    context.signal = activeAbortController.signal;
    try {
      await agent.run(promptArgs);
    } finally {
      activeAbortController = null;
      context.signal = undefined;
      renderer.stopSpinner();
    }
    return;
  }

  // Interactive REPL Mode
  renderer.printHeader(context.model, context.cwd, context.autoApprove, context.hardwareProfile, context.numCtx, context.provider);

  while (true) {
    try {
      const stats = agent.getStats();
      const sessionMemory = agent.getSessionMemory();
      const activeSessionId = sessionMemory.getActiveSessionId();
      const lastTps = stats.totalDurationMs > 0 ? (stats.completionTokens / (stats.totalDurationMs / 1000)) : undefined;

      renderer.printStatusHUD(
        context.model,
        context.provider || 'ollama',
        context.numCtx,
        agent.getContextEngine().getStats().totalTokensEstimated,
        context.autoApprove,
        activeSessionId,
        lastTps
      );

      const modeTag = context.autoApprove
        ? theme.accent('auto')
        : theme.muted('safe');

      const promptPrefix = `${theme.muted('locode')} ${theme.faint('·')} ${modeTag} ${theme.promptGlyph} `;
      const userInput = await readInteractivePrompt(promptPrefix);

      const trimmed = userInput.trim();
      if (!trimmed) continue;

      if (trimmed.startsWith('/')) {
        const handled = await handleSlashCommand(trimmed, agent, agent.getProvider(), renderer, context.cwd);
        if (handled) continue;
      }

      activeAbortController = new AbortController();
      context.signal = activeAbortController.signal;
      try {
        await agent.run(trimmed);
      } finally {
        activeAbortController = null;
        context.signal = undefined;
      }
      console.log(); // Blank line for spacing
    } catch (err: any) {
      if (err.name === 'ExitPromptError' || err.message?.includes('force closed')) {
        console.log(theme.muted('\nExiting Locode.'));
        process.exit(0);
      }
      renderer.printError(`Unexpected error: ${err.message}`);
    }
  }
}

main().catch(err => {
  renderer.printError(`Fatal error: ${err.message}`);
  process.exit(1);
});
