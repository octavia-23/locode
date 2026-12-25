import fs from 'node:fs/promises';
import { execa } from 'execa';
import { ToolDefinition } from '../types.js';
import { resolveSafePath, classifyCommandSecurity, isDangerousCommand } from './security.js';
import { isCloudProvider } from '../providers/factory.js';
import { CodeVerifier } from '../agent/verifier.js';
import { HarnessExecutionProfile } from '../runtime/profiles.js';
import { redactSecrets } from '../utils/secret-redactor.js';

export interface SandboxResolution {
  command: string;
  file?: string;
  args?: string[];
  isSandboxed: boolean;
  sandboxType?: 'bwrap' | 'sandbox-exec';
}

/**
 * Resolves an optional lightweight OS sandbox wrapper (bwrap on Linux, sandbox-exec on macOS).
 * Uses explicit argv arrays with `sh -c <command>` so compound shell syntax and metacharacters
 * are never interpolated into an outer shell string.
 */
export async function resolveSandboxWrapper(
  command: string,
  cwd: string,
  _profile?: HarnessExecutionProfile
): Promise<SandboxResolution> {
  if (process.platform === 'linux') {
    try {
      await execa('which', ['bwrap'], { timeout: 2000 });
      // Probe that user namespaces are actually permitted (e.g. not blocked by container/AppArmor).
      await execa('bwrap', ['--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--', 'true'], { timeout: 2000 });
      const args = [
        '--ro-bind', '/', '/',
        '--bind', cwd, cwd,
        '--dev', '/dev',
        '--proc', '/proc',
        '--tmpfs', '/tmp',
        '--',
        'sh', '-c', command
      ];
      return {
        command: `bwrap --ro-bind / / --bind ${JSON.stringify(cwd)} ${JSON.stringify(cwd)} --dev /dev --proc /proc --tmpfs /tmp -- sh -c ${JSON.stringify(command)}`,
        file: 'bwrap',
        args,
        isSandboxed: true,
        sandboxType: 'bwrap'
      };
    } catch {
      return { command, isSandboxed: false };
    }
  }

  if (process.platform === 'darwin') {
    try {
      await execa('which', ['sandbox-exec']);
      const profile = '(version 1)(allow default)(deny file-write* (regex #"^/(System|bin|sbin|usr|etc)"))';
      const args = ['-p', profile, 'sh', '-c', command];
      return {
        command: `sandbox-exec -p '${profile}' sh -c ${JSON.stringify(command)}`,
        file: 'sandbox-exec',
        args,
        isSandboxed: true,
        sandboxType: 'sandbox-exec'
      };
    } catch {
      return { command, isSandboxed: false };
    }
  }

  return { command, isSandboxed: false };
}

/**
 * Safely and recursively terminates a process and all its child processes.
 * Uses taskkill on Windows to clean the whole process tree, and process group SIGKILL on POSIX.
 */
export async function killProcessTree(pid: number | undefined): Promise<void> {
  if (!pid) return;
  try {
    if (process.platform === 'win32') {
      await execa('taskkill', ['/F', '/T', '/PID', String(pid)], { reject: false, timeout: 5000 });
    } else {
      try {
        process.kill(-pid, 'SIGKILL');
      } catch {
        process.kill(pid, 'SIGKILL');
      }
    }
  } catch {
    // Process may have already exited
  }
}

/**
 * Strips sensitive API keys, tokens, secrets, and dangerous injection vars from child command environments
 * while preserving essential OS, PATH, and dev runtime variables.
 */
export function buildSanitizedChildEnv(sourceEnv: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const sensitiveKeyRegex = /(API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET|^AUTH$|^AUTHORIZATION$|^BEARER|^AWS_SECRET|^AWS_SESSION|^GCP_|^GOOGLE_APPLICATION_CREDENTIALS$|^AZURE_CLIENT_SECRET$|^GH_TOKEN$|^GITHUB_TOKEN$|^NPM_TOKEN$|^OPENAI_|^ANTHROPIC_|^GEMINI_|^GROQ_|^OPENROUTER_|^NVIDIA_|^HF_TOKEN$|^NODE_OPTIONS$)/i;
  const env: NodeJS.ProcessEnv = {};
  for (const [key, value] of Object.entries(sourceEnv)) {
    if (value !== undefined && !sensitiveKeyRegex.test(key)) {
      env[key] = value;
    }
  }
  env.CI = sourceEnv.CI ?? 'true';
  env.PYTHONUNBUFFERED = '1';
  env.FORCE_COLOR = '0';
  return env;
}

export const runCommandTool: ToolDefinition = {
  name: 'run_command',
  description: 'Execute a shell command in the project directory (e.g., git, npm, tests, linters, builds).',
  parameters: {
    type: 'object',
    properties: {
      command: {
        type: 'string',
        description: 'The shell command to run'
      },
      cwd: {
        type: 'string',
        description: 'Optional subpath to run command in (defaults to project root)'
      },
      shell: { type: 'string', enum: ['powershell'], description: 'Set to powershell for Windows PowerShell syntax.' },
      timeout: {
        type: 'number',
        description: 'Optional timeout in milliseconds (defaults to 45000ms or context.commandTimeoutMs)'
      }
    },
    required: ['command']
  },
  needsApproval(args: any) {
    // If command is dangerous, strictly require approval
    return true;
  },
  async execute(args, context) {
    try {
      const workingDir = args.cwd ? resolveSafePath(args.cwd, context.cwd) : context.cwd;
      const check = classifyCommandSecurity(args.command);
      if (check.decision === 'deny') {
        return {
          result: `Command execution denied: Command is unconditionally prohibited: ${check.reason}`,
          isError: true
        };
      }

      const isWindows = process.platform === 'win32';
      const cmdStr = (args.command || '').trim();

      // Windows Compatibility Shim: intercept 'wc -l <file>' which models frequently attempt
      if (isWindows && /^wc\s+-l\s+(.+)$/i.test(cmdStr)) {
        const targetRel = cmdStr.replace(/^wc\s+-l\s+/i, '').trim().replace(/^["']|["']$/g, '');
        try {
          const targetFull = resolveSafePath(targetRel, workingDir);
          const content = await fs.readFile(targetFull, 'utf8');
          const lineCount = content.split('\n').length;
          return { result: `${lineCount} ${targetRel}` };
        } catch (err: any) {
          return { result: `wc: ${targetRel}: No such file or directory`, isError: true };
        }
      }

      // If running git commands and workingDir is a subdirectory or invalid git location,
      // fallback to project root context.cwd
      let effectiveCwd = workingDir;
      if (/^git\b/i.test(cmdStr) && effectiveCwd !== context.cwd) {
        try {
          const gitCheck = await execa('git', ['rev-parse', '--is-inside-work-tree'], { cwd: effectiveCwd, shell: false });
          if (gitCheck.stdout.trim() !== 'true') {
            effectiveCwd = context.cwd;
          }
        } catch {
          effectiveCwd = context.cwd;
        }
      }

      // Preserve the existing shell for scripts. Select PowerShell for cmdlets or explicit requests.
      const usePowerShell = isWindows && (args.shell === 'powershell' ||
        /^\s*(?:Get|Set|Select|Where|ForEach|Test|Resolve|Join|Split|Copy|Move|Remove|New|Read|Write|Out|ConvertTo|ConvertFrom|Invoke)-[A-Za-z]+\b/i.test(args.command));
      let shellExecutable: string | boolean = true;
      if (isWindows && !usePowerShell) {
        const gitBashPath = 'C:/Program Files/Git/bin/bash.exe';
        shellExecutable = await fs.access(gitBashPath).then(() => gitBashPath, () => 'cmd.exe');
      }

      const timeoutMs = typeof args.timeout === 'number' && args.timeout > 0
        ? args.timeout
        : (typeof context.commandTimeoutMs === 'number' && context.commandTimeoutMs > 0 ? context.commandTimeoutMs : 45000);

      // Check pre-aborted signal
      if (context.signal?.aborted) {
        return { result: 'Command was cancelled before execution began.', isError: true };
      }

      let timedOut = false;
      let cancelled = false;
      let timer: NodeJS.Timeout | undefined;

      const allChunks: string[] = [];
      let lastOutputLine = '';
      const startTime = Date.now();

      // Optionally wrap command in OS sandbox (bwrap on Linux, sandbox-exec on macOS) via argv array.
      const sandbox = isWindows
        ? { command: args.command, isSandboxed: false as const }
        : await resolveSandboxWrapper(args.command, effectiveCwd);

      // Preserve user's NODE_ENV and essential OS/dev vars while stripping sensitive secrets/API keys.
      const childEnv: NodeJS.ProcessEnv = buildSanitizedChildEnv(process.env);

      // Spawn child process with stdin: 'ignore' to prevent interactive stalls.
      // On POSIX, `detached: true` makes child the process group leader so `killProcessTree`
      // (`process.kill(-pid, 'SIGKILL')`) terminates the entire tree instead of leaving orphaned grandchildren.
      const child = sandbox.isSandboxed && sandbox.file && sandbox.args
        ? execa(sandbox.file, sandbox.args, {
            cwd: effectiveCwd,
            shell: false,
            detached: !isWindows,
            stdin: 'ignore',
            reject: false,
            all: true,
            env: childEnv
          })
        : execa(usePowerShell ? 'powershell.exe' : args.command, usePowerShell ? ['-NoProfile', '-NonInteractive', '-Command', args.command + '\nif (!$?) { if ($LASTEXITCODE) { exit $LASTEXITCODE }; exit 1 }'] : [], {
            cwd: effectiveCwd,
            shell: usePowerShell ? false : shellExecutable,
            detached: !isWindows,
            stdin: 'ignore',
            reject: false,
            all: true,
            env: childEnv
          });

      // Stream stdout/stderr in real-time and expose progress
      if (child.all) {
        child.all.on('data', (chunk: Buffer | string) => {
          const text = chunk.toString();
          allChunks.push(text);
          const lines = text.trim().split('\n');
          if (lines.length > 0) {
            lastOutputLine = lines[lines.length - 1].trim();
          }
          if (context.onCommandProgress) {
            context.onCommandProgress({
              elapsedMs: Date.now() - startTime,
              lastOutput: lastOutputLine
            });
          }
        });
      }

      // Periodic progress heartbeat ensures live seconds tick even if child stdout is block-buffered
      const heartbeatTimer = setInterval(() => {
        if (context.onCommandProgress) {
          context.onCommandProgress({
            elapsedMs: Date.now() - startTime,
            lastOutput: lastOutputLine
          });
        }
      }, 1000);

      // Cancellation listener
      let abortListener: (() => void) | undefined;
      if (context.signal) {
        abortListener = async () => {
          cancelled = true;
          if (child.pid) {
            await killProcessTree(child.pid);
          }
          try {
            child.kill('SIGKILL');
          } catch {}
        };
        context.signal.addEventListener('abort', abortListener, { once: true });
      }

      // Timeout watchdog
      timer = setTimeout(async () => {
        timedOut = true;
        if (child.pid) {
          await killProcessTree(child.pid);
        }
        try {
          child.kill('SIGKILL');
        } catch {}
      }, timeoutMs);

      let result: any;
      try {
        result = await child;
      } finally {
        clearInterval(heartbeatTimer);
        if (timer) clearTimeout(timer);
        if (context.signal && abortListener) {
          context.signal.removeEventListener('abort', abortListener);
        }
      }

      const rawOutput = (allChunks.join('') || result?.all || `${result?.stdout || ''}\n${result?.stderr || ''}`).trim();
      const exitCode = result?.exitCode ?? (timedOut || cancelled ? 1 : 0);

      let trimmedOutput = redactSecrets(rawOutput);
      const isCloud = isCloudProvider(context?.provider);
      const MAX_CMD_CHARS = isCloud || (context?.numCtx && context.numCtx >= 65536) ? 35000 : 4000;
      if (trimmedOutput.length > MAX_CMD_CHARS) {
        if (exitCode !== 0) {
          trimmedOutput = CodeVerifier.sanitizeErrorOutput(trimmedOutput, MAX_CMD_CHARS);
        } else if (context.contextEngine?.compactToolOutput) {
          trimmedOutput = context.contextEngine.compactToolOutput(trimmedOutput, MAX_CMD_CHARS);
        } else {
          const lines = trimmedOutput.split('\n');
          if (lines.length > 40) {
            const head = lines.slice(0, 15).join('\n');
            const tail = lines.slice(-25).join('\n');
            trimmedOutput = `${head}\n... [${lines.length - 40} lines collapsed to preserve context window] ...\n${tail}`;
          } else {
            const headChars = Math.floor(MAX_CMD_CHARS * 0.6);
            const tailChars = Math.floor(MAX_CMD_CHARS * 0.3);
            trimmedOutput = `${trimmedOutput.slice(0, headChars)}\n... [Output collapsed to preserve context window] ...\n${trimmedOutput.slice(-tailChars)}`;
          }
        }
      }

      if (timedOut) {
        return {
          result: `Command timed out after ${timeoutMs / 1000} seconds:\n${trimmedOutput || '(no output produced before timeout)'}`,
          isError: true
        };
      }

      if (cancelled) {
        return {
          result: `Command was cancelled:\n${trimmedOutput || '(no output produced before cancellation)'}`,
          isError: true
        };
      }

      if (exitCode !== 0) {
        return {
          result: `Command exited with status code ${exitCode}:\n${trimmedOutput || '(no output)'}`,
          isError: true
        };
      }

      return {
        result: trimmedOutput || 'Command executed successfully with no output.'
      };
    } catch (err: any) {
      return { result: `Failed to execute command: ${err.message}`, isError: true };
    }
  }
};
