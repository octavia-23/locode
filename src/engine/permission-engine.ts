import { ToolDefinition, AgentContext } from '../types.js';
import { PermissionEvaluation, ToolDispatchOptions } from './types.js';
import { resolveSafePath, classifyCommandSecurity, isSsrfSafeUrl, splitCompoundCommands, extractCommandSubstitutions } from '../tools/security.js';
import { isUnredactableSensitiveFile } from '../utils/secret-redactor.js';
import { isCloudProvider } from '../providers/factory.js';
import { resolve } from 'node:path';

function normalizePathForCompare(baseCwd: string, targetPath: string): string {
  const full = resolve(baseCwd, targetPath);
  return process.platform === 'win32' ? full.toLowerCase() : full;
}

/**
 * Detects unquoted shell output redirection operators (>, >>, 1>, 2>, &>, >|),
 * ignoring fd duplication like 2>&1 and null sinks (/dev/null, NUL).
 */
function hasShellOutputRedirection(cmd: string): boolean {
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\' && !inSingle) {
      escaped = true;
      continue;
    }
    if (ch === '\'' && !inDouble) {
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      continue;
    }
    if (!inSingle && !inDouble && ch === '>') {
      // Allow fd redirection like `2>&1` or `1>&2`
      if (cmd[i + 1] === '&' && /[012]/.test(cmd[i + 2] || '')) {
        i += 2;
        continue;
      }
      // Allow redirecting to /dev/null or NUL
      const rest = cmd.slice(i + 1).replace(/^[>|]/, '').trimStart();
      if (/^(?:\/dev\/null|nul)(?:$|[\s;|&)])/i.test(rest)) {
        continue;
      }
      return true;
    }
  }
  return false;
}

const READONLY_BLOCKED_CMD_PATTERNS: RegExp[] = [
  // File/dir deletion & mutation utilities
  /\b(rm|del|erase|rmdir|rd|mkdir|md|mv|move|cp|copy|xcopy|robocopy|touch|truncate|dd|ln|chmod|chown|attrib|tee)\b/i,
  // PowerShell mutating cmdlets
  /\b(Set-Content|Add-Content|Out-File|New-Item|Remove-Item|Move-Item|Copy-Item|Rename-Item|Clear-Content|Export-Csv|Export-Clixml|Stop-Computer|Restart-Computer|Format-Volume|Clear-Disk)\b/i,
  // In-place text editors
  /\b(?:sed|perl)\b[^\r\n]*\s-(?:[a-zA-Z]*i|--in-place)\b/i,
  // Mutating inline interpreters / shells
  /\b(?:node|nodejs|tsx|ts-node|bun|ruby|perl)\b[^\r\n]*\s(?:-[a-zA-Z]*[ep]|--eval|--print)\b/i,
  /\b(?:python|python3|py)\b[^\r\n]*\s-c\b/i,
  /\bdeno\s+eval\b/i,
  /\bphp\s+-r\b/i,
  /\b(?:powershell|pwsh)(?:\.exe)?\b[^\r\n]*\s-(?:encodedcommand|enc|ec|command|cmd|c)\b/i,
  // Mutating git subcommands
  /\bgit\s+(commit|push|pull|merge|rebase|cherry-pick|revert|reset|checkout|switch|restore|clean|init|clone|am|apply|stash\s+(?:push|pop|apply|drop|clear|save)|branch\s+-[dDmM]|tag\s+-d)\b/i,
  // Package installs / publishes
  /\b(?:npm|pnpm|yarn)\s+(?:install|i|add|remove|rm|uninstall|update|publish|link)\b/i,
  /\bpip3?\s+(?:install|uninstall)\b/i,
  // Destructive system commands
  /\b(?:mkfs|fdisk|parted|format|diskpart|shutdown|reboot|halt)\b/i
];

function isMutatingReadOnlyCommand(rawCmd: string): boolean {
  const cmd = rawCmd.trim();
  if (!cmd) return false;
  if (hasShellOutputRedirection(cmd)) return true;

  for (const sub of splitCompoundCommands(cmd)) {
    if (READONLY_BLOCKED_CMD_PATTERNS.some(re => re.test(sub))) {
      return true;
    }
    for (const inner of extractCommandSubstitutions(sub)) {
      if (isMutatingReadOnlyCommand(inner)) {
        return true;
      }
    }
  }
  return false;
}

export interface PermissionPolicy {
  readOnly?: boolean;
  allowOutsideWorkspace?: boolean;
  allowNetwork?: boolean;
  allowedCommands?: RegExp[];
  blockedCommands?: RegExp[];
  autoApprove?: boolean;
  allowTestEdits?: boolean;
}

export class PermissionEngine {
  private policy: PermissionPolicy;

  constructor(policy: PermissionPolicy = {}) {
    this.policy = policy;
  }

  setPolicy(policy: Partial<PermissionPolicy>) {
    this.policy = { ...this.policy, ...policy };
  }

  getPolicy(): PermissionPolicy {
    return { ...this.policy };
  }

  /**
   * Evaluates permissions before any tool execution can begin.
   * Fails closed whenever required approvals or security checks are unavailable.
   */
  evaluate(
    tool: ToolDefinition,
    args: Record<string, any>,
    context: AgentContext,
    options?: ToolDispatchOptions
  ): PermissionEvaluation {
    const isAutoApprove = options?.autoApprove ?? this.policy.autoApprove ?? context.autoApprove ?? false;
    const allowOutside = options?.allowOutsideWorkspace ?? this.policy.allowOutsideWorkspace ?? false;
    const allowNetwork = options?.allowNetwork ?? this.policy.allowNetwork ?? true;
    const isApprovalAvailable = options?.approvalAvailable !== false &&
                                options?.interactive !== false &&
                                context.interactive !== false;

    if (context.demoFile && (!['view_file', 'edit_file'].includes(tool.name) ||
        typeof args.path !== 'string' || normalizePathForCompare(context.cwd, args.path) !== normalizePathForCompare(context.cwd, context.demoFile))) {
      return { allowed: false, reason: 'The guided demo can only read and edit its sample file.' };
    }
    // 1. Read-only policy enforcement
    if (this.policy.readOnly) {
      if (tool.name === 'write_file' || tool.name === 'edit_file' || tool.name === 'multi_edit_file') {
        return {
          allowed: false,
          reason: `Permission Denied: Workspace is in read-only mode. Tool "${tool.name}" is prohibited.`
        };
      }
      if (tool.name === 'run_command') {
        const cmd = String(args.command || args.cmd || '');
        if (isMutatingReadOnlyCommand(cmd)) {
          return {
            allowed: false,
            reason: `Permission Denied: Destructive or state-mutating command "${cmd}" is blocked in read-only mode.`
          };
        }
      }
    }

    // 2. Network access check
    if (!allowNetwork && (tool.name === 'fetch_web' || tool.name === 'search_web')) {
      return {
        allowed: false,
        reason: `Permission Denied: Network access is disabled by security profile. Tool "${tool.name}" is blocked.`
      };
    }

    // 3. SSRF validation for web tools
    if (tool.name === 'fetch_web' && args.url) {
      const ssrfCheck = isSsrfSafeUrl(String(args.url));
      if (!ssrfCheck.safe) {
        return {
          allowed: false,
          reason: `Security Blocked: ${ssrfCheck.reason || 'URL violates SSRF safety policy.'}`
        };
      }
    }

    // 4. Filesystem path validation & containment
    const isMutatingFileTool = tool.name === 'write_file' || tool.name === 'edit_file' || tool.name === 'multi_edit_file';
    // Mutating file tools NEVER allow writing outside workspace
    const effectiveAllowOutside = isMutatingFileTool ? false : allowOutside;

    const pathsToCheck: string[] = [];
    if (typeof args.path === 'string') {
      pathsToCheck.push(args.path);
    }
    if (Array.isArray(args.paths)) {
      for (const p of args.paths) {
        if (typeof p === 'string') pathsToCheck.push(p);
      }
    }
    if (Array.isArray(args.files)) {
      for (const f of args.files) {
        if (f && typeof f.path === 'string') pathsToCheck.push(f.path);
      }
    }
    if (Array.isArray(args.edits)) {
      for (const e of args.edits) {
        if (e && typeof e.path === 'string') pathsToCheck.push(e.path);
      }
    }

    const isPathSensitiveTool = tool.name === 'view_file' ||
                                tool.name === 'batch_read_files' ||
                                tool.name === 'write_file' ||
                                tool.name === 'edit_file' ||
                                tool.name === 'multi_edit_file' ||
                                tool.name === 'list_dir' ||
                                tool.name === 'search_code';

    if (isPathSensitiveTool && pathsToCheck.length > 0) {
      for (const p of pathsToCheck) {
        try {
          resolveSafePath(p, context.cwd, effectiveAllowOutside);
        } catch (err: any) {
          return {
            allowed: false,
            reason: err.message || `Path "${p}" violates workspace containment.`
          };
        }
      }
    }

    // 5. Cloud privacy check: ALL paths (e.g. batch_read_files) checked against unredactable rules
    const isCloud = isCloudProvider(context.provider);
    if (isCloud && pathsToCheck.length > 0) {
      const unredactablePaths = pathsToCheck.filter(p => isUnredactableSensitiveFile(p));
      if (unredactablePaths.length > 0) {
        const list = unredactablePaths.map(p => `"${p}"`).join(', ');
        if (!isApprovalAvailable && !options?.authorizedForCloud) {
          return {
            allowed: false,
            requiresPrompt: false,
            reason: `Permission Denied: File(s) ${list} contain unredactable sensitive cryptographic keys/secrets. Transmission to cloud provider is blocked without explicit interactive authorization.`
          };
        }
        return {
          allowed: true,
          requiresPrompt: true,
          reason: `File(s) ${list} contain sensitive cryptographic credentials that cannot be safely redacted. Explicit authorization is required to transmit content to cloud provider.`
        };
      }
    }

    // 6. Command security classification (deny, ask, allow)
    if (tool.name === 'run_command') {
      const cmd = String(args.command || args.cmd || '').trim();
      const check = classifyCommandSecurity(cmd);

      // Unconditional DENY: Prohibited commands can NEVER execute under any circumstances.
      // Must not be bypassed by --auto, profile overrides, or missing approval handlers.
      if (check.decision === 'deny') {
        return {
          allowed: false,
          requiresPrompt: false,
          reason: `Execution Prohibited: Command is unconditionally denied by security policy: ${check.reason}`
        };
      }

      // ASK: High-risk commands requiring explicit approval unless auto-approval is enabled
      if (check.decision === 'ask') {
        if (!isAutoApprove) {
          if (!isApprovalAvailable) {
            return {
              allowed: false,
              requiresPrompt: false,
              reason: `Permission Denied: Command requires explicit approval, but approval is unavailable: ${check.reason}`
            };
          }
          return {
            allowed: true,
            requiresPrompt: true,
            reason: check.reason
          };
        }
      }
    }

    // 6. Interactive approval evaluation (Fail-closed when approval is required but unavailable)
    const needsApproval = typeof tool.needsApproval === 'function'
      ? tool.needsApproval(args)
      : tool.needsApproval;

    if (needsApproval && !isAutoApprove) {
      if (!isApprovalAvailable) {
        return {
          allowed: false,
          requiresPrompt: false,
          reason: `Permission Denied: Tool "${tool.name}" requires user approval, but approval is unavailable (non-interactive context).`
        };
      }
      return {
        allowed: true,
        requiresPrompt: true,
        reason: `Tool "${tool.name}" requires user approval before execution.`
      };
    }

    return {
      allowed: true,
      requiresPrompt: false
    };
  }
}
