import path from 'node:path';
import fs from 'node:fs/promises';
import syncFs from 'node:fs';
import dns from 'node:dns/promises';
import net from 'node:net';
import { AgentContext } from '../types.js';

export interface SecurityPolicy {
  allowedWorkspaceRoot: string;
  allowOutsideWorkspace?: boolean;
  blockedCommands?: RegExp[];
  maxFileReadBytes?: number;
  maxWebResponseBytes?: number;
}

const DEFAULT_BLOCKED_COMMANDS: RegExp[] = [
  // Destructive disk / formatting
  /\b(mkfs|fdisk|parted|gdisk|sfdisk|format|diskpart|format-volume|clear-disk|initialize-disk)\b/i,
  // System shutdown / reboot
  /\b(shutdown|reboot|init\s+0|halt|stop-computer|restart-computer)\b/i,
  // Windows equivalents of destructive operations
  /\b(format\s+[a-zA-Z]:|rd\s+\/s\s+\/q\s+(?:["']?[\\\/]["']?|[a-zA-Z]:[\\\/])|del\s+\/f\s+\/s\s+\/q\s+(?:["']?[\\\/]["']?|[a-zA-Z]:[\\\/]))/i,
  // Destructive git commands that wipe everything without rollback
  /\bgit\s+clean\s+-[a-zA-Z]*x/i,
  // Raw block-device writes via dd (e.g. dd if=/dev/zero of=/dev/sda)
  /\bdd\b[^\r\n]*\bof\s*=\s*\/dev\/(?!null\b|zero\b|full\b|urandom\b|random\b|stdout\b|stderr\b)/i
];

function stripSurroundingQuotes(token: string): string {
  if (token.length >= 2) {
    const first = token[0];
    const last = token[token.length - 1];
    if ((first === '"' && last === '"') || (first === '\'' && last === '\'')) {
      return token.slice(1, -1);
    }
  }
  return token;
}

function tokenizeSimpleShell(command: string): string[] {
  const tokens: string[] = [];
  let current = '';
  let quote: '"' | '\'' | null = null;
  let hasContent = false;

  for (let i = 0; i < command.length; i++) {
    const ch = command[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else if (ch === '\\' && quote === '"' && i + 1 < command.length && (command[i + 1] === '"' || command[i + 1] === '\\')) {
        current += command[++i];
      } else {
        current += ch;
      }
      hasContent = true;
      continue;
    }

    if (ch === '"' || ch === '\'') {
      quote = ch;
      hasContent = true;
      continue;
    }

    if (/\s/.test(ch)) {
      if (hasContent) {
        tokens.push(current);
        current = '';
        hasContent = false;
      }
      continue;
    }

    current += ch;
    hasContent = true;
  }

  if (hasContent) {
    tokens.push(current);
  }
  return tokens;
}

function isDangerousDeletionTarget(rawTarget: string): boolean {
  const target = stripSurroundingQuotes(rawTarget.trim());
  if (!target) return false;
  if (
    target === '/' ||
    target === '\\' ||
    target === '/*' ||
    target === '\\*' ||
    target === '~' ||
    target === '~/' ||
    target === '~/*' ||
    target === '*' ||
    target === '$HOME' ||
    target === '${HOME}' ||
    target === '$HOME/' ||
    target === '$HOME/*' ||
    target === '${HOME}/*'
  ) {
    return true;
  }
  // Windows drive root (e.g. C:\, C:/, C:\*, D:\) or userprofile/systemroot roots
  if (/^[a-zA-Z]:[\\/]?(\*)?$/.test(target)) return true;
  if (/^\$env:(userprofile|systemroot|windir|homedrive)([\\/]\*)?$/i.test(target)) return true;
  if (/^%(userprofile|systemroot|windir|homedrive)%([\\/]\*)?$/i.test(target)) return true;
  // Multiple slashes normalized to root
  if (/^\/+\*?$/.test(target)) return true;
  return false;
}

/**
 * Unwraps common command prefix wrappers (env, sudo, command, exec, nohup, nice, env assignments)
 * and detects destructive recursive/forced deletion targeting root, home, drive roots, or wildcards.
 */
function normalizeEscapedCommandName(rawToken: string): string {
  // Collapse shell backslash escapes inside command names (e.g. `r\m` -> `rm`, `\rm` -> `rm`)
  const unescaped = rawToken.replace(/\\(.)/g, '$1');
  return path.basename(unescaped).toLowerCase().replace(/\.(exe|cmd|bat)$/i, '');
}

function isDestructiveRmOrRemoveItem(command: string): boolean {
  const tokens = tokenizeSimpleShell(command);
  let i = 0;

  // Strip wrapper commands and inline env assignments (e.g. `env FOO=1 sudo rm -r -f "/"`)
  while (i < tokens.length) {
    const t = tokens[i];
    const lower = t.toLowerCase();
    if (/^[a-zA-Z_][a-zA-Z0-9_]*=/.test(t)) {
      i++;
      continue;
    }
    if (['env', 'sudo', 'command', 'exec', 'nohup', 'nice', 'time'].includes(lower)) {
      i++;
      // Skip wrapper flags like `sudo -u root` or `env -i`
      while (i < tokens.length && tokens[i].startsWith('-')) {
        if (tokens[i] === '--') {
          i++;
          break;
        }
        if ((lower === 'sudo' && (tokens[i] === '-u' || tokens[i] === '-g')) || (lower === 'nice' && tokens[i] === '-n')) {
          i += 2;
        } else {
          i++;
        }
      }
      continue;
    }
    break;
  }

  if (i >= tokens.length) return false;
  const cmdName = normalizeEscapedCommandName(tokens[i]);

  // POSIX rm (including flag-separated `-r -f`, combined `-fr`/`-rf`, `--recursive --force`, quoted targets)
  if (cmdName === 'rm') {
    let recursive = false;
    let force = false;
    let afterDoubleDash = false;
    const targets: string[] = [];

    for (let j = i + 1; j < tokens.length; j++) {
      const tok = tokens[j];
      if (!afterDoubleDash && tok === '--') {
        afterDoubleDash = true;
        continue;
      }
      if (!afterDoubleDash && tok.startsWith('--')) {
        const lower = tok.toLowerCase();
        if (lower === '--recursive') recursive = true;
        else if (lower === '--force') force = true;
        continue;
      }
      if (!afterDoubleDash && tok.startsWith('-') && tok.length > 1) {
        const flags = tok.slice(1);
        if (/[rR]/.test(flags)) recursive = true;
        if (/f/.test(flags)) force = true;
        continue;
      }
      targets.push(tok);
    }

    if (recursive && force && targets.some(isDangerousDeletionTarget)) {
      return true;
    }
  }

  // PowerShell Remove-Item (and common alias ri) with -Recurse and -Force
  if (cmdName === 'remove-item' || cmdName === 'ri') {
    let recursive = false;
    let force = false;
    const targets: string[] = [];
    for (let j = i + 1; j < tokens.length; j++) {
      const tok = tokens[j];
      const lower = tok.toLowerCase();
      if (lower === '-recurse' || lower === '-r') {
        recursive = true;
        continue;
      }
      if (lower === '-force' || lower === '-fo') {
        force = true;
        continue;
      }
      if (lower === '-path' || lower === '-literalpath') {
        if (j + 1 < tokens.length) targets.push(tokens[++j]);
        continue;
      }
      if (tok.startsWith('-')) {
        continue;
      }
      targets.push(tok);
    }
    if (recursive && force && targets.some(isDangerousDeletionTarget)) {
      return true;
    }
  }

  // POSIX `find <target> ... -delete`
  if (cmdName === 'find') {
    const hasDelete = tokens.slice(i + 1).some(tok => tok === '-delete');
    if (hasDelete) {
      const targetTokens = tokens.slice(i + 1).filter(tok => !tok.startsWith('-'));
      if (targetTokens.some(isDangerousDeletionTarget)) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Validates and resolves a file path against the configured workspace.
 * Throws an error or returns a clean path preventing directory traversal,
 * symlink escapes, junction escapes, and unauthorized outside writes.
 */
export function resolveSafePath(filePath: string, cwd: string, allowOutside: boolean = false): string {
  const normalizedCwd = path.normalize(path.resolve(cwd));
  const resolved = path.isAbsolute(filePath)
    ? path.normalize(filePath)
    : path.normalize(path.resolve(normalizedCwd, filePath));

  if (allowOutside) {
    return resolved;
  }

  // Windows drive check or case-insensitive prefix handling
  const isWindows = process.platform === 'win32';
  const isLexicallyInside = (target: string, base: string) => {
    const tNorm = isWindows ? target.toLowerCase() : target;
    const bNorm = isWindows ? base.toLowerCase() : base;
    return tNorm === bNorm || tNorm.startsWith(bNorm.endsWith(path.sep) ? bNorm : bNorm + path.sep);
  };

  if (!isLexicallyInside(resolved, normalizedCwd)) {
    throw new Error(`Security Violation: Path "${filePath}" resolves outside the allowed workspace (${cwd}).`);
  }

  // Verify real filesystem containment (symlinks, junctions) if workspace exists on disk
  if (syncFs.existsSync(normalizedCwd)) {
    let realCwd: string;
    try {
      realCwd = syncFs.realpathSync.native ? syncFs.realpathSync.native(normalizedCwd) : syncFs.realpathSync(normalizedCwd);
    } catch {
      realCwd = normalizedCwd;
    }

    try {
      const lstat = syncFs.lstatSync(resolved);
      if (lstat.isSymbolicLink()) {
        let linkTarget = syncFs.readlinkSync(resolved);
        if (!path.isAbsolute(linkTarget)) {
          linkTarget = path.resolve(path.dirname(resolved), linkTarget);
        }
        let realLinkTarget: string;
        try {
          realLinkTarget = syncFs.realpathSync.native ? syncFs.realpathSync.native(linkTarget) : syncFs.realpathSync(linkTarget);
        } catch {
          realLinkTarget = path.normalize(linkTarget);
        }
        if (!isLexicallyInside(realLinkTarget, realCwd)) {
          throw new Error(`Security Violation: Path "${filePath}" resolves via symlink outside the allowed workspace (${cwd}). Target: ${realLinkTarget}`);
        }
      }

      const realTarget = syncFs.realpathSync.native ? syncFs.realpathSync.native(resolved) : syncFs.realpathSync(resolved);
      if (!isLexicallyInside(realTarget, realCwd)) {
        throw new Error(`Security Violation: Path "${filePath}" resolves via symlink outside the allowed workspace (${cwd}). Target: ${realTarget}`);
      }
    } catch (err: any) {
      if (err.message?.includes('Security Violation')) {
        throw err;
      }
      if (err.code === 'ENOENT') {
        // Target does not exist yet (e.g. write_file creating a new file)
        // Inspect the deepest existing ancestor directory to ensure no intermediate symlink escapes
        let ancestor = path.dirname(resolved);
        while (ancestor && ancestor !== path.dirname(ancestor)) {
          if (syncFs.existsSync(ancestor)) {
            try {
              const realAncestor = syncFs.realpathSync.native ? syncFs.realpathSync.native(ancestor) : syncFs.realpathSync(ancestor);
              if (!isLexicallyInside(realAncestor, realCwd)) {
                throw new Error(`Security Violation: Path "${filePath}" resolves via symlink outside the allowed workspace (${cwd}). Ancestor target: ${realAncestor}`);
              }
            } catch (aErr: any) {
              if (aErr.message?.includes('Security Violation')) throw aErr;
            }
            break;
          }
          ancestor = path.dirname(ancestor);
        }
      }
    }
  }

  return resolved;
}

export type CommandSecurityDecision = 'allow' | 'ask' | 'deny';

export interface CommandSecurityEvaluation {
  decision: CommandSecurityDecision;
  dangerous: boolean;
  reason?: string;
}

/**
 * Classifies a command into an explicit security decision:
 * - 'deny': unconditionally prohibited command (e.g. format disk, rm -rf /, shutdown). Never executed.
 * - 'ask': high-risk command requiring explicit user confirmation.
 * - 'allow': normal development command allowed if other checks pass.
 */
/**
 * Splits compound shell commands across ;, &&, ||, |, and newlines while respecting quotes.
 */
export function splitCompoundCommands(command: string): string[] {
  const parts: string[] = [];
  let current = '';
  let inSingleQuote = false;
  let inDoubleQuote = false;
  let isEscaped = false;

  for (let i = 0; i < command.length; i++) {
    const ch = command[i];

    if (isEscaped) {
      current += ch;
      isEscaped = false;
      continue;
    }

    if (ch === '\\' && !inSingleQuote) {
      isEscaped = true;
      current += ch;
      continue;
    }

    if (ch === '\'' && !inDoubleQuote) {
      inSingleQuote = !inSingleQuote;
      current += ch;
      continue;
    }

    if (ch === '"' && !inSingleQuote) {
      inDoubleQuote = !inDoubleQuote;
      current += ch;
      continue;
    }

    if (!inSingleQuote && !inDoubleQuote) {
      // Split on ; or \n or \r
      if (ch === ';' || ch === '\n' || ch === '\r') {
        if (current.trim()) parts.push(current.trim());
        current = '';
        continue;
      }

      // Split on && or ||
      if ((ch === '&' && command[i + 1] === '&') || (ch === '|' && command[i + 1] === '|')) {
        if (current.trim()) parts.push(current.trim());
        current = '';
        i++; // skip second operator character
        continue;
      }

      // Split on single pipe |
      if (ch === '|') {
        if (current.trim()) parts.push(current.trim());
        current = '';
        continue;
      }
    }

    current += ch;
  }

  if (current.trim()) {
    parts.push(current.trim());
  }

  return parts.length > 0 ? parts : [command.trim()];
}

/**
 * Extracts subshell and command substitution segments: $(...), `...`, <(...), >(...)
 */
export function extractCommandSubstitutions(command: string): string[] {
  const extracted: string[] = [];

  // 1. $(...) and <(...) and >(...)
  for (let i = 0; i < command.length - 1; i++) {
    if (
      (command[i] === '$' || command[i] === '<' || command[i] === '>') &&
      command[i + 1] === '('
    ) {
      let depth = 1;
      let j = i + 2;
      let inSingle = false;
      let inDouble = false;
      let escaped = false;
      while (j < command.length && depth > 0) {
        const c = command[j];
        if (escaped) {
          escaped = false;
        } else if (c === '\\') {
          escaped = true;
        } else if (c === '\'' && !inDouble) {
          inSingle = !inSingle;
        } else if (c === '"' && !inSingle) {
          inDouble = !inDouble;
        } else if (!inSingle && !inDouble) {
          if (c === '(') depth++;
          else if (c === ')') depth--;
        }
        if (depth === 0) break;
        j++;
      }
      if (depth === 0) {
        extracted.push(command.slice(i + 2, j).trim());
        i = j;
      }
    }
  }

  // 2. Backtick substitutions `...`
  let inBacktick = false;
  let btStart = -1;
  let escaped = false;
  for (let i = 0; i < command.length; i++) {
    const c = command[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (c === '\\') {
      escaped = true;
      continue;
    }
    if (c === '`') {
      if (!inBacktick) {
        inBacktick = true;
        btStart = i + 1;
      } else {
        inBacktick = false;
        extracted.push(command.slice(btStart, i).trim());
      }
    }
  }

  return extracted;
}

/**
 * Extracts scripts evaluated inline via shell/interpreter flags (-c, -e, --eval, PowerShell -Command/-EncodedCommand, cmd /c).
 */
export function extractInlineScripts(command: string): string[] {
  const extracted: string[] = [];

  // sh/bash/zsh -c "..."
  const shellRegex = /\b(?:sh|bash|zsh|dash|ksh)\s+(?:-[a-zA-Z]*c|--command)\s+(?:(["'])([\s\S]*?)\1|([^\s;&|]+))/gi;
  let match: RegExpExecArray | null;
  while ((match = shellRegex.exec(command)) !== null) {
    const script = match[2] !== undefined ? match[2] : match[3];
    if (script) extracted.push(script.trim());
  }

  // PowerShell / pwsh -Command / -c / -EncodedCommand / -enc / -ec
  const psCmdRegex = /\b(?:powershell|pwsh)(?:\.exe)?\b[^\r\n;&|]*?\s-(?:command|cmd|c)\s+(?:(["'])([\s\S]*?)\1|([^\r\n;&|]+))/gi;
  while ((match = psCmdRegex.exec(command)) !== null) {
    const script = match[2] !== undefined ? match[2] : match[3];
    if (script) extracted.push(script.trim());
  }

  const psEncRegex = /\b(?:powershell|pwsh)(?:\.exe)?\b[^\r\n;&|]*?\s-(?:encodedcommand|enc|ec|e)\s+(?:(["'])([A-Za-z0-9+/=]+)\1|([A-Za-z0-9+/=]+))/gi;
  while ((match = psEncRegex.exec(command)) !== null) {
    const encoded = match[2] !== undefined ? match[2] : match[3];
    if (encoded) {
      extracted.push(encoded.trim());
      try {
        const decoded = Buffer.from(encoded.trim(), 'base64').toString('utf16le').replace(/\0/g, '').trim();
        if (decoded && /^[\x20-\x7e\r\n\t]+$/.test(decoded)) {
          extracted.push(decoded);
        }
      } catch {
        // Ignore malformed base64; presence of -EncodedCommand still triggers 'ask'
      }
    }
  }

  // cmd /c ... or cmd /k ...
  const cmdRegex = /\bcmd(?:\.exe)?\s+(?:\/[a-zA-Z0-9:]+\s+)*\/[ck]\s+(?:(["'])([\s\S]*?)\1|([^\r\n;&|]+))/gi;
  while ((match = cmdRegex.exec(command)) !== null) {
    const script = match[2] !== undefined ? match[2] : match[3];
    if (script) extracted.push(script.trim());
  }

  // node/tsx/bun/python/perl/ruby/php inline evaluators
  const interpRegex = /\b(?:node|nodejs|tsx|ts-node|bun|python|python3|py|perl|ruby|php)\s+(?:-[a-zA-Z]*[ecr]|--eval)\s+(?:(["'])([\s\S]*?)\1|([^\s;&|]+))/gi;
  while ((match = interpRegex.exec(command)) !== null) {
    const script = match[2] !== undefined ? match[2] : match[3];
    if (script) extracted.push(script.trim());
  }

  // deno eval "..."
  const denoEvalRegex = /\bdeno\s+eval\s+(?:(["'])([\s\S]*?)\1|([^\s;&|]+))/gi;
  while ((match = denoEvalRegex.exec(command)) !== null) {
    const script = match[2] !== undefined ? match[2] : match[3];
    if (script) extracted.push(script.trim());
  }

  // Nested shell execution helpers inside inline scripts (e.g. php -r "system('rm -rf /')", python -c "os.system('...')")
  const nestedExecRegex = /\b(?:system|shell_exec|passthru|popen|proc_open|execsync|spawnSync|exec|eval)\s*\(\s*(["'])([\s\S]*?)\1/gi;
  while ((match = nestedExecRegex.exec(command)) !== null) {
    if (match[2]) extracted.push(match[2].trim());
  }

  return extracted;
}

/**
 * Checks for base64 or hex decode commands piped into shell/script interpreters
 * or inline PowerShell/Python/Node decode-and-execute patterns.
 */
export function isBase64OrHexDecodePipe(command: string): boolean {
  if (/(?:base64\s+(?:-[a-zA-Z]*d|--decode)|xxd\s+-r|openssl\s+enc\s+-d)\b[\s\S]*?\|\s*(?:sh|bash|zsh|dash|ksh|eval|source|python3?|py|node|nodejs|perl|ruby|php|deno|bun|powershell|pwsh|cmd|iex|invoke-expression)\b/i.test(command)) {
    return true;
  }
  // PowerShell FromBase64String combined with iex / Invoke-Expression / ScriptBlock::Create
  if (/frombase64string/i.test(command) && /\b(?:iex|invoke-expression|scriptblock|powershell|pwsh)\b/i.test(command)) {
    return true;
  }
  // Python / Node inline base64 decode & execute
  if (/\bb64decode\b/i.test(command) && /\b(?:exec|eval|subprocess|os\.system)\b/i.test(command)) {
    return true;
  }
  if (/buffer\.from\s*\([^)]*['"]base64['"]\s*\)/i.test(command) && /\b(?:eval|function|execsync|spawn|child_process)\b/i.test(command)) {
    return true;
  }
  return false;
}

/**
 * Classifies a command into an explicit security decision:
 * - 'deny': unconditionally prohibited command (e.g. format disk, rm -rf /, shutdown). Never executed.
 * - 'ask': high-risk command requiring explicit user confirmation.
 * - 'allow': normal development command allowed if other checks pass.
 */
export function classifyCommandSecurity(command: string, depth: number = 0): CommandSecurityEvaluation {
  if (depth > 8) {
    return {
      decision: 'ask',
      dangerous: true,
      reason: 'Excessive nested command/script recursion depth'
    };
  }
  const trimmed = command.trim();
  if (!trimmed) {
    return { decision: 'allow', dangerous: false };
  }

  // 1. Check for obfuscated base64/hex decode piped into shell
  if (isBase64OrHexDecodePipe(trimmed)) {
    return {
      decision: 'ask',
      dangerous: true,
      reason: 'Obfuscated base64/hex decode execution piped to shell interpreter'
    };
  }

  // 2. Check piped remote script execution before pipeline splitting
  if (/\b(?:curl|wget|fetch)\b[\s\S]*?\|\s*(?:sh|bash|zsh|powershell|cmd|eval)\b/i.test(trimmed)) {
    return {
      decision: 'ask',
      dangerous: true,
      reason: 'Piped remote script execution'
    };
  }

  // 3. Split compound commands across ;, &&, ||, |, and newlines (if not already sub-analyzing)
  const subCommands = splitCompoundCommands(trimmed);
  if (subCommands.length > 1) {
    let hasAsk = false;
    let askReason: string | undefined;

    for (const sub of subCommands) {
      const evalRes = classifyCommandSecurity(sub, depth + 1);
      if (evalRes.decision === 'deny') {
        return evalRes; // Unconditional DENY in any pipeline branch denies entire chain
      }
      if (evalRes.decision === 'ask') {
        hasAsk = true;
        askReason = evalRes.reason;
      }
    }

    if (hasAsk) {
      return { decision: 'ask', dangerous: true, reason: askReason || 'Compound command contains high-risk operation' };
    }
    return { decision: 'allow', dangerous: false };
  }

  // 3. Unconditional DENY list: Truly prohibited commands that must NEVER execute
  if (isDestructiveRmOrRemoveItem(trimmed)) {
    return {
      decision: 'deny',
      dangerous: true,
      reason: 'Command is prohibited by critical security blocklist: destructive recursive deletion targeting root/home/wildcard'
    };
  }
  for (const pattern of DEFAULT_BLOCKED_COMMANDS) {
    if (pattern.test(trimmed)) {
      return {
        decision: 'deny',
        dangerous: true,
        reason: `Command is prohibited by critical security blocklist: ${pattern}`
      };
    }
  }

  // 4. Inspect Command Substitutions: $(...), `...`, <(...), >(...)
  const substitutions = extractCommandSubstitutions(trimmed);
  if (substitutions.length > 0) {
    for (const sub of substitutions) {
      const innerEval = classifyCommandSecurity(sub, depth + 1);
      if (innerEval.decision === 'deny') {
        return {
          decision: 'deny',
          dangerous: true,
          reason: `Command substitution contains prohibited command: ${innerEval.reason}`
        };
      }
    }
    return {
      decision: 'ask',
      dangerous: true,
      reason: 'Command utilizes dynamic subshell / command substitution'
    };
  }

  // 5. Inspect Inline Script Evaluators (e.g. bash -c "...", node -e "...")
  const inlineScripts = extractInlineScripts(trimmed);
  if (inlineScripts.length > 0) {
    for (const script of inlineScripts) {
      const innerEval = classifyCommandSecurity(script, depth + 1);
      if (innerEval.decision === 'deny') {
        return {
          decision: 'deny',
          dangerous: true,
          reason: `Inline interpreter payload is prohibited: ${innerEval.reason}`
        };
      }
    }
    return {
      decision: 'ask',
      dangerous: true,
      reason: 'Inline script execution flag (-c / -e) requires approval'
    };
  }

  // 6. ASK list: High-risk command patterns that require explicit user approval
  const dangerousPatterns = [
    { pattern: /\b(rm|del|rd|rmdir|remove-item|ri|erase)\b/i, reason: 'File deletion command' },
    { pattern: /\bfind\b[^\r\n]*\s-delete\b/i, reason: 'Recursive find -delete command' },
    { pattern: /\bgit\s+(reset\s+--hard|clean\s+-fd|push\s+(?:[^\r\n]*\s)?(?:-f|--force)(?:\s|$))/i, reason: 'Destructive Git operation' },
    { pattern: /\bdd\b[^\r\n]*\bof=/i, reason: 'Low-level dd write operation' },
    { pattern: /\b(chmod|chown|attrib)\b/i, reason: 'Permission/Attribute modification' },
    { pattern: /\b(curl|wget)\b.*\|\s*(sh|bash|powershell|pwsh|cmd)/i, reason: 'Piped remote script execution' },
    { pattern: /\b(npm\s+publish|pnpm\s+publish|yarn\s+publish)\b/i, reason: 'Package publish operation' },
    { pattern: /\b(?:powershell|pwsh)(?:\.exe)?\b[\s\S]*?\s-(?:encodedcommand|enc|ec)\b/i, reason: 'Encoded PowerShell command execution' },
    { pattern: /\b(?:iex|invoke-expression)\b/i, reason: 'Dynamic expression evaluation (iex/Invoke-Expression)' },
  ];

  for (const item of dangerousPatterns) {
    if (item.pattern.test(trimmed)) {
      return { decision: 'ask', dangerous: true, reason: item.reason };
    }
  }

  return { decision: 'allow', dangerous: false };
}

/**
 * Checks whether a command string is deemed dangerous or requires high-level confirmation.
 * Preserves backwards compatibility while utilizing explicit security classification.
 */
export function isDangerousCommand(command: string): CommandSecurityEvaluation {
  return classifyCommandSecurity(command);
}

/**
 * Normalizes a URL hostname for SSRF checks:
 * trims, lowercases, strips surrounding IPv6 brackets, strips IPv6 zone IDs, and removes trailing dots.
 */
function normalizeHostname(rawHostname: string): string {
  let host = rawHostname.trim().toLowerCase();
  if (host.startsWith('[') && host.endsWith(']')) {
    host = host.slice(1, -1);
  }
  // Strip IPv6 zone identifier (e.g. fe80::1%eth0 or fe80::1%25eth0)
  const pctIdx = host.indexOf('%');
  if (pctIdx !== -1 && host.includes(':')) {
    host = host.slice(0, pctIdx);
  }
  // Strip trailing FQDN dot(s)
  while (host.endsWith('.')) {
    host = host.slice(0, -1);
  }
  return host;
}

/**
 * Expands any valid IPv6 address (compressed, expanded, or trailing dotted-quad IPv4)
 * into exactly eight 16-bit numeric hextets.
 */
function parseIpv6ToHextets(ip: string): number[] | null {
  if (!ip.includes(':')) return null;

  let working = ip;
  const lastColon = working.lastIndexOf(':');
  const tail = working.slice(lastColon + 1);
  if (net.isIPv4(tail)) {
    const octets = tail.split('.').map(Number);
    if (octets.length !== 4 || octets.some(n => isNaN(n) || n < 0 || n > 255)) return null;
    const hi = ((octets[0] << 8) | octets[1]).toString(16);
    const lo = ((octets[2] << 8) | octets[3]).toString(16);
    working = `${working.slice(0, lastColon + 1)}${hi}:${lo}`;
  }

  const doubleColonParts = working.split('::');
  if (doubleColonParts.length > 2) return null;

  const left = doubleColonParts[0] ? doubleColonParts[0].split(':') : [];
  const right = doubleColonParts.length === 2 && doubleColonParts[1] ? doubleColonParts[1].split(':') : [];

  let groups: string[];
  if (doubleColonParts.length === 2) {
    const missing = 8 - (left.length + right.length);
    if (missing < 1) return null;
    groups = [...left, ...Array(missing).fill('0'), ...right];
  } else {
    if (left.length !== 8) return null;
    groups = left;
  }

  const hextets: number[] = [];
  for (const g of groups) {
    if (!/^[0-9a-f]{1,4}$/i.test(g)) return null;
    hextets.push(parseInt(g, 16));
  }
  return hextets.length === 8 ? hextets : null;
}

function hextetsToIpv4(hi: number, lo: number): string {
  return `${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`;
}

/**
 * Checks whether an IP address belongs to loopback, private, link-local, or reserved ranges.
 */
export function isPrivateOrBlockedIp(ipStr: string): boolean {
  const ip = normalizeHostname(ipStr);

  if (net.isIPv4(ip)) {
    const parts = ip.split('.').map(Number);
    if (parts.length !== 4 || parts.some(n => isNaN(n) || n < 0 || n > 255)) {
      return true; // Malformed IPv4
    }
    const [b0, b1, b2, b3] = parts;

    // 0.0.0.0/8 (Current network)
    if (b0 === 0) return true;
    // 10.0.0.0/8 (Private)
    if (b0 === 10) return true;
    // 127.0.0.0/8 (Loopback)
    if (b0 === 127) return true;
    // 100.64.0.0/10 (Carrier grade NAT)
    if (b0 === 100 && b1 >= 64 && b1 <= 127) return true;
    // 169.254.0.0/16 (Link local / Cloud metadata)
    if (b0 === 169 && b1 === 254) return true;
    // 172.16.0.0/12 (Private)
    if (b0 === 172 && b1 >= 16 && b1 <= 31) return true;
    // 192.0.0.0/24 (IETF Protocol Assignments)
    if (b0 === 192 && b1 === 0 && b2 === 0) return true;
    // 192.0.2.0/24 (TEST-NET-1)
    if (b0 === 192 && b1 === 0 && b2 === 2) return true;
    // 192.168.0.0/16 (Private)
    if (b0 === 192 && b1 === 168) return true;
    // 198.51.100.0/24 (TEST-NET-2)
    if (b0 === 198 && b1 === 51 && b2 === 100) return true;
    // 203.0.113.0/24 (TEST-NET-3)
    if (b0 === 203 && b1 === 0 && b2 === 113) return true;
    // 224.0.0.0/4 (Multicast)
    if (b0 >= 224 && b0 <= 239) return true;
    // 240.0.0.0/4 (Reserved)
    if (b0 >= 240) return true;
    // 255.255.255.255 (Broadcast)
    if (b0 === 255 && b1 === 255 && b2 === 255 && b3 === 255) return true;

    return false;
  }

  if (net.isIPv6(ip)) {
    const h = parseIpv6ToHextets(ip);
    if (!h) return true; // Fail closed on unparseable IPv6

    const isAllZeroPrefix = h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0 && h[4] === 0;

    // :: (Unspecified) and ::1 (Loopback)
    if (isAllZeroPrefix && h[5] === 0 && h[6] === 0 && (h[7] === 0 || h[7] === 1)) return true;
    // ::ffff:0:0/96 (IPv4-mapped IPv6 — handles both dotted-quad and hex forms)
    if (isAllZeroPrefix && h[5] === 0xffff) {
      return isPrivateOrBlockedIp(hextetsToIpv4(h[6], h[7]));
    }
    // ::/96 (Deprecated IPv4-compatible IPv6)
    if (isAllZeroPrefix && h[5] === 0) {
      return isPrivateOrBlockedIp(hextetsToIpv4(h[6], h[7]));
    }
    // 64:ff9b::/96 (NAT64 well-known prefix embedding IPv4)
    if (h[0] === 0x0064 && h[1] === 0xff9b && h[2] === 0 && h[3] === 0 && h[4] === 0 && h[5] === 0) {
      return isPrivateOrBlockedIp(hextetsToIpv4(h[6], h[7]));
    }
    // 64:ff9b:1::/48 (NAT64 local-use)
    if (h[0] === 0x0064 && h[1] === 0xff9b && h[2] === 0x0001) return true;
    // 100::/64 (Discard-only)
    if (h[0] === 0x0100 && h[1] === 0 && h[2] === 0 && h[3] === 0) return true;
    // 2001:db8::/32 (Documentation)
    if (h[0] === 0x2001 && h[1] === 0x0db8) return true;
    // 2002::/16 (6to4 embedding IPv4)
    if (h[0] === 0x2002) {
      return isPrivateOrBlockedIp(hextetsToIpv4(h[1], h[2]));
    }
    // fc00::/7 (Unique local)
    if ((h[0] & 0xfe00) === 0xfc00) return true;
    // fe80::/10 (Link-local)
    if ((h[0] & 0xffc0) === 0xfe80) return true;
    // fec0::/10 (Deprecated site-local)
    if ((h[0] & 0xffc0) === 0xfec0) return true;
    // ff00::/8 (Multicast)
    if ((h[0] & 0xff00) === 0xff00) return true;

    return false;
  }

  return false;
}

/**
 * Audits a URL against static SSRF targets (localhost, link-local, private ranges, cloud metadata).
 */
export function isSsrfSafeUrl(rawUrl: string): { safe: boolean; reason?: string } {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return { safe: false, reason: 'Malformed URL' };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { safe: false, reason: `Unsupported protocol: ${parsed.protocol}` };
  }

  const hostname = normalizeHostname(parsed.hostname);

  // Localhost checks
  if (
    hostname === 'localhost' ||
    hostname.endsWith('.localhost') ||
    hostname === '127.0.0.1' ||
    hostname === '::1' ||
    hostname === '0.0.0.0'
  ) {
    return { safe: false, reason: 'SSRF Protection: Requests to localhost and loopback interfaces are blocked.' };
  }

  // Cloud metadata services
  if (
    hostname === '169.254.169.254' || // AWS / GCP / Azure metadata IP
    hostname === 'metadata.google.internal' ||
    hostname === 'metadata'
  ) {
    return { safe: false, reason: 'SSRF Protection: Requests to cloud metadata endpoints are strictly blocked.' };
  }

  // Direct IP checks (bracket-stripped for IPv6)
  if (net.isIP(hostname) && isPrivateOrBlockedIp(hostname)) {
    return { safe: false, reason: `SSRF Protection: Requests to private/reserved IP "${hostname}" are blocked.` };
  }

  return { safe: true };
}

export interface SsrfValidationResult {
  safe: boolean;
  reason?: string;
  resolvedAddresses?: Array<{ address: string; family: number }>;
}

/**
 * Validates a URL against SSRF, resolving DNS to check actual destination IP addresses.
 * Returns the verified resolved addresses so callers can pin socket connections and prevent DNS rebinding.
 */
export async function validateSsrfSafeUrl(rawUrl: string): Promise<SsrfValidationResult> {
  // 1. Static validation
  const staticCheck = isSsrfSafeUrl(rawUrl);
  if (!staticCheck.safe) {
    return staticCheck;
  }

  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return { safe: false, reason: 'Malformed URL' };
  }

  const hostname = normalizeHostname(parsed.hostname);

  // 2. Direct IP check (bracket-stripped for IPv6)
  const ipFamily = net.isIP(hostname);
  if (ipFamily) {
    if (isPrivateOrBlockedIp(hostname)) {
      return { safe: false, reason: `SSRF Protection: Direct access to private/reserved IP "${hostname}" is blocked.` };
    }
    return { safe: true, resolvedAddresses: [{ address: hostname, family: ipFamily }] };
  }

  // 3. DNS Resolution check (resolves all A and AAAA records)
  try {
    const records = await dns.lookup(hostname, { all: true, verbatim: true });
    if (!records || records.length === 0) {
      return { safe: false, reason: `DNS resolution failed for hostname "${hostname}".` };
    }

    for (const record of records) {
      if (isPrivateOrBlockedIp(record.address)) {
        return {
          safe: false,
          reason: `SSRF Protection: Hostname "${hostname}" resolves to blocked IP address (${record.address}).`
        };
      }
    }

    return {
      safe: true,
      resolvedAddresses: records.map(r => ({ address: r.address, family: r.family }))
    };
  } catch (err: any) {
    return { safe: false, reason: `DNS lookup failed for "${hostname}": ${err.message}` };
  }
}
