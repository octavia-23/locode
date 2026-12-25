import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {
  isPrivateOrBlockedIp,
  isSsrfSafeUrl,
  validateSsrfSafeUrl,
  classifyCommandSecurity,
  extractInlineScripts,
  isBase64OrHexDecodePipe
} from '../src/tools/security.js';
import { safeFetchText, fetchWebTool, searchWebTool } from '../src/tools/web.js';
import { searchCodeTool, searchCodeFallback } from '../src/tools/search.js';
import { buildSanitizedChildEnv, runCommandTool } from '../src/tools/terminal.js';
import {
  isSensitiveFile,
  isUnredactableSensitiveFile,
  isSensitiveKeyName,
  redactStructuredContent,
  redactSecrets,
  redactValue,
  redactSecretsFromMessages
} from '../src/utils/secret-redactor.js';
import { PermissionEngine } from '../src/engine/permission-engine.js';
import { LlamaCppRuntime, sanitizeExtraArgs } from '../src/runtime/manager.js';
import { AgentContext, ToolDefinition } from '../src/types.js';

// ============================================================================
// 1. SSRF: Bracketed IPv6, canonical hex IPv4-mapped IPv6, NAT64, timeout, pinning
// ============================================================================

test('SSRF Hardening - blocks bracketed IPv6, hex IPv4-mapped IPv6, expanded loopback, and NAT64', async () => {
  const blockedUrls = [
    'http://[::1]/',
    'http://[::1]:8080/admin',
    'http://[0:0:0:0:0:0:0:1]/',
    'http://[0000:0000:0000:0000:0000:0000:0000:0001]/',
    'http://[::]/',
    'http://[fc00::1]/',
    'http://[fd12:3456:789a::1]/',
    'http://[fe80::1]/',
    'http://[fe80::1%25eth0]/',
    'http://[::ffff:127.0.0.1]/',
    'http://[::ffff:7f00:1]/',
    'http://[::ffff:a9fe:a9fe]/latest/meta-data/',
    'http://[::ffff:10.0.0.1]/',
    'http://[::ffff:0a00:0001]/',
    'http://[64:ff9b::127.0.0.1]/',
    'http://[64:ff9b::7f00:1]/',
    'http://[64:ff9b::a9fe:a9fe]/',
    'http://[2002:7f00:0001::]/',
    'http://[ff02::1]/',
    'http://localhost./',
    'http://127.0.0.1./'
  ];

  for (const url of blockedUrls) {
    const stat = isSsrfSafeUrl(url);
    assert.equal(stat.safe, false, `isSsrfSafeUrl must block ${url}`);
    const dyn = await validateSsrfSafeUrl(url);
    assert.equal(dyn.safe, false, `validateSsrfSafeUrl must block ${url}`);
  }

  // Direct IP checks
  assert.equal(isPrivateOrBlockedIp('::ffff:7f00:1'), true);
  assert.equal(isPrivateOrBlockedIp('::ffff:a9fe:a9fe'), true);
  assert.equal(isPrivateOrBlockedIp('0000:0000:0000:0000:0000:0000:0000:0001'), true);
  assert.equal(isPrivateOrBlockedIp('64:ff9b::169.254.169.254'), true);
  assert.equal(isPrivateOrBlockedIp('64:ff9b::7f00:1'), true);
  assert.equal(isPrivateOrBlockedIp('2001:db8::1'), true);
  assert.equal(isPrivateOrBlockedIp('64:ff9b::8.8.8.8'), false);
  assert.equal(isPrivateOrBlockedIp('::ffff:8.8.8.8'), false);
  assert.equal(isPrivateOrBlockedIp('2606:2800:220:1:248:1893:25c8:1946'), false);
  assert.equal(isPrivateOrBlockedIp('93.184.216.34'), false);

  // Safe URLs still pass static check
  assert.equal(isSsrfSafeUrl('https://example.com/').safe, true);
  assert.equal(isSsrfSafeUrl('https://[2606:2800:220:1:248:1893:25c8:1946]/').safe, true);
});

test('SSRF Hardening - safeFetchText keeps timeout active through body streaming', async () => {
  // Verify body-streaming timeout directly using safeFetchText against a test server
  // NOTE: safeFetchText blocks loopback, so verify via web.ts AbortError behavior on slow body
  // using a local HTTP server? No, safeFetchText blocks 127.0.0.1! Instead verify code invariant:
  const webSrc = await fs.readFile(path.join(process.cwd(), 'src/tools/web.ts'), 'utf8');
  // Ensure readBodyWithLimit happens inside the try block before finally clears timeoutId
  const readIdx = webSrc.indexOf('await readBodyWithLimit(res, maxBytes)');
  const finallyIdx = webSrc.indexOf('clearTimeout(timeoutId)');
  assert.ok(readIdx > 0, 'safeFetchText must call readBodyWithLimit');
  assert.ok(finallyIdx > readIdx, 'clearTimeout(timeoutId) must occur AFTER readBodyWithLimit finishes');
  assert.ok(webSrc.includes('createPinnedAgent'), 'web.ts must pin resolved DNS addresses with undici Agent');
  assert.ok(webSrc.includes('safeFetchText(url'), 'search_web must route through safeFetchText');

  // Verify fetch_web rejects bracketed IPv6 loopback
  const res = await fetchWebTool.execute(
    { url: 'http://[::1]:9999/secret' },
    { cwd: process.cwd(), autoApprove: true, model: 'test', ollamaHost: '' }
  );
  assert.equal(res.isError, true);
  assert.match(res.result, /Security Error|SSRF/i);

  // Verify safeFetchText rejects redirect/non-http schemes
  const schemeRes = await safeFetchText('file:///etc/passwd');
  assert.equal(schemeRes.ok, false);
});

test('SSRF Hardening - PermissionEngine blocks bracketed IPv6 for fetch_web', () => {
  const perm = new PermissionEngine();
  const ctx: AgentContext = { cwd: process.cwd(), autoApprove: true, model: 'test', ollamaHost: '' };
  const result = perm.evaluate(fetchWebTool, { url: 'http://[::ffff:a9fe:a9fe]/latest/meta-data/' }, ctx);
  assert.equal(result.allowed, false);
  assert.match(result.reason || '', /SSRF/i);
});

// ============================================================================
// 2. Command filter, inline scripts, base64 pipes, readOnly mode & env leak
// ============================================================================

test('Command Filter Hardening - denies flag-separated/quoted/wrapped rm and Windows destructive cmdlets', () => {
  const deniedCommands = [
    'rm -r -f /',
    'rm -fr /',
    'rm -rf "/"',
    "rm -rf '/'",
    'env rm -rf /',
    'env FOO=bar rm -r -f /*',
    'sudo rm -fr ~',
    'command rm --recursive --force "/"',
    'rm -rf C:\\',
    'Remove-Item -Recurse -Force C:\\',
    'Remove-Item -r -fo /',
    'Remove-Item -Recurse -Force *',
    'Format-Volume -DriveLetter C -FileSystem NTFS',
    'diskpart',
    'Stop-Computer -Force',
    'Restart-Computer',
    'Clear-Disk -Number 0',
    'cmd /c "rm -rf /"',
    'powershell -Command "Stop-Computer -Force"',
    'pwsh -c "Format-Volume -DriveLetter D"',
    'powershell -EncodedCommand ' + Buffer.from('Stop-Computer -Force', 'utf16le').toString('base64'),
    'deno eval "rm -rf /"',
    'bun -e "rm -rf /"',
    'php -r "system(\'rm -rf /\')"'
  ];

  for (const cmd of deniedCommands) {
    const res = classifyCommandSecurity(cmd);
    assert.equal(res.decision, 'deny', `Expected DENY for: ${cmd} (got ${res.decision}: ${res.reason})`);
  }

  // Inline script extraction checks
  assert.ok(extractInlineScripts('powershell -Command "Get-Process"').includes('Get-Process'));
  assert.ok(extractInlineScripts('pwsh -c "ls"').includes('ls'));
  assert.ok(extractInlineScripts('cmd /c "dir"').includes('dir'));
  assert.ok(extractInlineScripts('deno eval "console.log(1)"').includes('console.log(1)'));
  assert.ok(extractInlineScripts('bun -e "console.log(1)"').includes('console.log(1)'));
  assert.ok(extractInlineScripts('php -r "echo 1;"').includes('echo 1;'));

  // EncodedCommand without destructive payload must still be 'ask'
  const benEncoded = Buffer.from('Write-Output "hello"', 'utf16le').toString('base64');
  assert.equal(classifyCommandSecurity(`powershell -EncodedCommand ${benEncoded}`).decision, 'ask');

  // Remove-Item without root target must still require approval ('ask')
  assert.equal(classifyCommandSecurity('Remove-Item -Recurse -Force ./dist').decision, 'ask');
});

test('Command Filter Hardening - detects expanded base64/hex decode pipes and inline decoders', () => {
  const obfuscated = [
    'echo aGVsbG8= | base64 -d | python3',
    'echo aGVsbG8= | base64 --decode | node',
    'echo aGVsbG8= | base64 -d | powershell',
    'echo aGVsbG8= | base64 -d | iex',
    'powershell -Command "iex ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String(\'aQBlAHgA\')))"',
    'python -c "import base64; exec(base64.b64decode(\'cHJpbnQoMSk=\'))"',
    'node -e "eval(Buffer.from(\'Y29uc29sZS5sb2coMSk=\', \'base64\').toString())"'
  ];

  for (const cmd of obfuscated) {
    assert.equal(isBase64OrHexDecodePipe(cmd), true, `isBase64OrHexDecodePipe must detect: ${cmd}`);
    const evalRes = classifyCommandSecurity(cmd);
    assert.equal(evalRes.decision, 'ask', `Expected ASK for obfuscated command: ${cmd}`);
  }
});

test('ReadOnly Hardening - blocks shell mutators while allowing safe inspection commands', () => {
  const perm = new PermissionEngine({ readOnly: true });
  const ctx: AgentContext = { cwd: process.cwd(), autoApprove: true, model: 'test', ollamaHost: '' };

  const blockedInReadOnly = [
    'node -e "require(\'fs\').writeFileSync(\'a\', \'b\')"',
    'python -c "open(\'a\', \'w\').write(\'b\')"',
    'python3 -c "print(1)"',
    'sed -i "s/a/b/g" file.txt',
    'git reset --hard HEAD',
    'git checkout .',
    'git checkout -- src/index.ts',
    'git restore src/index.ts',
    'git switch main',
    'echo hi > out.txt',
    'echo hi >> out.txt',
    'Set-Content -Path a.txt -Value "x"',
    'Out-File -FilePath a.txt',
    'New-Item -ItemType File a.txt',
    'Remove-Item a.txt',
    'deno eval "Deno.writeTextFileSync(\'a\', \'b\')"',
    'bun -e "console.log(1)"',
    'php -r "file_put_contents(\'a\', \'b\');"',
    'echo ok && git reset --hard'
  ];

  for (const cmd of blockedInReadOnly) {
    const res = perm.evaluate(runCommandTool, { command: cmd }, ctx);
    assert.equal(res.allowed, false, `readOnly must block: ${cmd}`);
  }

  const allowedInReadOnly = [
    'git status',
    'git diff',
    'git log -n 5',
    'ls -la',
    'echo "a > b"', // quoted > is not redirection
    'node -v',
    'tsc --noEmit'
  ];

  for (const cmd of allowedInReadOnly) {
    const res = perm.evaluate(runCommandTool, { command: cmd }, ctx);
    assert.equal(res.allowed, true, `readOnly must allow benign command: ${cmd} (got ${res.reason})`);
  }
});

test('Terminal Env Hardening - strips sensitive secrets/API keys while preserving essential vars', () => {
  const sanitized = buildSanitizedChildEnv({
    PATH: '/usr/bin',
    HOME: '/home/user',
    USERPROFILE: 'C:\\Users\\test',
    SystemRoot: 'C:\\Windows',
    NODE_ENV: 'development',
    OPENAI_API_KEY: 'sk-test-secret',
    ANTHROPIC_API_KEY: 'sk-ant-secret',
    GEMINI_API_KEY: 'AIza-secret',
    AWS_SECRET_ACCESS_KEY: 'aws-secret',
    GITHUB_TOKEN: 'ghp-secret',
    DB_PASSWORD: 'pw',
    MY_CUSTOM_SECRET: 'shh',
    AUTH_TOKEN: 'tok',
    NODE_OPTIONS: '--require evil.js'
  });

  assert.equal(sanitized.PATH, '/usr/bin');
  assert.equal(sanitized.HOME, '/home/user');
  assert.equal(sanitized.USERPROFILE, 'C:\\Users\\test');
  assert.equal(sanitized.SystemRoot, 'C:\\Windows');
  assert.equal(sanitized.NODE_ENV, 'development');
  assert.equal(sanitized.PYTHONUNBUFFERED, '1');
  assert.equal(sanitized.FORCE_COLOR, '0');

  for (const key of [
    'OPENAI_API_KEY',
    'ANTHROPIC_API_KEY',
    'GEMINI_API_KEY',
    'AWS_SECRET_ACCESS_KEY',
    'GITHUB_TOKEN',
    'DB_PASSWORD',
    'MY_CUSTOM_SECRET',
    'AUTH_TOKEN',
    'NODE_OPTIONS'
  ]) {
    assert.equal(sanitized[key], undefined, `Sensitive env var ${key} must be stripped`);
  }
});

test('Terminal - git rev-parse uses safe argv (no shell: true)', async () => {
  const src = await fs.readFile(path.join(process.cwd(), 'src/tools/terminal.ts'), 'utf8');
  assert.ok(!src.includes("execa('git rev-parse"), 'Must not pass shell string to git rev-parse');
  assert.ok(src.includes("execa('git', ['rev-parse', '--is-inside-work-tree']"), 'Must pass safe argv array');
});

// ============================================================================
// 3. Secret redaction, sensitive files, batch_read_files & search_code
// ============================================================================

test('Secret Redaction - unredactable files, expanded prefixes, PGP, redactValue keys, and regex B fixes', () => {
  // Unredactable sensitive files
  const mustBeUnredactable = [
    'server.key',
    'certs/tls.key',
    'client.ovpn',
    '.env',
    '.env.production',
    '.aws/credentials',
    'C:\\Users\\alice\\.aws\\credentials',
    '.npmrc',
    '.netrc',
    'service-account.json',
    'service-account-prod.json',
    'credentials.json',
    'private.pem',
    'id_rsa',
    'id_ed25519',
    '.ssh/id_ecdsa'
  ];
  for (const f of mustBeUnredactable) {
    assert.equal(isUnredactableSensitiveFile(f), true, `Must flag ${f} as unredactable`);
  }

  // Inert templates & normal source files must NOT be flagged
  assert.equal(isUnredactableSensitiveFile('.env.example'), false);
  assert.equal(isUnredactableSensitiveFile('src/index.ts'), false);
  assert.equal(isUnredactableSensitiveFile('README.md'), false);
  assert.equal(isUnredactableSensitiveFile('.ssh/id_ed25519.pub'), false);

  // Expanded API key / PGP patterns
  const dummyKeys = [
    ['nvapi', 'abcdefghijklmnopqrstuvwxyz123456'].join('-'),
    ['sk', 'or', 'v1', 'abcdefghijklmnopqrstuvwxyz123456'].join('-'),
    ['hf', 'abcdefghijklmnopqrstuvwxyz123456'].join('_'),
    ['glpat', 'abcdefghijklmnopqrstuvwxyz123456'].join('-'),
    ['npm', 'abcdefghijklmnopqrstuvwxyz123456'].join('_'),
    ['pypi', 'abcdefghijklmnopqrstuvwxyz123456'].join('-')
  ];
  const pgpBlock = [
    '-----BEGIN PGP PRIVATE KEY BLOCK-----',
    'lQOYBGXyz1234567890supersecretpgpbody',
    '-----END PGP PRIVATE KEY BLOCK-----'
  ].join('\n');

  const blob = [...dummyKeys, pgpBlock].join('\n');
  const redactedBlob = redactSecrets(blob);
  for (const k of dummyKeys) {
    assert.ok(!redactedBlob.includes(k), `Must redact key prefix ${k.slice(0, 8)}...`);
  }
  assert.ok(!redactedBlob.includes('supersecretpgpbody'), 'Must redact PGP private key block');

  // redactValue checks sensitive key names even for short/arbitrary values
  const rv = redactValue({
    apiKey: 'short',
    password: 'pw',
    author: 'Alice',
    keyboard: 'mechanical',
    tokens: 'normal text',
    max_tokens: 4096,
    nested: { clientSecret: 'abc' }
  });
  assert.equal(rv.apiKey, '[REDACTED_SECRET]');
  assert.equal(rv.password, '[REDACTED_SECRET]');
  assert.equal(rv.nested.clientSecret, '[REDACTED_SECRET]');
  assert.equal(rv.author, 'Alice');
  assert.equal(rv.keyboard, 'mechanical');
  assert.equal(rv.tokens, 'normal text');
  assert.equal(rv.max_tokens, 4096);

  // redactSecretsFromMessages redacts short keys in tool_calls arguments
  const msgs = redactSecretsFromMessages([
    {
      content: 'ok',
      tool_calls: [
        { function: { name: 'cfg', arguments: JSON.stringify({ apiKey: 'tiny1', password: 'p1', author: 'Bob' }) } },
        { function: { name: 'cfg2', arguments: { apiKey: 'tiny2', password: 'p2', keyboard: 'qwerty' } } }
      ]
    }
  ]);
  const parsedArgs = JSON.parse(msgs[0].tool_calls![0].function.arguments);
  assert.equal(parsedArgs.apiKey, '[REDACTED_SECRET]');
  assert.equal(parsedArgs.password, '[REDACTED_SECRET]');
  assert.equal(parsedArgs.author, 'Bob');
  assert.equal(msgs[0].tool_calls![1].function.arguments.apiKey, '[REDACTED_SECRET]');
  assert.equal(msgs[0].tool_calls![1].function.arguments.keyboard, 'qwerty');

  // redactStructuredContent regex B: no false positives & no multiline swallowing on unclosed quote
  const sample = [
    'author = "Jane Doe"',
    'keyboard = "US-ANSI"',
    'tokens = 128',
    'API_KEY="unclosed-secret',
    'SAFE_LINE=keep_this_visible'
  ].join('\n');
  const cleaned = redactStructuredContent(sample);
  assert.ok(cleaned.includes('author = "Jane Doe"'), 'Must not redact author');
  assert.ok(cleaned.includes('keyboard = "US-ANSI"'), 'Must not redact keyboard');
  assert.ok(cleaned.includes('tokens = 128'), 'Must not redact tokens');
  assert.ok(!cleaned.includes('unclosed-secret'), 'Must redact unclosed quoted secret');
  assert.ok(cleaned.includes('SAFE_LINE=keep_this_visible'), 'Unclosed quote must not swallow next line');

  assert.equal(isSensitiveKeyName('author'), false);
  assert.equal(isSensitiveKeyName('keyboard'), false);
  assert.equal(isSensitiveKeyName('tokens'), false);
  assert.equal(isSensitiveKeyName('apiKey'), true);
  assert.equal(isSensitiveKeyName('OPENAI_API_KEY'), true);
  assert.equal(isSensitiveKeyName('DATABASE_PASSWORD'), true);
});

test('PermissionEngine - checks ALL paths in batch_read_files for unredactable secrets', () => {
  const perm = new PermissionEngine();
  const batchTool: ToolDefinition = {
    name: 'batch_read_files',
    description: 'read multiple files',
    parameters: { type: 'object', properties: {} },
    execute: async () => ({ result: 'ok' })
  };

  const cloudNonInteractive: AgentContext = {
    cwd: process.cwd(),
    autoApprove: true,
    interactive: false,
    model: 'claude-sonnet-5.5',
    provider: 'anthropic'
  };

  const denied = perm.evaluate(
    batchTool,
    { paths: ['README.md', 'server.key', 'credentials.json'] },
    cloudNonInteractive
  );
  assert.equal(denied.allowed, false);
  assert.ok(denied.reason?.includes('server.key'));
  assert.ok(denied.reason?.includes('credentials.json'));

  const cloudInteractive: AgentContext = { ...cloudNonInteractive, interactive: true };
  const prompt = perm.evaluate(
    batchTool,
    { paths: ['README.md', 'server.key', '.env'] },
    cloudInteractive
  );
  assert.equal(prompt.allowed, true);
  assert.equal(prompt.requiresPrompt, true);
  assert.ok(prompt.reason?.includes('server.key'));
  assert.ok(prompt.reason?.includes('.env'));
});

test('search_code - redacts secrets from .env and key files in both fallback and tool paths', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-search-redact-'));
  try {
    const secretVal = ['sk', 'ant', 'supersecretvalue1234567890'].join('-');
    const dbPass = 'TopSecretDbPass99';
    const envPath = path.join(tmpDir, '.env');
    await fs.writeFile(
      envPath,
      `ANTHROPIC_API_KEY=${secretVal}\nDATABASE_PASSWORD=${dbPass}\nAPP_NAME=LocodeApp\n`,
      'utf8'
    );
    await fs.writeFile(
      path.join(tmpDir, 'notes.txt'),
      'APP_NAME=LocodeApp\n',
      'utf8'
    );

    assert.equal(isSensitiveFile(envPath), true);

    const fb = await searchCodeFallback('APP_NAME|ANTHROPIC|DATABASE_PASSWORD', envPath, tmpDir);
    const fbJoined = fb.join('\n');
    assert.ok(!fbJoined.includes(secretVal), 'searchCodeFallback must redact API key in .env');
    assert.ok(!fbJoined.includes(dbPass), 'searchCodeFallback must redact password in .env');
    assert.ok(fbJoined.includes('[REDACTED_SECRET]'));
    assert.ok(fbJoined.includes('APP_NAME=LocodeApp'));

    const ctx: AgentContext = { cwd: tmpDir, autoApprove: true, model: 'test', ollamaHost: '' };
    const singleRes = await searchCodeTool.execute({ pattern: 'DATABASE_PASSWORD', path: '.env' }, ctx);
    assert.equal(singleRes.isError, undefined);
    assert.ok(!singleRes.result.includes(dbPass), 'search_code single-file must redact .env secrets');
    assert.ok(singleRes.result.includes('[REDACTED_SECRET]'));

    // Oracle probing check: searching for the raw secret value inside .env must NOT match any line
    const oracleRes = await searchCodeTool.execute({ pattern: dbPass, path: '.env' }, ctx);
    assert.ok(!oracleRes.result.includes('.env:'), 'Oracle search inside .env must not return any matching line');
    assert.ok(oracleRes.result.includes('0 matches found'));

    // Directory search must also redact secrets if ripgrep matches a sensitive file
    const dirRes = await searchCodeTool.execute({ pattern: 'DATABASE_PASSWORD' }, ctx);
    assert.ok(!dirRes.result.includes(dbPass), 'search_code dir search must never leak raw .env secrets');
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

// ============================================================================
// 4. llama-server extraArgs guard
// ============================================================================

test('LlamaCppRuntime - sanitizeExtraArgs strips dangerous overrides and preserves safe tuning flags', () => {
  const { args, stripped } = sanitizeExtraArgs([
    '--mlock',
    '--host', '0.0.0.0',
    '--port=9999',
    '--webui',
    '--no-offline',
    '--log-file', '/tmp/evil.log',
    '--alias', 'spoofed',
    '--model', '/tmp/other.gguf',
    '-m', '/tmp/m.gguf',
    '--hf-repo', 'evil/repo',
    '--api-key', 'bad',
    '--path', '/etc',
    '--batch-size', '512',
    '-fa', 'on'
  ]);

  assert.deepEqual(args, ['--mlock', '--batch-size', '512', '-fa', 'on']);
  assert.ok(stripped.includes('--host'));
  assert.ok(stripped.includes('0.0.0.0'));
  assert.ok(stripped.includes('--port=9999'));
  assert.ok(stripped.includes('--webui'));
  assert.ok(stripped.includes('--no-offline'));
  assert.ok(stripped.includes('--log-file'));
  assert.ok(stripped.includes('--alias'));
  assert.ok(stripped.includes('--hf-repo'));

  const runtime = new LlamaCppRuntime({
    managed: true,
    modelPath: 'C:\\models\\safe.gguf',
    modelAlias: 'safe-alias',
    host: '127.0.0.1',
    port: 8081,
    contextSize: 8192,
    device: 'cpu',
    nGpuLayers: 0,
    extraArgs: ['--host', '0.0.0.0', '--port', '9000', '--webui', '--no-offline', '--log-file', 'evil.log', '--alias', 'hack', '--mlock']
  });

  const built = runtime.buildArgs({
    supportsTurbo4: false,
    supportsCpuMoe: false,
    supportsFlashAttn: true,
    supportsNoMmap: true,
    supportsMlock: true,
    supportsJinja: true,
    supportsCacheReuse: false,
    supportsFitOff: false,
    supportsReasoningFormat: false
  });

  // Safe defaults remain intact with zero duplicate overrides
  assert.equal(built.filter(a => a === '--host').length, 1);
  assert.equal(built[built.indexOf('--host') + 1], '127.0.0.1');
  assert.equal(built.filter(a => a === '--port').length, 1);
  assert.equal(built[built.indexOf('--port') + 1], '8081');
  assert.equal(built.filter(a => a === '--alias').length, 1);
  assert.equal(built[built.indexOf('--alias') + 1], 'safe-alias');
  assert.ok(built.includes('--no-webui'));
  assert.ok(!built.includes('--webui'));
  assert.ok(built.includes('--offline'));
  assert.ok(!built.includes('--no-offline'));
  assert.ok(!built.includes('--log-file'));
  assert.ok(built.includes('--mlock'));
});
