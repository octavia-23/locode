/**
 * Secret Redactor Utility
 * Enforces cloud privacy and secret-redaction policies at outgoing request boundaries.
 */

import path from 'node:path';

/**
 * Checks whether a file path points to an inherently sensitive configuration or secret store.
 */
export function isSensitiveFile(filePath: string): boolean {
  if (!filePath || typeof filePath !== 'string') return false;
  const base = path.basename(filePath).toLowerCase();

  // 1. Environment files (.env, .env.local, .env.production, etc.)
  if (base === '.env' || base.startsWith('.env.')) return true;

  // 2. Private key and certificate files
  if (/\.(pem|key|pkcs12|p12|pfx|jks|keystore|kdbx|ovpn|der)$/i.test(base)) return true;
  if (/^id_(rsa|dsa|ecdsa|ed25519)$/i.test(base)) return true;

  // 3. Known credential file basenames
  const sensitiveNames = [
    'credentials.json',
    'client_secret.json',
    'secrets.json',
    'auth.json',
    'token.json',
    'secrets.yaml',
    'secrets.yml',
    'secret.yaml',
    'secret.yml',
    '.npmrc',
    '.netrc',
    '.dockercfg'
  ];
  if (sensitiveNames.includes(base)) return true;
  if (base.startsWith('service-account') || base.startsWith('service_account')) return true;

  // 4. Known secret directory subpaths
  const normalized = filePath.replace(/\\/g, '/').toLowerCase();
  if (
    /(?:^|\/)\.aws\/credentials$/.test(normalized) ||
    /(?:^|\/)\.docker\/config\.json$/.test(normalized) ||
    /(?:^|\/)\.ssh\//.test(normalized) ||
    /(?:^|\/)\.gnupg\//.test(normalized)
  ) return true;

  return false;
}

/**
 * Checks whether a file is an unredactable cryptographic secret or credential store
 * that requires explicit user authorization before cloud transmission.
 */
export function isUnredactableSensitiveFile(filePath: string): boolean {
  if (!filePath || typeof filePath !== 'string') return false;
  const base = path.basename(filePath).toLowerCase();
  const normalized = filePath.replace(/\\/g, '/').toLowerCase();

  // 1. Binary keystores, certificates, VPN configs, and password databases
  if (/\.(pkcs12|p12|pfx|jks|keystore|kdbx|der|ovpn)$/i.test(base)) return true;

  // 2. Raw private key files (including server.key, tls.key, *.key, private/secret/id_ *.pem, SSH keys)
  if (/\.key$/i.test(base)) return true;
  if (/\.pem$/i.test(base) && (base.includes('private') || base.includes('secret') || base.includes('key') || base.startsWith('id_'))) return true;
  if (/^id_(rsa|dsa|ecdsa|ed25519)$/i.test(base)) return true;

  // 3. Environment files (exclude inert templates like .env.example / .env.sample / .env.template)
  if (base === '.env' || (base.startsWith('.env.') && !/\.(example|sample|template|dist)$/i.test(base))) return true;

  // 4. Known high-risk credential files
  if (
    base === '.npmrc' ||
    base === '.netrc' ||
    base === '.dockercfg' ||
    base === 'credentials.json' ||
    base === 'secrets.json' ||
    base.startsWith('service-account') ||
    base.startsWith('service_account') ||
    base.startsWith('client_secret')
  ) {
    return true;
  }

  // 5. Known secret directory subpaths (handles both absolute and relative paths)
  if (
    /(?:^|\/)\.aws\/credentials$/.test(normalized) ||
    /(?:^|\/)\.docker\/config\.json$/.test(normalized) ||
    /(?:^|\/)\.gnupg\//.test(normalized) ||
    (/(?:^|\/)\.ssh\//.test(normalized) && !base.endsWith('.pub'))
  ) {
    return true;
  }

  return false;
}

/**
 * Checks whether a structured property/key name indicates sensitive secret data.
 * Avoids false positives on ordinary words like author, keyboard, tokens, tokenizer, hotkey.
 */
export function isSensitiveKeyName(key: string): boolean {
  if (!key || typeof key !== 'string') return false;
  const k = key.trim();
  // Explicit camelCase / compound credential names anywhere in the key
  if (/(?:secret|password|passwd|passphrase|apikey|api[_-]?key|access[_-]?key|private[_-]?key|signing[_-]?key|encryption[_-]?key|master[_-]?key|secret[_-]?key|client[_-]?secret|auth[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|id[_-]?token|session[_-]?token|session[_-]?id|bearer[_-]?token|credential|credentials|jwt[_-]?secret|db[_-]?pass)/i.test(k)) {
    return true;
  }
  // Exact or segment-delimited sensitive words (prevents matching author/keyboard/tokens/tokenizer)
  if (/(?:^|[_.-])(?:token|auth|salt|bearer|jwt|pwd)(?:$|[_.-])/i.test(k)) {
    return true;
  }
  // Split camelCase boundaries for trailing single-word names like `apiToken` or `userAuth`
  const camelTokens = k.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase().split(/[_.-]+/);
  return camelTokens.some(t => ['token', 'auth', 'secret', 'password', 'passwd', 'passphrase', 'credential', 'credentials', 'apikey', 'salt', 'bearer', 'jwt'].includes(t));
}

// Segment-delimited regex for key=value / .env lines (avoids keyboard, author, tokens, etc.)
const SENSITIVE_KV_KEY_PATTERN =
  '(?:[a-zA-Z0-9_.-]*[_.-])?(?:secret|password|passwd|passphrase|api[_-]?key|apikey|access[_-]?key|private[_-]?key|signing[_-]?key|encryption[_-]?key|master[_-]?key|secret[_-]?key|client[_-]?secret|auth[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|session[_-]?token|session[_-]?id|bearer[_-]?token|token|auth|credential|credentials|jwt|salt)(?:[_.-][a-zA-Z0-9_.-]*)?';
const SENSITIVE_KV_LINE_REGEX = new RegExp(
  `^([ \\t]*(?:export[ \\t]+)?)(${SENSITIVE_KV_KEY_PATTERN})([ \\t]*[:=][ \\t]*)(?:(["'])[^\\r\\n]*?\\4|(["'])[^\\r\\n]*|([^\\r\\n#]+))`,
  'gim'
);

/**
 * Redacts values for sensitive keys in structured JSON or Key-Value text (.env format).
 * Protects credentials without relying solely on known regex prefix patterns.
 */
export function redactStructuredContent(text: string): string {
  if (!text || typeof text !== 'string') return text;

  let result = text;

  // A. Redact JSON objects with sensitive key names
  try {
    const trimmed = text.trim();
    if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
      const parsed = JSON.parse(text);
      const redactNode = (node: any): any => {
        if (Array.isArray(node)) return node.map(redactNode);
        if (node && typeof node === 'object') {
          const res: Record<string, any> = {};
          for (const [k, v] of Object.entries(node)) {
            if (isSensitiveKeyName(k) && typeof v === 'string') {
              res[k] = '[REDACTED_SECRET]';
            } else {
              res[k] = redactNode(v);
            }
          }
          return res;
        }
        return node;
      };
      const cleanObj = redactNode(parsed);
      return JSON.stringify(cleanObj, null, 2);
    }
  } catch {}

  // B. Redact Key-Value / .env assignment lines (single-line safe; no cross-line swallowing)
  result = result.replace(
    SENSITIVE_KV_LINE_REGEX,
    (fullMatch, prefix, keyName, separator) => {
      // Double-check against camelCase / segment-aware key matcher
      if (!isSensitiveKeyName(keyName)) return fullMatch;
      return `${prefix}${keyName}${separator}"[REDACTED_SECRET]"`;
    }
  );

  // C. Redact URL query parameters containing credentials (e.g. ?token=secret&api_key=secret)
  result = result.replace(
    /([?&](?:token|api_key|apikey|secret|password|access_token|auth)=)[^& \r\n"']+/gi,
    '$1[REDACTED_SECRET]'
  );

  return result;
}

/**
 * Redacts content from a sensitive file.
 */
export function redactSensitiveFileContent(filePath: string, content: string): string {
  if (!content) return content;
  // Apply structured parsing first
  let cleaned = redactStructuredContent(content);
  // Apply general secret redaction
  cleaned = redactSecrets(cleaned);
  return cleaned;
}

export function redactSecrets(text: string): string {
  if (!text || typeof text !== 'string') return text;

  let redacted = redactStructuredContent(text);

  // 1. Private keys (PEM & PGP blocks)
  redacted = redacted.replace(
    /-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----/g,
    '[REDACTED_SECRET]'
  );

  // 2. Specific API key patterns
  redacted = redacted.replace(/\b(?:sk|rk)_(?:live|test)_[0-9a-zA-Z]{16,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bsk-ant-[a-zA-Z0-9_\-]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bsk-or-v1-[a-zA-Z0-9]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bsk-(?:proj-)?[a-zA-Z0-9_\-]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bAIza[0-9A-Za-z-_]{35}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bgsk_[a-zA-Z0-9]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bnvapi-[a-zA-Z0-9_\-]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bhf_[a-zA-Z0-9]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bglpat-[a-zA-Z0-9_\-]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bnpm_[a-zA-Z0-9]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bpypi-[a-zA-Z0-9_\-]{20,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\b(?:ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{36,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bgithub_pat_[a-zA-Z0-9_]{50,}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\bxox[baprs]-[0-9a-zA-Z]{10,48}\b/g, '[REDACTED_SECRET]');
  redacted = redacted.replace(/\b(?:AKIA|ABIA|ACCA|ASIA)[0-9A-Z]{16}\b/g, '[REDACTED_SECRET]');

  // 3. Credentialed URLs (postgres://user:pass@host/db, redis://, mongodb+srv://, mysql://, etc.)
  redacted = redacted.replace(
    /\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql|https?):\/\/[^\s:@\/'"]+:)[^\s@\/'"]+(@)/gi,
    '$1[REDACTED_SECRET]$2'
  );

  // 4. Authorization Bearer tokens
  redacted = redacted.replace(/\bBearer\s+[a-zA-Z0-9_\-\.]{15,}\b/gi, 'Bearer [REDACTED_SECRET]');

  // 4. Generic key/token/password assignments (e.g. password = "...", api_key: "...", Password: password = "...")
  redacted = redacted.replace(
    /\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)(?:\s*[:=]\s*(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd))?\s*[:=]\s*(["']?)([^"'\s\r\n,;]{6,})\2/gi,
    (_match, key) => `${key} = "[REDACTED_SECRET]"`
  );

  return redacted;
}

/**
 * Recursively redacts secrets from any value (string, object, array),
 * honoring sensitive property names when redacting objects.
 */
export function redactValue(val: any, keyName?: string): any {
  if (typeof val === 'string') {
    if (keyName && isSensitiveKeyName(keyName) && val.length > 0 && val !== '[REDACTED_SECRET]') {
      return '[REDACTED_SECRET]';
    }
    return redactSecrets(val);
  }
  if (Array.isArray(val)) {
    return val.map(item => redactValue(item));
  }
  if (val && typeof val === 'object') {
    const result: Record<string, any> = {};
    for (const [k, v] of Object.entries(val)) {
      result[k] = redactValue(v, k);
    }
    return result;
  }
  return val;
}

export function redactSecretsFromMessages<T extends { content?: string; tool_calls?: any[] }>(messages: T[]): T[] {
  return messages.map(m => {
    let changed = false;
    let cleanContent = m.content;
    if (typeof m.content === 'string') {
      cleanContent = redactSecrets(m.content);
      if (cleanContent !== m.content) changed = true;
    } else if (Array.isArray(m.content)) {
      cleanContent = (m.content as any[]).map(part => {
        if (typeof part === 'string') return redactSecrets(part);
        if (part && typeof part === 'object') {
          return redactValue(part);
        }
        return part;
      }) as any;
      changed = true;
    }

    let cleanToolCalls = m.tool_calls;
    if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
      cleanToolCalls = m.tool_calls.map(tc => {
        if (!tc?.function?.arguments) return tc;
        let args = tc.function.arguments;
        if (typeof args === 'string') {
          try {
            const parsed = JSON.parse(args);
            const redactedObj = redactValue(parsed);
            return {
              ...tc,
              function: {
                ...tc.function,
                arguments: JSON.stringify(redactedObj)
              }
            };
          } catch {
            return {
              ...tc,
              function: {
                ...tc.function,
                arguments: redactSecrets(args)
              }
            };
          }
        } else if (typeof args === 'object') {
          return {
            ...tc,
            function: {
              ...tc.function,
              arguments: redactValue(args)
            }
          };
        }
        return tc;
      });
      changed = true;
    }

    if (!changed) return m;

    return {
      ...m,
      content: cleanContent,
      tool_calls: cleanToolCalls
    };
  });
}
