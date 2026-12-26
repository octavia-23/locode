import type { ToolDefinition } from '../types.js';

export class InvalidToolArguments extends Error {}

export interface ArgumentRecoveryResult {
  ok: boolean;
  args?: Record<string, unknown>;
  recovered: boolean;
  repairs: string[];
  error?: InvalidToolArguments;
  reason?: string;
}

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

// Only restore JSON escaping inside strings. Never infer missing code, quotes,
// keys or braces from a truncated call, or change apostrophes in source code.
function escapeControls(text: string): string {
  let quoted = false;
  let escaped = false;
  let out = '';
  for (const ch of text) {
    if (escaped) {
      escaped = false;
      out += ch;
      continue;
    }
    if (quoted && ch === '\\') {
      escaped = true;
      out += ch;
      continue;
    }
    if (ch === '"') {
      quoted = !quoted;
      out += ch;
      continue;
    }
    if (quoted) {
      const code = ch.charCodeAt(0);
      if (code < 0x20) {
        if (ch === '\n') out += '\\n';
        else if (ch === '\r') out += '\\r';
        else if (ch === '\t') out += '\\t';
        else out += '\\u' + code.toString(16).padStart(4, '0');
        continue;
      }
    }
    out += ch;
  }
  return out;
}

// Removes trailing commas immediately before '}' or ']' outside string literals.
function stripTrailingCommas(text: string): { text: string; changed: boolean } {
  let quoted = false;
  let escaped = false;
  let changed = false;
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (escaped) {
      escaped = false;
      out += ch;
      continue;
    }
    if (quoted && ch === '\\') {
      escaped = true;
      out += ch;
      continue;
    }
    if (ch === '"') {
      quoted = !quoted;
      out += ch;
      continue;
    }
    if (!quoted && ch === ',') {
      let j = i + 1;
      while (j < text.length && (text[j] === ' ' || text[j] === '\t' || text[j] === '\n' || text[j] === '\r')) {
        j++;
      }
      if (j < text.length && (text[j] === '}' || text[j] === ']')) {
        changed = true;
        continue;
      }
    }
    out += ch;
  }
  return { text: out, changed };
}

// Extracts an embedded markdown JSON fence or a single unambiguous top-level JSON object.
function extractSingleJsonObject(text: string): { text: string; repair: string } | null {
  const fenceMatch = /```(?:json)?\s*([\s\S]*?)\s*```/i.exec(text);
  if (fenceMatch && fenceMatch[1].trim().startsWith('{')) {
    return { text: fenceMatch[1].trim(), repair: 'stripped_markdown_fence' };
  }

  // Locate balanced top-level {...} spans outside strings. Only accept if exactly one exists.
  let quoted = false;
  let escaped = false;
  let depth = 0;
  let start = -1;
  const spans: Array<{ start: number; end: number }> = [];

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (quoted && ch === '\\') {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      quoted = !quoted;
      continue;
    }
    if (quoted) continue;
    if (ch === '{') {
      if (depth === 0) start = i;
      depth++;
    } else if (ch === '}' && depth > 0) {
      depth--;
      if (depth === 0 && start !== -1) {
        spans.push({ start, end: i + 1 });
        start = -1;
      }
    }
  }

  if (depth === 0 && spans.length === 1) {
    const slice = text.slice(spans[0].start, spans[0].end);
    if (slice !== text) {
      return { text: slice, repair: 'extracted_single_object' };
    }
  }
  return null;
}

function hasUnsafeKeys(obj: unknown, depth = 0): boolean {
  if (!obj || typeof obj !== 'object' || depth > 8) return false;
  if (Array.isArray(obj)) {
    return obj.some(item => hasUnsafeKeys(item, depth + 1));
  }
  for (const key of Object.keys(obj as Record<string, unknown>)) {
    if (UNSAFE_KEYS.has(key)) return true;
    if (hasUnsafeKeys((obj as Record<string, unknown>)[key], depth + 1)) return true;
  }
  return false;
}

function hasNonFiniteNumber(value: unknown, depth = 0): boolean {
  if (depth > 32) return false;
  if (typeof value === 'number') return !Number.isFinite(value);
  if (!value || typeof value !== 'object') return false;
  if (Array.isArray(value)) {
    return value.some(item => hasNonFiniteNumber(item, depth + 1));
  }
  for (const v of Object.values(value as Record<string, unknown>)) {
    if (hasNonFiniteNumber(v, depth + 1)) return true;
  }
  return false;
}

/**
 * Splits a string containing one or more consecutive top-level JSON objects
 * (optionally separated by whitespace) into their exact raw object substrings.
 *
 * Strictly safe:
 * - Tracks string literals, backslash escapes, and nested braces in O(n).
 * - Validates every segment with strict JSON.parse (rejecting NaN, Infinity,
 *   trailing commas, unquoted keys, and non-object values).
 * - Returns null on empty, truncated, unbalanced, non-object, or extra-token input.
 * - Never invents or auto-closes missing quotes, braces, or brackets.
 */
export function splitTopLevelJsonObjects(text: string): string[] | null {
  if (typeof text !== 'string') return null;
  const trimmed = text.trim();
  if (!trimmed || trimmed[0] !== '{' || trimmed[trimmed.length - 1] !== '}') {
    return null;
  }

  let quoted = false;
  let escaped = false;
  let depth = 0;
  let start = -1;
  const parts: string[] = [];

  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (quoted) {
      if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        quoted = false;
      }
      continue;
    }
    if (depth === 0) {
      if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
        continue;
      }
      if (ch === '{') {
        start = i;
        depth = 1;
        continue;
      }
      return null;
    }
    if (ch === '"') {
      quoted = true;
    } else if (ch === '{') {
      depth++;
    } else if (ch === '}') {
      depth--;
      if (depth === 0) {
        parts.push(trimmed.slice(start, i + 1));
        start = -1;
      }
    }
  }

  if (quoted || escaped || depth !== 0 || parts.length === 0) {
    return null;
  }

  for (const part of parts) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(part);
    } catch {
      return null;
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    if (hasNonFiniteNumber(parsed)) {
      return null;
    }
  }

  return parts;
}

function validateValueAgainstSchema(
  value: unknown,
  schema: { type?: string; enum?: unknown[]; items?: any; properties?: Record<string, any>; required?: string[] } | undefined,
  fieldPath: string
): string | null {
  if (!schema) return null;
  const type = schema.type;
  if (type === 'array') {
    if (!Array.isArray(value)) return `Expected array for ${fieldPath}.`;
    if (schema.items) {
      for (let i = 0; i < value.length; i++) {
        const err = validateValueAgainstSchema(value[i], schema.items, `${fieldPath}[${i}]`);
        if (err) return err;
      }
    }
  } else if (type === 'integer') {
    if (typeof value !== 'number' || !Number.isInteger(value)) return `Expected integer for ${fieldPath}.`;
  } else if (type === 'number') {
    if (typeof value !== 'number' || !Number.isFinite(value)) return `Expected finite number for ${fieldPath}.`;
  } else if (type === 'string' || type === 'boolean') {
    if (typeof value !== type) return `Expected ${type} for ${fieldPath}.`;
  } else if (type === 'object') {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return `Expected object for ${fieldPath}.`;
    const record = value as Record<string, unknown>;
    for (const reqKey of schema.required ?? []) {
      if (!Object.hasOwn(record, reqKey)) return `Missing required field ${fieldPath}.${reqKey}.`;
    }
    if (schema.properties) {
      for (const [k, v] of Object.entries(record)) {
        const propErr = validateValueAgainstSchema(v, schema.properties[k], `${fieldPath}.${k}`);
        if (propErr) return propErr;
      }
    }
  }

  if (Array.isArray(schema.enum) && schema.enum.length > 0 && !schema.enum.includes(value)) {
    return `Invalid enum value for ${fieldPath}.`;
  }
  return null;
}

/**
 * Parses and validates tool arguments with strictly safe, non-inventive JSON recovery.
 * Never fabricates missing keys, quotes, braces, or code. Always enforces schema types,
 * required fields, enum values, finite numbers, and prototype-pollution guards.
 */
export function recoverToolArguments(
  name: string,
  raw: unknown,
  tools: ToolDefinition[]
): ArgumentRecoveryResult {
  const tool = tools.find(t => t.name === name);
  if (!tool) {
    const error = new InvalidToolArguments('The requested tool is unavailable.');
    return { ok: false, recovered: false, repairs: [], error, reason: 'unknown_tool' };
  }

  const invalid = (reason: string, detail?: string): ArgumentRecoveryResult => {
    const error = new InvalidToolArguments(
      detail || `Invalid arguments for ${name}. Supply one complete JSON object matching its schema.`
    );
    return { ok: false, recovered: false, repairs: [], error, reason };
  };

  let value: unknown = raw;
  const repairs: string[] = [];

  if (typeof raw === 'string') {
    let text = raw.trim();
    if (!text) return invalid('empty_input');

    // Strip full-string markdown fence first
    const fullFence = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(text);
    if (fullFence) {
      text = fullFence[1].trim();
      repairs.push('stripped_markdown_fence');
    }

    const tryParse = (candidate: string): { ok: boolean; value?: unknown } => {
      try {
        return { ok: true, value: JSON.parse(candidate) };
      } catch {
        return { ok: false };
      }
    };

    let parsed = tryParse(text);

    // Attempt 1: Escape literal control chars inside JSON strings
    if (!parsed.ok) {
      const escaped = escapeControls(text);
      if (escaped !== text) {
        parsed = tryParse(escaped);
        if (parsed.ok) repairs.push('escaped_control_chars');
      }
    }

    // Attempt 2: Strip trailing commas outside strings (+ control escaping)
    if (!parsed.ok) {
      const stripped = stripTrailingCommas(text);
      if (stripped.changed) {
        parsed = tryParse(stripped.text);
        if (parsed.ok) {
          repairs.push('removed_trailing_commas');
        } else {
          const escapedAndStripped = escapeControls(stripped.text);
          parsed = tryParse(escapedAndStripped);
          if (parsed.ok) {
            repairs.push('removed_trailing_commas', 'escaped_control_chars');
          }
        }
      }
    }

    // Attempt 3: Extract a single unambiguous JSON object surrounded by brief prose/fence
    if (!parsed.ok) {
      const extracted = extractSingleJsonObject(text);
      if (extracted) {
        parsed = tryParse(extracted.text);
        if (parsed.ok) {
          repairs.push(extracted.repair);
        } else {
          const escaped = escapeControls(extracted.text);
          const stripped = stripTrailingCommas(escaped);
          parsed = tryParse(stripped.text);
          if (parsed.ok) {
            repairs.push(extracted.repair);
            if (escaped !== extracted.text) repairs.push('escaped_control_chars');
            if (stripped.changed) repairs.push('removed_trailing_commas');
          }
        }
      }
    }

    if (!parsed.ok) {
      const glued = splitTopLevelJsonObjects(text);
      if (glued && glued.length > 1) {
        return invalid(
          'multiple_objects',
          `Invalid arguments for ${name}. Multiple JSON objects received; supply exactly one complete JSON object.`
        );
      }
      return invalid('malformed_json');
    }
    value = parsed.value;
  }

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return invalid('not_an_object');
  }

  // Prototype-pollution safety guard (check raw JSON parsed objects via Object.keys and own prop descriptors)
  if (typeof raw === 'string') {
    if (/"(?:__proto__|constructor|prototype)"\s*:/.test(raw)) {
      return invalid('unsafe_key', `Invalid arguments for ${name}. Unsafe property name rejected.`);
    }
  }
  if (hasUnsafeKeys(value)) {
    return invalid('unsafe_key', `Invalid arguments for ${name}. Unsafe property name rejected.`);
  }

  const args = value as Record<string, unknown>;

  if (
    name === 'edit_file' &&
    typeof args.target_content === 'string' &&
    args.target_content === args.replacement_content
  ) {
    return invalid(
      'identical_edit',
      'Identical edit. Copy the original target_content from the file. Put the change only in replacement_content.'
    );
  }

  for (const key of tool.parameters.required ?? []) {
    if (!Object.hasOwn(args, key)) {
      return invalid('missing_required_field');
    }
  }

  for (const [key, arg] of Object.entries(args)) {
    const schema = tool.parameters.properties?.[key];
    const err = validateValueAgainstSchema(arg, schema, key);
    if (err) {
      return invalid('schema_type_mismatch');
    }
  }

  return {
    ok: true,
    args,
    recovered: repairs.length > 0,
    repairs
  };
}

export function parseToolArguments(name: string, raw: unknown, tools: ToolDefinition[]): Record<string, unknown> {
  const result = recoverToolArguments(name, raw, tools);
  if (!result.ok || !result.args) {
    throw result.error || new InvalidToolArguments(`Invalid arguments for ${name}. Supply one complete JSON object matching its schema.`);
  }
  return result.args;
}
