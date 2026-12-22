import { Agent, fetch as undiciFetch, type Response as UndiciResponse } from 'undici';
import { ToolDefinition } from '../types.js';
import { isPrivateOrBlockedIp, isSsrfSafeUrl, validateSsrfSafeUrl } from './security.js';

const DEFAULT_USER_AGENT =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36';
const DEFAULT_MAX_BYTES = 2 * 1024 * 1024; // 2MB max download
const DEFAULT_MAX_REDIRECTS = 5;
const DEFAULT_TIMEOUT_MS = 15000;

function stripHtml(html: string): string {
  return html
    .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '')
    .replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function createPinnedAgent(resolvedAddresses: Array<{ address: string; family: number }>): Agent {
  const safeAddresses = resolvedAddresses.filter(r => !isPrivateOrBlockedIp(r.address));
  return new Agent({
    connect: {
      lookup(_hostname, options, callback) {
        if (safeAddresses.length === 0) {
          callback(new Error('SSRF Protection: No verified public destination IP available.'), '', 4);
          return;
        }
        const opts = typeof options === 'object' && options !== null ? options : {};
        const reqFamily = typeof options === 'number' ? options : opts.family;
        const candidates = reqFamily === 4 || reqFamily === 6
          ? safeAddresses.filter(r => r.family === reqFamily)
          : safeAddresses;
        const chosen = candidates.length > 0 ? candidates : safeAddresses;
        if (opts.all) {
          (callback as unknown as (err: NodeJS.ErrnoException | null, addresses: Array<{ address: string; family: number }>) => void)(
            null,
            chosen.map(r => ({ address: r.address, family: r.family }))
          );
          return;
        }
        callback(null, chosen[0].address, chosen[0].family);
      }
    }
  });
}

async function readBodyWithLimit(res: UndiciResponse, maxBytes: number): Promise<{ raw: string; truncated: boolean }> {
  const reader = res.body?.getReader();
  if (!reader) {
    const text = await res.text();
    if (Buffer.byteLength(text, 'utf8') > maxBytes) {
      return { raw: text.slice(0, maxBytes), truncated: true };
    }
    return { raw: text, truncated: false };
  }

  const decoder = new TextDecoder();
  let raw = '';
  let receivedBytes = 0;
  let truncated = false;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      receivedBytes += value.byteLength;
      if (receivedBytes > maxBytes) {
        truncated = true;
        const remaining = maxBytes - (receivedBytes - value.byteLength);
        if (remaining > 0) {
          raw += decoder.decode(value.subarray(0, remaining));
        }
        await reader.cancel().catch(() => {});
        break;
      }
      raw += decoder.decode(value, { stream: true });
    }
    if (!truncated) {
      raw += decoder.decode();
    }
  } finally {
    reader.releaseLock();
  }

  return { raw, truncated };
}

export async function safeFetchText(
  rawUrl: string,
  options: { maxBytes?: number; maxRedirects?: number; timeoutMs?: number } = {}
): Promise<{ ok: true; raw: string; truncated: boolean; finalUrl: string } | { ok: false; error: string }> {
  const maxBytes = options.maxBytes ?? DEFAULT_MAX_BYTES;
  const maxRedirects = options.maxRedirects ?? DEFAULT_MAX_REDIRECTS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

  let currentUrl = rawUrl;
  let redirectCount = 0;

  while (redirectCount <= maxRedirects) {
    let parsed: URL;
    try {
      parsed = new URL(currentUrl);
    } catch {
      return { ok: false, error: 'Invalid URL. Must begin with http:// or https://' };
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { ok: false, error: 'Invalid URL. Must begin with http:// or https://' };
    }

    // Validate destination URL and resolve/verify IPs before initiating request
    const check = await validateSsrfSafeUrl(currentUrl);
    if (!check.safe) {
      return {
        ok: false,
        error: `Security Error${redirectCount > 0 ? ' on redirect' : ''}: ${check.reason}`
      };
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(new Error(`Request timed out after ${timeoutMs}ms`)), timeoutMs);
    const dispatcher = check.resolvedAddresses ? createPinnedAgent(check.resolvedAddresses) : undefined;

    try {
      const res = await undiciFetch(currentUrl, {
        headers: { 'User-Agent': DEFAULT_USER_AGENT },
        redirect: 'manual',
        signal: controller.signal,
        dispatcher
      });

      // Handle HTTP redirects manually
      if ([301, 302, 303, 307, 308].includes(res.status)) {
        const location = res.headers.get('location');
        await res.body?.cancel().catch(() => {});
        if (!location) {
          return { ok: false, error: `HTTP redirect (${res.status}) without Location header.` };
        }
        redirectCount++;
        if (redirectCount > maxRedirects) {
          return { ok: false, error: `Exceeded maximum redirect limit of ${maxRedirects}.` };
        }
        currentUrl = new URL(location, currentUrl).href;
        continue;
      }

      if (!res.ok) {
        await res.body?.cancel().catch(() => {});
        return { ok: false, error: `HTTP request failed with status ${res.status}: ${res.statusText}` };
      }

      // Keep timeoutId and pinned dispatcher alive through the ENTIRE body stream read
      const { raw, truncated } = await readBodyWithLimit(res, maxBytes);
      return { ok: true, raw, truncated, finalUrl: currentUrl };
    } finally {
      clearTimeout(timeoutId);
      if (dispatcher) {
        await dispatcher.close().catch(() => {});
      }
    }
  }

  return { ok: false, error: `Exceeded maximum redirect limit of ${maxRedirects}.` };
}

export const fetchWebTool: ToolDefinition = {
  name: 'fetch_web',
  description: 'Fetch content from a webpage URL (e.g. documentation, API references, articles). Returns readable extracted text.',
  parameters: {
    type: 'object',
    properties: {
      url: {
        type: 'string',
        description: 'The HTTP or HTTPS URL to fetch'
      }
    },
    required: ['url']
  },
  needsApproval(args: any) {
    // If URL is flagged or not safe, require approval
    const check = isSsrfSafeUrl(args.url || '');
    return !check.safe;
  },
  async execute(args) {
    try {
      const currentUrl = args.url;
      if (typeof currentUrl !== 'string' || (!currentUrl.startsWith('http://') && !currentUrl.startsWith('https://'))) {
        return { result: 'Invalid URL. Must begin with http:// or https://', isError: true };
      }

      const fetchRes = await safeFetchText(currentUrl, {
        maxBytes: DEFAULT_MAX_BYTES,
        maxRedirects: DEFAULT_MAX_REDIRECTS,
        timeoutMs: DEFAULT_TIMEOUT_MS
      });

      if (!fetchRes.ok) {
        return { result: fetchRes.error, isError: true };
      }

      const raw = fetchRes.truncated
        ? fetchRes.raw + '\n[Response truncated: Exceeded maximum allowed size of 2MB]'
        : fetchRes.raw;

      const clean = stripHtml(raw);

      // Truncate to ~4,000 characters to keep local model context budget safe
      const maxLen = 4000;
      const preview = clean.length > maxLen
        ? clean.slice(0, maxLen) + `\n... [Content truncated at ${maxLen} characters]`
        : clean;

      return { result: `Content fetched from ${args.url}:\n\n${preview}` };
    } catch (err: any) {
      return { result: `Failed to fetch URL: ${err.message}`, isError: true };
    }
  }
};

export const searchWebTool: ToolDefinition = {
  name: 'search_web',
  description: 'Search the live web using DuckDuckGo (no API key required). Returns top search result titles, snippets, and URLs.',
  parameters: {
    type: 'object',
    properties: {
      query: {
        type: 'string',
        description: 'The search query or technical question'
      }
    },
    required: ['query']
  },
  needsApproval: false,
  async execute(args) {
    try {
      const query = encodeURIComponent(args.query);
      const url = `https://html.duckduckgo.com/html/?q=${query}`;

      const fetchRes = await safeFetchText(url, {
        maxBytes: DEFAULT_MAX_BYTES,
        maxRedirects: DEFAULT_MAX_REDIRECTS,
        timeoutMs: DEFAULT_TIMEOUT_MS
      });

      if (!fetchRes.ok) {
        return { result: `Search failed: ${fetchRes.error}`, isError: true };
      }

      const html = fetchRes.raw;

      // Extract results from DuckDuckGo HTML
      const results: Array<{ title: string; snippet: string; link: string }> = [];

      // Regex matches results in DuckDuckGo HTML
      const resultBlockRegex = /<div[^>]+class="[^"]*result__body[^"]*"[^>]*>([\s\S]*?)<\/div>\s*<\/div>/g;
      let blockMatch: RegExpExecArray | null;

      while ((blockMatch = resultBlockRegex.exec(html)) !== null && results.length < 5) {
        const block = blockMatch[1];

        // Extract title & link
        const linkMatch = /<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)<\/a>/i.exec(block);
        // Extract snippet
        const snippetMatch = /<a[^>]+class="result__snippet"[^>]*>(.*?)<\/a>/i.exec(block);

        if (linkMatch) {
          let rawLink = linkMatch[1];
          // DuckDuckGo redirects through /l/?uddg=...
          const uddgMatch = /uddg=([^&]+)/.exec(rawLink);
          if (uddgMatch) {
            try {
              rawLink = decodeURIComponent(uddgMatch[1]);
            } catch {
              continue;
            }
          }

          if (!isSsrfSafeUrl(rawLink).safe) {
            continue;
          }

          results.push({
            title: stripHtml(linkMatch[2]),
            link: rawLink,
            snippet: snippetMatch ? stripHtml(snippetMatch[1]) : ''
          });
        }
      }

      if (results.length === 0) {
        return { result: `No search results found for "${args.query}".` };
      }

      const formatted = results
        .map((r, i) => `${i + 1}. ${r.title}\n   URL: ${r.link}\n   Snippet: ${r.snippet}`)
        .join('\n\n');

      return { result: `Search results for "${args.query}":\n\n${formatted}` };
    } catch (err: any) {
      return { result: `Web search error: ${err.message}`, isError: true };
    }
  }
};
