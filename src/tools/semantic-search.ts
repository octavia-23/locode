import path from 'node:path';
import type { ToolDefinition } from '../types.js';
import { LocalVectorIndex } from '../agent/vector-index.js';

const indexCache = new Map<string, LocalVectorIndex>();

function getIndexForWorkspace(cwd: string): LocalVectorIndex {
  const key = process.platform === 'win32' ? path.resolve(cwd).toLowerCase() : path.resolve(cwd);
  let idx = indexCache.get(key);
  if (!idx) {
    idx = new LocalVectorIndex(cwd);
    indexCache.set(key, idx);
  }
  return idx;
}

export const semanticSearchTool: ToolDefinition = {
  name: 'semantic_search',
  description:
    'Hybrid local code search (BM25 + offline trigram vector cosine, 0 MB VRAM). Finds relevant functions, classes, and snippets by concept or symbol name.',
  parameters: {
    type: 'object',
    properties: {
      query: {
        type: 'string',
        description: 'Natural language concept or symbol/identifier query.',
      },
      path_prefix: {
        type: 'string',
        description: 'Optional workspace-relative path prefix to restrict results (e.g. "src/agent").',
      },
      limit: {
        type: 'number',
        description: 'Maximum number of matching chunks to return (default: 8, max: 20).',
      },
    },
    required: ['query'],
  },
  needsApproval: false,
  async execute(args, context) {
    const query = typeof args?.query === 'string' ? args.query.trim() : '';
    if (!query) {
      return { result: 'semantic_search requires a non-empty "query" string.', isError: true };
    }
    const rawLimit = typeof args?.limit === 'number' && Number.isFinite(args.limit) ? args.limit : 8;
    const limit = Math.max(1, Math.min(20, Math.floor(rawLimit)));
    const pathPrefix = typeof args?.path_prefix === 'string' ? args.path_prefix.trim() : undefined;

    try {
      const idx = getIndexForWorkspace(context.cwd);
      await idx.indexWorkspace();
      const hits = await idx.search(query, { limit, pathPrefix: pathPrefix || undefined });
      if (hits.length === 0) {
        return { result: `No relevant code chunks found for "${query}".` };
      }

      const formatted = hits.map((h, i) => {
        const sym = h.symbol ? ` (${h.symbol})` : '';
        return `${i + 1}. ${h.path}:${h.startLine}-${h.endLine}${sym} [score=${h.score.toFixed(4)}]\n${h.snippet}`;
      });
      return { result: formatted.join('\n\n') };
    } catch (err: any) {
      return { result: `semantic_search failed: ${err?.message || String(err)}`, isError: true };
    }
  },
};

// Expose readOnly metadata matching TurnExecutor.isReadOnlyTool convention
(semanticSearchTool as ToolDefinition & { isReadOnly: boolean }).isReadOnly = true;
