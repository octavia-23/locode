import { Agent, setGlobalDispatcher } from 'undici';
import { ChatMessage, ToolDefinition } from '../types.js';
import { ILLMProvider, ChatProviderResponse, ModelCapabilities, ChatOptions } from './types.js';
import { LlamaCppRuntime } from '../runtime/manager.js';
import { LlamaRuntimeConfig } from '../runtime/profiles.js';
import { extractToolCalls } from '../utils/tool-parser.js';
import { InvalidToolArguments, parseToolArguments, splitTopLevelJsonObjects } from './tool-arguments.js';

const TRUNCATED_TOOL_CALL_MESSAGE =
  'Tool call generation was truncated by the output token limit (finish_reason=length).';

function hasCompleteGluedToolCallPayloads(content: string, tools: ToolDefinition[]): boolean {
  const parts = splitTopLevelJsonObjects(content);
  if (!parts || parts.length <= 1) return false;
  const toolNames = new Set(tools.map(t => t.name));
  return parts.every(part => {
    try {
      const obj = JSON.parse(part) as Record<string, unknown>;
      const name = typeof obj?.name === 'string' ? obj.name.trim() : '';
      return Boolean(name && toolNames.has(name));
    } catch {
      return false;
    }
  });
}

function parseGluedToolCallPayloads(
  content: string,
  tools: ToolDefinition[]
): Array<{ id: string; type: 'function'; function: { name: string; arguments: Record<string, unknown> } }> | null {
  const parts = splitTopLevelJsonObjects(content);
  if (!parts || parts.length <= 1) return null;

  const toolNames = new Set(tools.map(t => t.name));
  const calls: Array<{ id: string; type: 'function'; function: { name: string; arguments: Record<string, unknown> } }> = [];

  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (/"(?:__proto__|constructor|prototype)"\s*:/.test(part)) {
      throw new InvalidToolArguments('Invalid tool call payload. Unsafe property name rejected.');
    }
    const envelope = JSON.parse(part) as Record<string, unknown>;
    const rawName = typeof envelope.name === 'string' ? envelope.name.trim() : '';
    if (!rawName || !toolNames.has(rawName)) {
      return null;
    }
    const hasArgsKey =
      Object.hasOwn(envelope, 'arguments') ||
      Object.hasOwn(envelope, 'parameters') ||
      Object.hasOwn(envelope, 'args');
    if (!hasArgsKey) {
      return null;
    }
    const rawArgs = envelope.arguments ?? envelope.parameters ?? envelope.args;
    const parsedArgs = parseToolArguments(rawName, rawArgs, tools);
    calls.push({
      id: `call_${Date.now()}_${i}`,
      type: 'function',
      function: {
        name: rawName,
        arguments: parsedArgs
      }
    });
  }

  return calls;
}

function looksLikeTruncatedGluedJson(content: string): boolean {
  const trimmed = content.trim();
  if (!trimmed.startsWith('{')) return false;
  if (splitTopLevelJsonObjects(trimmed) !== null) return false;
  return /}\s*{/.test(trimmed) || (trimmed.match(/\{\s*"name"\s*:/g)?.length ?? 0) >= 2;
}

function resolveFallbackToolCalls(
  content: string,
  tools: ToolDefinition[],
  stopReason?: string
): { toolCalls: any[]; cleanedContent: string } {
  if (stopReason === 'length') {
    const extracted = extractToolCalls(content);
    if (
      extracted.hasToolCalls ||
      hasCompleteGluedToolCallPayloads(content, tools) ||
      looksLikeTruncatedGluedJson(content)
    ) {
      throw new InvalidToolArguments(TRUNCATED_TOOL_CALL_MESSAGE);
    }
    return { toolCalls: [], cleanedContent: content };
  }

  const glued = parseGluedToolCallPayloads(content, tools);
  if (glued) {
    return { toolCalls: glued, cleanedContent: '' };
  }

  if (looksLikeTruncatedGluedJson(content)) {
    throw new InvalidToolArguments(
      'Truncated or malformed glued JSON tool call payload. No tool ran.'
    );
  }

  const extracted = extractToolCalls(content);
  if (extracted.hasToolCalls) {
    for (const { function: fn } of extracted.toolCalls) {
      fn.arguments = parseToolArguments(fn.name, fn.arguments, tools);
    }
    return { toolCalls: extracted.toolCalls, cleanedContent: extracted.cleanedText };
  }

  return { toolCalls: [], cleanedContent: content };
}

// Ensure unlimited headers/body timeout globally for massive context windows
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

export class LlamaCppTurboQuantProvider implements ILLMProvider {
  private model: string;
  private apiBase: string;
  private runtime: LlamaCppRuntime;
  private numCtx: number;
  private cachedPropsBase?: string;
  private cachedThinkingCaps?: {
    supportsReasoningEffort: boolean;
    effortLevels: string[];
    supportsEnableThinking: boolean;
  };

  constructor(runtime: LlamaCppRuntime, modelAlias: string = 'locode-qwen35b-a3b', numCtx: number = 262144) {
    this.runtime = runtime;
    this.model = modelAlias;
    this.apiBase = runtime.getApiBase();
    this.numCtx = numCtx;
  }

  getRuntime(): LlamaCppRuntime {
    return this.runtime;
  }

  setModel(model: string): void {
    this.model = model;
  }

  getModel(): string {
    return this.model;
  }

  getNumCtx(): number {
    return this.numCtx;
  }

  setNumCtx(numCtx: number): void {
    this.numCtx = numCtx;
    this.runtime.setConfig({ contextSize: numCtx });
  }

  getCapabilities(): ModelCapabilities {
    return {
      supportsToolCalling: true,
      supportsStreaming: true,
      supportsStructuredOutput: false,
      supportsThinking: false,
      supportsUsageReporting: true,
      maxContextTokens: this.numCtx,
      maxOutputTokens: 4096,
      defaultOutputTokens: 4096
    };
  }

  async isHealthy(): Promise<boolean> {
    try {
      const res = await fetch(`${this.runtime.getApiBase()}/models`, {
        signal: AbortSignal.timeout(2000)
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  async getAvailableModels(): Promise<string[]> {
    try {
      const res = await fetch(`${this.runtime.getApiBase()}/models`, {
        signal: AbortSignal.timeout(2000)
      });
      if (!res.ok) return [this.model];
      const data: any = await res.json();
      const ids = (data.data || []).map((m: any) => m.id);
      return ids.length > 0 ? ids : [this.model];
    } catch {
      return [this.model];
    }
  }

  private async getThinkingCaps(): Promise<{
    supportsReasoningEffort: boolean;
    effortLevels: string[];
    supportsEnableThinking: boolean;
  } | undefined> {
    const apiBase = this.runtime.getApiBase();
    if (this.cachedPropsBase === apiBase && this.cachedThinkingCaps) {
      return this.cachedThinkingCaps;
    }
    try {
      const base = apiBase.replace(/\/v1\/?$/, '');
      const res = await fetch(`${base}/props`, { signal: AbortSignal.timeout(1500) });
      if (!res.ok) return undefined;
      const props: any = await res.json();
      const caps = props?.chat_template_caps || {};
      const tpl = typeof props?.chat_template === 'string' ? props.chat_template : '';
      const effortLevels = Array.isArray(caps.reasoning_effort_levels)
        ? caps.reasoning_effort_levels.filter((x: any): x is string => typeof x === 'string')
        : [];
      const info = {
        supportsReasoningEffort: Boolean(caps.supports_reasoning_effort) && effortLevels.length > 0,
        effortLevels,
        supportsEnableThinking:
          tpl.includes('enable_thinking') ||
          tpl.includes('<think>') ||
          Boolean(caps.supports_preserve_reasoning) ||
          effortLevels.length > 0
      };
      this.cachedPropsBase = apiBase;
      this.cachedThinkingCaps = info;
      return info;
    } catch {
      return undefined;
    }
  }

  private async buildThinkingPayload(thinking?: import('./types.js').ChatOptions['thinking']): Promise<Record<string, any>> {
    if (thinking === undefined) return {};
    const caps = await this.getThinkingCaps();
    const disabled =
      thinking === false ||
      (typeof thinking === 'object' && (thinking.type === 'disabled' || thinking.budget_tokens === 0 || thinking.effort === 'none'));
    if (disabled) {
      return caps === undefined || caps.supportsEnableThinking
        ? { chat_template_kwargs: { enable_thinking: false } }
        : {};
    }
    const payload: Record<string, any> = {};
    if (caps === undefined || caps.supportsEnableThinking) {
      payload.chat_template_kwargs = { enable_thinking: true };
    }
    const requestedEffort = typeof thinking === 'object' ? thinking.effort : undefined;
    if (requestedEffort && caps?.supportsReasoningEffort) {
      if (caps.effortLevels.includes(requestedEffort)) {
        payload.reasoning_effort = requestedEffort;
      } else if (requestedEffort === 'max' && caps.effortLevels.includes('high')) {
        payload.reasoning_effort = 'high';
      } else if (requestedEffort === 'minimal' && caps.effortLevels.includes('low')) {
        payload.reasoning_effort = 'low';
      } else if (requestedEffort === 'medium' && caps.effortLevels.includes('low')) {
        payload.reasoning_effort = caps.effortLevels.includes('high') ? 'low' : caps.effortLevels[0];
      }
    }
    return payload;
  }

  async chat(
    messages: ChatMessage[],
    tools: ToolDefinition[],
    onToken?: (token: string) => void,
    options?: import('./types.js').ChatOptions
  ): Promise<ChatProviderResponse> {
    const formattedTools = [...tools]
      .sort((a, b) => a.name.localeCompare(b.name))
      .map(t => ({
        type: 'function',
        function: {
          name: t.name,
          description: t.description,
          parameters: t.parameters
        }
      }));

    const formattedMessages = messages.map(m => {
      const content = m.images && m.images.length > 0
        ? [
            { type: 'text', text: m.content },
            ...m.images.map(img => ({ type: 'image_url', image_url: { url: img.url } }))
          ]
        : m.content;
      const msg: any = { role: m.role, content };
      if (m.tool_calls) msg.tool_calls = m.tool_calls;
      if (m.name) msg.name = m.name;
      if (m.tool_call_id) msg.tool_call_id = m.tool_call_id;
      return msg;
    });

    const startTime = Date.now();
    const endpoint = `${this.runtime.getApiBase()}/chat/completions`;
    const thinkingFields = await this.buildThinkingPayload(options?.thinking);
    const requestTimeout = options?.timeoutMs || 180000;
    const fetchSignal = options?.signal
      ? AbortSignal.any([options.signal, AbortSignal.timeout(requestTimeout)])
      : AbortSignal.timeout(requestTimeout);

    // 1. Streaming support if onToken is provided (primary path in agent loop)
    if (onToken) {
      try {
        const streamResponse = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: this.model,
            messages: formattedMessages,
            tools: formattedTools.length > 0 ? formattedTools : undefined,
            tool_choice: options?.toolChoice,
            temperature: options?.temperature ?? 0.1,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.08,
            presence_penalty: options?.presencePenalty ?? 0.0,
            frequency_penalty: options?.frequencyPenalty ?? 0.0,
            repeat_penalty: options?.repeatPenalty ?? 1.0,
            max_tokens: options?.maxTokens || 4096,
            ...thinkingFields,
            ...(options?.grammar ? { grammar: options.grammar } : {}),
            ...(this.runtime.getConfig().managed ? { cache_prompt: true, id_slot: 0 } : {}),
            stream: true,
            stream_options: { include_usage: true }
          }),
          signal: fetchSignal
        });

        if (streamResponse.ok && streamResponse.body) {
          const reader = streamResponse.body.getReader();
          const decoder = new TextDecoder();
          let fullContent = '';
          let reasoningContent = '';
          const toolCallsAccumulator: Map<number, { id?: string; name: string; arguments: string }> = new Map();
          let usageTokens = { prompt: 0, completion: 0, total: 0 };
          let stopReason: string | undefined;

          let firstTokenTime: number = 0;
          let serverReportedTps: number = 0;
          let serverTimings: {
            prompt_per_second?: number;
            predicted_per_second?: number;
            prompt_ms?: number;
            predicted_ms?: number;
          } | undefined;

          let buffer = '';
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed || !trimmed.startsWith('data:')) continue;
              if (trimmed === 'data: [DONE]') continue;

              try {
                const json = JSON.parse(trimmed.slice(5).trim());
                if (json.timings) {
                  serverTimings = json.timings;
                  if (json.timings.predicted_per_second) {
                    serverReportedTps = json.timings.predicted_per_second;
                  }
                }

                const choice = json.choices?.[0];
                if (choice?.finish_reason) {
                  stopReason = choice.finish_reason;
                }
                const delta = choice?.delta;
                if (delta?.reasoning_content) {
                  if (!firstTokenTime) {
                    firstTokenTime = Date.now();
                  }
                  reasoningContent += delta.reasoning_content;
                  options?.onReasoning?.(delta.reasoning_content);
                }
                if (delta?.content) {
                  if (!firstTokenTime) {
                    firstTokenTime = Date.now();
                  }
                  fullContent += delta.content;
                  if (onToken) onToken(delta.content);
                }

                if (delta?.tool_calls) {
                  if (!firstTokenTime) {
                    firstTokenTime = Date.now();
                  }
                  for (const tc of delta.tool_calls) {
                    const idx = tc.index ?? 0;
                    const existing = toolCallsAccumulator.get(idx) || { id: tc.id, name: '', arguments: '' };
                    if (tc.id) existing.id = tc.id;
                    if (tc.function?.name) existing.name += tc.function.name;
                    if (tc.function?.arguments) {
                      existing.arguments += tc.function.arguments;
                    }
                    toolCallsAccumulator.set(idx, existing);
                  }
                }

                if (json.usage) {
                  usageTokens = {
                    prompt: json.usage.prompt_tokens || 0,
                    completion: json.usage.completion_tokens || 0,
                    total: json.usage.total_tokens || 0
                  };
                }
              } catch {}
            }
          }

          const durationMs = Date.now() - startTime;
          const nativeToolCalls = Array.from(toolCallsAccumulator.values());
          if (stopReason === 'length' && nativeToolCalls.length > 0) {
            throw new InvalidToolArguments(TRUNCATED_TOOL_CALL_MESSAGE);
          }
          const parsedToolCalls = nativeToolCalls.map(tc => {
            const parsedArgs = parseToolArguments(tc.name, tc.arguments, tools);
            return {
              id: tc.id,
              type: 'function',
              function: {
                name: tc.name,
                arguments: parsedArgs
              }
            };
          });

          // Fallback parsing if model returned tool calls inside markdown, tags, or glued JSON envelopes
          let finalToolCalls = parsedToolCalls;
          let cleanedContent = fullContent;
          if (finalToolCalls.length === 0) {
            const fallback = resolveFallbackToolCalls(fullContent, tools, stopReason);
            finalToolCalls = fallback.toolCalls;
            cleanedContent = fallback.cleanedContent;
          } else if (/<(?:tool_call|function|call)/i.test(cleanedContent)) {
            // Strip any leaked tool tags from content
            cleanedContent = cleanedContent
              .replace(/<tool_call>[\s\S]*?<\/tool_call>/gi, '')
              .replace(/<(?:function|call)[=:\s]+[\s\S]*?<\/(?:function|call)>/gi, '')
              .trim();
          }

          const generationMs = firstTokenTime > 0 ? (Date.now() - firstTokenTime) : durationMs;
          const tps = serverReportedTps > 0
            ? serverReportedTps
            : (usageTokens.completion > 0 && generationMs > 0
                ? usageTokens.completion / (generationMs / 1000)
                : 0);
          const prefillMs = firstTokenTime > startTime ? (firstTokenTime - startTime) : 0;
          const rawPrefillTps = serverTimings
            ? (serverTimings.prompt_per_second && Number.isFinite(serverTimings.prompt_per_second) && serverTimings.prompt_per_second > 0
                ? serverTimings.prompt_per_second
                : 0)
            : (usageTokens.prompt > 0 && prefillMs > 0
                ? usageTokens.prompt / (prefillMs / 1000)
                : 0);
          const promptMs = serverTimings?.prompt_ms && serverTimings.prompt_ms > 0
            ? Math.round(serverTimings.prompt_ms)
            : (prefillMs > 0 ? Math.round(prefillMs) : undefined);
          const predictedMs = serverTimings?.predicted_ms && serverTimings.predicted_ms > 0
            ? Math.round(serverTimings.predicted_ms)
            : undefined;

          return {
            content: cleanedContent,
            ...(reasoningContent ? { reasoningContent } : {}),
            tool_calls: finalToolCalls.length > 0 ? finalToolCalls : undefined,
            stopReason,
            usage: {
              promptTokens: usageTokens.prompt,
              completionTokens: usageTokens.completion,
              totalTokens: usageTokens.total || usageTokens.prompt + usageTokens.completion,
              durationMs,
              tokensPerSecond: Math.round(tps * 10) / 10,
              ...(rawPrefillTps > 0 ? { prefillTokensPerSecond: Math.round(rawPrefillTps * 10) / 10 } : {}),
              ...(promptMs !== undefined ? { promptMs } : {}),
              ...(predictedMs !== undefined ? { predictedMs } : {})
            }
          };
        } else if (!streamResponse.ok) {
          const errText = await streamResponse.text();
          throw new Error(`llama-server API error (${streamResponse.status}): ${errText}`);
        }
      } catch (err: any) {
        if (err instanceof InvalidToolArguments) throw err;
        if (options?.signal?.aborted || err.name === 'AbortError' || (err.message && err.message.includes('abort'))) {
          throw err;
        }
        if (err.message && err.message.includes('llama-server API error')) {
          throw err;
        }
        // Fall back to non-streaming if streaming fails
      }
    }

    // 2. Non-streaming fallback call
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: this.model,
        messages: formattedMessages,
        tools: formattedTools.length > 0 ? formattedTools : undefined,
        tool_choice: options?.toolChoice,
        temperature: options?.temperature ?? 0.1,
        top_p: 0.9,
        top_k: 20,
        min_p: 0.08,
        presence_penalty: options?.presencePenalty ?? 0.0,
        frequency_penalty: options?.frequencyPenalty ?? 0.0,
        repeat_penalty: options?.repeatPenalty ?? 1.0,
        max_tokens: options?.maxTokens || 4096,
        ...(options?.grammar ? { grammar: options.grammar } : {}),
        ...(this.runtime.getConfig().managed ? { cache_prompt: true, id_slot: 0 } : {}),
        ...thinkingFields
      }),
      signal: fetchSignal
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`llama-server API error (${response.status}): ${errText}`);
    }

    const data: any = await response.json();
    const durationMs = Date.now() - startTime;

    const choice = data.choices?.[0];
    const message = choice?.message || {};
    const content = message.content || '';
    const reasoningContent = typeof message.reasoning_content === 'string' ? message.reasoning_content : '';
    const stopReason = choice?.finish_reason;
    let toolCalls = message.tool_calls;
    let cleanedContent = content;

    if (toolCalls && Array.isArray(toolCalls) && toolCalls.length > 0) {
      if (stopReason === 'length') {
        throw new InvalidToolArguments(TRUNCATED_TOOL_CALL_MESSAGE);
      }
      toolCalls = toolCalls.map((tc: any) => ({
        ...tc,
        function: {
          ...tc.function,
          arguments: parseToolArguments(tc.function.name, tc.function.arguments, tools)
        }
      }));
      if (/<(?:tool_call|function|call)/i.test(cleanedContent)) {
        cleanedContent = cleanedContent
          .replace(/<tool_call>[\s\S]*?<\/tool_call>/gi, '')
          .replace(/<(?:function|call)[=:\s]+[\s\S]*?<\/(?:function|call)>/gi, '')
          .trim();
      }
    } else {
      const fallback = resolveFallbackToolCalls(content, tools, stopReason);
      toolCalls = fallback.toolCalls;
      cleanedContent = fallback.cleanedContent;
    }

    const promptTokens = data.usage?.prompt_tokens || 0;
    const completionTokens = data.usage?.completion_tokens || 0;
    const totalTokens = data.usage?.total_tokens || promptTokens + completionTokens;
    const serverReportedTps = data.timings?.predicted_per_second || 0;
    const tps = serverReportedTps > 0
      ? serverReportedTps
      : (completionTokens > 0 && durationMs > 0 ? completionTokens / (durationMs / 1000) : 0);
    const rawPrefillTps = data.timings?.prompt_per_second && Number.isFinite(data.timings.prompt_per_second) && data.timings.prompt_per_second > 0
      ? data.timings.prompt_per_second
      : 0;
    const promptMs = data.timings?.prompt_ms && data.timings.prompt_ms > 0
      ? Math.round(data.timings.prompt_ms)
      : undefined;
    const predictedMs = data.timings?.predicted_ms && data.timings.predicted_ms > 0
      ? Math.round(data.timings.predicted_ms)
      : undefined;

    return {
      content: cleanedContent,
      ...(reasoningContent ? { reasoningContent } : {}),
      tool_calls: toolCalls && toolCalls.length > 0 ? toolCalls : undefined,
      stopReason,
      usage: {
        promptTokens,
        completionTokens,
        totalTokens,
        durationMs,
        tokensPerSecond: Math.round(tps * 10) / 10,
        ...(rawPrefillTps > 0 ? { prefillTokensPerSecond: Math.round(rawPrefillTps * 10) / 10 } : {}),
        ...(promptMs !== undefined ? { promptMs } : {}),
        ...(predictedMs !== undefined ? { predictedMs } : {})
      }
    };
  }
}
