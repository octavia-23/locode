//! Provider metadata, resolution, and factory construction (`FP-S36`).
//!
//! Faithful port of `src/providers/factory.ts`. Never silently falls back from
//! an explicitly selected local provider to a cloud provider.

use crate::config::{home_dir, identify_provider_from_api_key, load_opencode_config};
use crate::providers::anthropic::AnthropicProvider;
use crate::providers::gemini::GeminiProvider;
use crate::providers::llama_cpp::LlamaCppTurboQuantProvider;
use crate::providers::ollama::OllamaProvider;
use crate::providers::openai_compatible::OpenAICompatibleProvider;
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ModelCapabilities, ModelLimits, ProviderFuture,
    TokenCallback,
};
use crate::runtime::manager::LlamaCppRuntime;
use crate::runtime::profiles::{LlamaRuntimeOverrides, DEFAULT_QWEN_MODEL_ALIAS};
use crate::types::{AgentContext, ChatMessage, ProviderType, ToolDefinitionSchema};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Metadata entry describing a supported provider in [`SUPPORTED_PROVIDERS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedProviderInfo {
    pub name: ProviderType,
    pub default_model: &'static str,
    pub is_cloud: bool,
}

/// Canonical list of supported LLM providers and their default models.
pub const SUPPORTED_PROVIDERS: &[SupportedProviderInfo] = &[
    SupportedProviderInfo {
        name: ProviderType::Gemini,
        default_model: "gemini-3.6-flash",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Anthropic,
        default_model: "claude-sonnet-5.5",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Apinex,
        default_model: "free/deepseek-v4.1-flash",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Openai,
        default_model: "gpt-6.1-sol",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Openrouter,
        default_model: "anthropic/claude-sonnet-5.5",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Groq,
        default_model: "qwen/qwen3.8-27b",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Nim,
        default_model: "deepseek/deepseek-v4.1-flash",
        is_cloud: true,
    },
    SupportedProviderInfo {
        name: ProviderType::Llamacpp,
        default_model: DEFAULT_QWEN_MODEL_ALIAS,
        is_cloud: false,
    },
    SupportedProviderInfo {
        name: ProviderType::Ollama,
        default_model: "qwen3.6:35b-a3b",
        is_cloud: false,
    },
];

/// Concrete provider enum returned by [`build_llm_provider`] so callers can inspect
/// variant-specific details (e.g. `api_base`, `format_api_error`) without downcasting.
pub enum BuiltProvider {
    Gemini(GeminiProvider),
    Anthropic(AnthropicProvider),
    OpenAICompatible(OpenAICompatibleProvider),
    LlamaCpp(LlamaCppTurboQuantProvider),
    Ollama(OllamaProvider),
}

impl LlmProvider for BuiltProvider {
    fn get_model(&self) -> &str {
        match self {
            BuiltProvider::Gemini(p) => p.get_model(),
            BuiltProvider::Anthropic(p) => p.get_model(),
            BuiltProvider::OpenAICompatible(p) => p.get_model(),
            BuiltProvider::LlamaCpp(p) => p.get_model(),
            BuiltProvider::Ollama(p) => p.get_model(),
        }
    }

    fn set_model(&mut self, model: String) {
        match self {
            BuiltProvider::Gemini(p) => p.set_model(model),
            BuiltProvider::Anthropic(p) => p.set_model(model),
            BuiltProvider::OpenAICompatible(p) => p.set_model(model),
            BuiltProvider::LlamaCpp(p) => p.set_model(model),
            BuiltProvider::Ollama(p) => p.set_model(model),
        }
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        match self {
            BuiltProvider::Gemini(p) => p.is_healthy(),
            BuiltProvider::Anthropic(p) => p.is_healthy(),
            BuiltProvider::OpenAICompatible(p) => p.is_healthy(),
            BuiltProvider::LlamaCpp(p) => p.is_healthy(),
            BuiltProvider::Ollama(p) => p.is_healthy(),
        }
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        match self {
            BuiltProvider::Gemini(p) => p.get_available_models(),
            BuiltProvider::Anthropic(p) => p.get_available_models(),
            BuiltProvider::OpenAICompatible(p) => p.get_available_models(),
            BuiltProvider::LlamaCpp(p) => p.get_available_models(),
            BuiltProvider::Ollama(p) => p.get_available_models(),
        }
    }

    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools: &'a [ToolDefinitionSchema],
        on_token: Option<TokenCallback>,
        options: Option<&'a ChatOptions>,
    ) -> ProviderFuture<'a, ChatProviderResponse> {
        match self {
            BuiltProvider::Gemini(p) => p.chat(messages, tools, on_token, options),
            BuiltProvider::Anthropic(p) => p.chat(messages, tools, on_token, options),
            BuiltProvider::OpenAICompatible(p) => p.chat(messages, tools, on_token, options),
            BuiltProvider::LlamaCpp(p) => p.chat(messages, tools, on_token, options),
            BuiltProvider::Ollama(p) => p.chat(messages, tools, on_token, options),
        }
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        match self {
            BuiltProvider::Gemini(p) => p.get_capabilities(),
            BuiltProvider::Anthropic(p) => p.get_capabilities(),
            BuiltProvider::OpenAICompatible(p) => p.get_capabilities(),
            BuiltProvider::LlamaCpp(p) => p.get_capabilities(),
            BuiltProvider::Ollama(p) => p.get_capabilities(),
        }
    }

    fn get_num_ctx(&self) -> Option<u32> {
        match self {
            BuiltProvider::Gemini(p) => p.get_num_ctx(),
            BuiltProvider::Anthropic(p) => p.get_num_ctx(),
            BuiltProvider::OpenAICompatible(p) => p.get_num_ctx(),
            BuiltProvider::LlamaCpp(p) => p.get_num_ctx(),
            BuiltProvider::Ollama(p) => p.get_num_ctx(),
        }
    }

    fn set_num_ctx(&mut self, num_ctx: u32) {
        match self {
            BuiltProvider::Gemini(p) => p.set_num_ctx(num_ctx),
            BuiltProvider::Anthropic(p) => p.set_num_ctx(num_ctx),
            BuiltProvider::OpenAICompatible(p) => p.set_num_ctx(num_ctx),
            BuiltProvider::LlamaCpp(p) => p.set_num_ctx(num_ctx),
            BuiltProvider::Ollama(p) => p.set_num_ctx(num_ctx),
        }
    }

    fn get_model_limits(&self) -> Option<ModelLimits> {
        match self {
            BuiltProvider::Gemini(p) => p.get_model_limits(),
            BuiltProvider::Anthropic(p) => p.get_model_limits(),
            BuiltProvider::OpenAICompatible(p) => p.get_model_limits(),
            BuiltProvider::LlamaCpp(p) => p.get_model_limits(),
            BuiltProvider::Ollama(p) => p.get_model_limits(),
        }
    }
}

static SHARED_LLAMA_RUNTIME: OnceLock<Mutex<Option<Arc<LlamaCppRuntime>>>> = OnceLock::new();

/// Returns the default model ID for `provider`.
pub fn get_default_model_for_provider(provider: ProviderType) -> &'static str {
    SUPPORTED_PROVIDERS
        .iter()
        .find(|p| p.name == provider)
        .map(|p| p.default_model)
        .unwrap_or("qwen3.6:35b-a3b")
}

/// Returns the default context window size for `provider`.
pub fn get_default_context_for_provider(provider: ProviderType) -> u32 {
    match provider {
        ProviderType::Gemini => 1_048_576,
        ProviderType::Anthropic | ProviderType::Apinex => 200_000,
        ProviderType::Groq | ProviderType::Nim | ProviderType::Nvidia => 131_072,
        ProviderType::Openai | ProviderType::Openrouter => 128_000,
        ProviderType::Llamacpp => 262_144,
        ProviderType::Ollama | ProviderType::Lmstudio | ProviderType::Vllm => 8_192,
    }
}

/// Returns `true` when `provider` names a remote cloud API.
pub fn is_cloud_provider(provider: Option<&str>) -> bool {
    let Some(raw) = provider else {
        return false;
    };
    raw.parse::<ProviderType>()
        .is_ok_and(ProviderType::is_cloud)
}

/// Returns or lazily constructs the shared [`LlamaCppRuntime`] instance.
pub fn get_shared_llama_runtime(overrides: Option<LlamaRuntimeOverrides>) -> Arc<LlamaCppRuntime> {
    let cell = SHARED_LLAMA_RUNTIME.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(rt) = guard.as_ref() {
        return Arc::clone(rt);
    }
    let rt = Arc::new(LlamaCppRuntime::new(overrides));
    *guard = Some(Arc::clone(&rt));
    rt
}

/// Resolves the active [`ProviderType`] using a caller-supplied environment lookup.
pub fn resolve_provider_with_env<F>(
    explicit_provider: Option<ProviderType>,
    model: Option<&str>,
    api_key: Option<&str>,
    api_base: Option<&str>,
    env_lookup: F,
) -> ProviderType
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = explicit_provider {
        return p;
    }

    if let Some(from_key) = identify_provider_from_api_key(api_key) {
        return from_key;
    }

    let has_env = |name: &str| env_lookup(name).is_some_and(|v| !v.is_empty());
    let model_lower = model.unwrap_or_default().to_ascii_lowercase();

    if model_lower.starts_with("apinex/")
        || model_lower.starts_with("free/")
        || api_base.is_some_and(|b| b.contains("apinex"))
        || matches!(
            model_lower.as_str(),
            "claude-sonnet-5.5" | "gpt-6.1-sol" | "deepseek-v4.1-flash" | "kimi-k2.8"
        )
    {
        return ProviderType::Apinex;
    }
    if model_lower.starts_with("gemini") {
        return ProviderType::Gemini;
    }
    if model_lower.starts_with("claude") {
        return ProviderType::Anthropic;
    }
    if model_lower.starts_with("nvidia/")
        || model_lower.starts_with("nim/")
        || model_lower.contains("nemotron")
    {
        return ProviderType::Nim;
    }
    if model_lower.starts_with("gpt-")
        || model_lower.starts_with("o1")
        || model_lower.starts_with("o3")
        || model_lower.starts_with("o4")
    {
        return ProviderType::Openai;
    }
    if (model_lower.contains("groq")
        || model_lower.contains("qwen3.8")
        || model_lower.contains("qwen-3.8"))
        && has_env("GROQ_API_KEY")
    {
        return ProviderType::Groq;
    }
    if model_lower.contains('/') || (has_env("OPENROUTER_API_KEY") && !has_env("OPENAI_API_KEY")) {
        return ProviderType::Openrouter;
    }

    if has_env("APINEX_API_KEY") || has_env("APINEX_KEY") {
        return ProviderType::Apinex;
    }
    if has_env("ANTHROPIC_API_KEY") {
        return ProviderType::Anthropic;
    }
    if has_env("GEMINI_API_KEY") || has_env("GOOGLE_API_KEY") {
        return ProviderType::Gemini;
    }
    if has_env("NVIDIA_API_KEY") || has_env("NVAPI_KEY") {
        return ProviderType::Nim;
    }
    if has_env("GROQ_API_KEY") {
        return ProviderType::Groq;
    }
    if has_env("OPENROUTER_API_KEY") {
        return ProviderType::Openrouter;
    }
    if has_env("OPENAI_API_KEY") {
        return ProviderType::Openai;
    }

    ProviderType::Ollama
}

/// Resolves the active [`ProviderType`] from an optional [`AgentContext`] and process env.
pub fn resolve_provider(context: Option<&AgentContext>) -> ProviderType {
    resolve_provider_with_env(
        context.and_then(|c| c.provider),
        context.map(|c| c.model.as_str()),
        context.and_then(|c| c.api_key.as_deref()),
        context.and_then(|c| c.api_base.as_deref()),
        |k| std::env::var(k).ok(),
    )
}

fn normalize_apinex_model(raw: &str) -> String {
    let stripped = raw.strip_prefix("apinex/").unwrap_or(raw);
    match stripped.to_ascii_lowercase().as_str() {
        "gemini" | "gemini-flash" | "gemini-3.8-flash" => "free/gemini-3.8-flash".to_string(),
        "deepseek" | "deepseek-flash" | "deepseek-v4.1-flash" => {
            "free/deepseek-v4.1-flash".to_string()
        }
        _ => stripped.to_string(),
    }
}

/// Builds a concrete [`BuiltProvider`] using caller-supplied env lookup and optional home dir.
pub fn build_llm_provider_with_env<F>(
    context: &AgentContext,
    env_lookup: F,
    home: Option<&std::path::Path>,
) -> BuiltProvider
where
    F: Fn(&str) -> Option<String>,
{
    let provider = context.provider.unwrap_or_else(|| {
        resolve_provider_with_env(
            None,
            Some(context.model.as_str()),
            context.api_key.as_deref(),
            context.api_base.as_deref(),
            &env_lookup,
        )
    });

    let open_code_configs = home
        .and_then(|h| load_opencode_config(h).ok())
        .unwrap_or_default();

    let mut raw_model = if context.model.trim().is_empty() {
        get_default_model_for_provider(provider).to_string()
    } else {
        context.model.clone()
    };
    if provider == ProviderType::Apinex {
        raw_model = normalize_apinex_model(&raw_model);
    }

    let (model_prefix, model_suffix) = match raw_model.split_once('/') {
        Some((p, s)) => (p, s),
        None => ("", raw_model.as_str()),
    };

    let matched_external = if provider != ProviderType::Llamacpp {
        let provider_str = provider.as_str();
        let is_prefix_provider = !model_prefix.is_empty()
            && model_prefix != "free"
            && open_code_configs.iter().any(|c| {
                c.provider_name == model_prefix
                    || c.provider_name.replace('.', "") == model_prefix.replace('.', "")
            });
        open_code_configs
            .iter()
            .find(|c| {
                let model_matches = c.model_id == raw_model
                    || (!model_suffix.is_empty() && c.model_id == model_suffix);
                if !model_matches {
                    return false;
                }
                if context.provider.is_some() {
                    return c.provider_name == provider_str
                        || c.provider_name.replace('.', "") == provider_str.replace('.', "");
                }
                if is_prefix_provider {
                    return c.provider_name == model_prefix
                        || c.provider_name.replace('.', "") == model_prefix.replace('.', "");
                }
                true
            })
            .or_else(|| {
                open_code_configs.iter().find(|c| {
                    context.provider.is_some()
                        && (c.provider_name == provider_str
                            || c.provider_name.replace('.', "") == provider_str.replace('.', ""))
                        && c.provider_name != "llama.cpp"
                        && c.base_url.is_some()
                })
            })
    } else {
        None
    };

    if let Some(ext) = matched_external {
        if let Some(ext_base) = ext.base_url.as_deref() {
            let api_base = context.api_base.as_deref().unwrap_or(ext_base);
            let api_key = context
                .api_key
                .as_deref()
                .or(ext.api_key.as_deref())
                .unwrap_or("not-needed");
            let num_ctx = context
                .num_ctx
                .or_else(|| ext.context_limit.and_then(|v| u32::try_from(v).ok()))
                .unwrap_or_else(|| get_default_context_for_provider(provider));
            return BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                ext.model_id.clone(),
                api_base,
                api_key,
                num_ctx,
                BTreeMap::new(),
            ));
        }
    }

    let model_or_default = |default_model: &str| {
        if context.model.trim().is_empty() {
            default_model.to_string()
        } else {
            context.model.clone()
        }
    };

    match provider {
        ProviderType::Gemini => {
            let model = model_or_default("gemini-3.6-flash");
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty() && !k.starts_with("sk-") && !k.starts_with("gsk_"))
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("GEMINI_API_KEY"))
                .or_else(|| env_lookup("GOOGLE_API_KEY"))
                .unwrap_or_default();
            let valid_base = context
                .api_base
                .as_deref()
                .filter(|b| {
                    !b.contains("anthropic.com")
                        && !b.contains("openai.com")
                        && !b.contains("groq.com")
                        && !b.contains("openrouter.ai")
                })
                .unwrap_or("https://generativelanguage.googleapis.com")
                .to_string();
            let num_ctx = context.num_ctx.unwrap_or(1_048_576);
            BuiltProvider::Gemini(GeminiProvider::new(
                model,
                Some(api_key),
                Some(valid_base),
                num_ctx,
            ))
        }
        ProviderType::Anthropic => {
            let model = model_or_default("claude-sonnet-5.5");
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| {
                    !k.is_empty()
                        && !k.starts_with("AIza")
                        && !k.starts_with("gsk_")
                        && !k.starts_with("sk-proj-")
                })
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("ANTHROPIC_API_KEY"))
                .unwrap_or_default();
            let valid_base = context
                .api_base
                .as_deref()
                .filter(|b| {
                    !b.contains("googleapis.com")
                        && !b.contains("openai.com")
                        && !b.contains("groq.com")
                        && !b.contains("openrouter.ai")
                })
                .unwrap_or("https://api.anthropic.com")
                .to_string();
            let num_ctx = context.num_ctx.unwrap_or(200_000);
            BuiltProvider::Anthropic(AnthropicProvider::new(
                model,
                Some(api_key),
                Some(valid_base),
                num_ctx,
            ))
        }
        ProviderType::Apinex => {
            let model = if context.model.trim().is_empty() {
                "free/deepseek-v4.1-flash".to_string()
            } else {
                normalize_apinex_model(&context.model)
            };
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty() && !k.starts_with("AIza") && !k.starts_with("gsk_"))
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("APINEX_API_KEY"))
                .or_else(|| env_lookup("APINEX_KEY"))
                .unwrap_or_default();
            let api_base = context
                .api_base
                .as_deref()
                .filter(|b| b.contains("apinex"))
                .map(ToString::to_string)
                .or_else(|| env_lookup("APINEX_BASE_URL"))
                .unwrap_or_else(|| "https://api.apinex.bond/v1".to_string());
            let num_ctx = context.num_ctx.unwrap_or(200_000);
            let mut headers = BTreeMap::new();
            headers.insert("User-Agent".to_string(), "Locode/0.1.0".to_string());
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model, api_base, api_key, num_ctx, headers,
            ))
        }
        ProviderType::Openrouter => {
            let model = model_or_default("anthropic/claude-sonnet-5.5");
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| !k.is_empty() && !k.starts_with("AIza") && !k.starts_with("gsk_"))
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("OPENROUTER_API_KEY"))
                .unwrap_or_default();
            let api_base = context
                .api_base
                .as_deref()
                .filter(|b| b.contains("openrouter"))
                .unwrap_or("https://openrouter.ai/api/v1");
            let num_ctx = context.num_ctx.unwrap_or(128_000);
            let mut headers = BTreeMap::new();
            headers.insert(
                "HTTP-Referer".to_string(),
                "https://github.com/locode/locode".to_string(),
            );
            headers.insert("X-Title".to_string(), "Locode".to_string());
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model, api_base, api_key, num_ctx, headers,
            ))
        }
        ProviderType::Groq => {
            let mut model = model_or_default("qwen/qwen3.8-27b");
            if matches!(
                model.as_str(),
                "qwen-3.8-27b" | "qwen 3.8 27b" | "qwen3.8-27b"
            ) {
                model = "qwen/qwen3.8-27b".to_string();
            }
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| {
                    !k.is_empty()
                        && (k.starts_with("gsk_")
                            || (!k.starts_with("sk-") && !k.starts_with("AIza")))
                })
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("GROQ_API_KEY"))
                .unwrap_or_default();
            let api_base = context
                .api_base
                .as_deref()
                .filter(|b| b.contains("groq"))
                .unwrap_or("https://api.groq.com/openai/v1");
            let num_ctx = context.num_ctx.unwrap_or(131_072);
            let mut headers = BTreeMap::new();
            headers.insert("User-Agent".to_string(), "Locode/0.1.0".to_string());
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model, api_base, api_key, num_ctx, headers,
            ))
        }
        ProviderType::Nim | ProviderType::Nvidia => {
            let model = model_or_default("deepseek/deepseek-v4.1-flash");
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| {
                    !k.is_empty()
                        && !k.starts_with("AIza")
                        && !k.starts_with("sk-ant-")
                        && !k.starts_with("gsk_")
                })
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("NVIDIA_API_KEY"))
                .or_else(|| env_lookup("NVAPI_KEY"))
                .unwrap_or_else(|| "not-needed".to_string());
            let api_base = context
                .api_base
                .as_deref()
                .filter(|b| {
                    !b.contains("anthropic.com")
                        && !b.contains("googleapis.com")
                        && !b.contains("groq.com")
                        && !b.contains("openrouter.ai")
                })
                .unwrap_or("https://integrate.api.nvidia.com/v1");
            let num_ctx = context.num_ctx.unwrap_or(131_072);
            let mut headers = BTreeMap::new();
            headers.insert("User-Agent".to_string(), "Locode/0.1.0".to_string());
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model, api_base, api_key, num_ctx, headers,
            ))
        }
        ProviderType::Openai => {
            let model = model_or_default("gpt-6.1-sol");
            let valid_key = context
                .api_key
                .as_deref()
                .filter(|k| {
                    !k.is_empty()
                        && !k.starts_with("AIza")
                        && !k.starts_with("sk-ant-")
                        && !k.starts_with("gsk_")
                })
                .map(ToString::to_string);
            let api_key = valid_key
                .or_else(|| env_lookup("OPENAI_API_KEY"))
                .unwrap_or_else(|| "not-needed".to_string());
            let api_base = context
                .api_base
                .as_deref()
                .filter(|b| {
                    !b.contains("anthropic.com")
                        && !b.contains("googleapis.com")
                        && !b.contains("groq.com")
                })
                .unwrap_or("https://api.openai.com/v1");
            let num_ctx = context.num_ctx.unwrap_or(128_000);
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model,
                api_base,
                api_key,
                num_ctx,
                BTreeMap::new(),
            ))
        }
        ProviderType::Lmstudio | ProviderType::Vllm => {
            let model = model_or_default("local-model");
            let api_base = context
                .api_base
                .as_deref()
                .unwrap_or("http://localhost:1234/v1");
            let num_ctx = context.num_ctx.unwrap_or(32_768);
            BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                model,
                api_base,
                "not-needed",
                num_ctx,
                BTreeMap::new(),
            ))
        }
        ProviderType::Llamacpp => {
            if let Some(base) = context
                .api_base
                .as_deref()
                .map(str::trim)
                .filter(|b| b.starts_with("http://") || b.starts_with("https://"))
            {
                let model = model_or_default("local-model");
                let api_key = context.api_key.as_deref().unwrap_or("not-needed");
                let num_ctx = context.num_ctx.unwrap_or(32_768);
                return BuiltProvider::OpenAICompatible(OpenAICompatibleProvider::new(
                    model,
                    base,
                    api_key,
                    num_ctx,
                    BTreeMap::new(),
                ));
            }
            let runtime = get_shared_llama_runtime(None);
            let ctx = context
                .num_ctx
                .unwrap_or_else(|| runtime.get_config().context_size as u32);
            let model = model_or_default(DEFAULT_QWEN_MODEL_ALIAS);
            BuiltProvider::LlamaCpp(LlamaCppTurboQuantProvider::new(runtime, model, ctx))
        }
        ProviderType::Ollama => {
            let model = model_or_default("qwen3.6:35b-a3b");
            let host = if !context.ollama_host.trim().is_empty() {
                context.ollama_host.clone()
            } else {
                env_lookup("OLLAMA_HOST").unwrap_or_else(|| "http://127.0.0.1:11434".to_string())
            };
            let num_ctx = context.num_ctx.unwrap_or(8_192);
            BuiltProvider::Ollama(OllamaProvider::new(model, Some(host), num_ctx))
        }
    }
}

/// Builds a concrete [`BuiltProvider`] using the current process environment and home dir.
pub fn build_llm_provider(context: &AgentContext) -> BuiltProvider {
    build_llm_provider_with_env(context, |k| std::env::var(k).ok(), home_dir().as_deref())
}

/// Builds a boxed [`LlmProvider`] trait object for `context`.
pub fn create_llm_provider(context: &AgentContext) -> Box<dyn LlmProvider> {
    Box::new(build_llm_provider(context))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{get_api_key_for_provider_from, get_env_key_name_for_provider};

    fn base_ctx(provider: Option<ProviderType>, model: &str) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: ".".to_string(),
            auto_approve: true,
            allow_test_edits: None,
            model: model.to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider,
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: None,
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        }
    }

    #[test]
    fn is_cloud_provider_classifies_all_runtimes() {
        for p in [
            "gemini",
            "anthropic",
            "apinex",
            "openai",
            "openrouter",
            "groq",
            "nim",
            "nvidia",
        ] {
            assert!(is_cloud_provider(Some(p)), "{p} should be cloud");
        }
        for p in ["llamacpp", "ollama", "lmstudio", "vllm"] {
            assert!(!is_cloud_provider(Some(p)), "{p} should be local");
        }
        assert!(!is_cloud_provider(None));
    }

    #[test]
    fn resolve_provider_model_name_override_key_and_env() {
        let no_env = |_: &str| None;
        assert_eq!(
            resolve_provider_with_env(None, Some("gemini-3.8-flash"), None, None, no_env),
            ProviderType::Gemini
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("claude-sonnet-4.6"), None, None, no_env),
            ProviderType::Anthropic
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("nvidia/deepseek-v4.1-flash"), None, None, no_env),
            ProviderType::Nim
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("nim/deepseek-v4.1-flash"), None, None, no_env),
            ProviderType::Nim
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("gpt-6-luna"), None, None, no_env),
            ProviderType::Openai
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("o4-mini"), None, None, no_env),
            ProviderType::Openai
        );
        assert_eq!(
            resolve_provider_with_env(
                None,
                Some("anthropic/claude-sonnet-5.5"),
                None,
                None,
                no_env
            ),
            ProviderType::Openrouter
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("free/deepseek-v4.1-flash"), None, None, no_env),
            ProviderType::Apinex
        );
        assert_eq!(
            resolve_provider_with_env(None, Some("qwen3.6:35b-a3b"), None, None, no_env),
            ProviderType::Ollama
        );

        // Explicit provider always wins — never silently falls back to cloud
        assert_eq!(
            resolve_provider_with_env(
                Some(ProviderType::Llamacpp),
                Some("gpt-6.1-sol"),
                Some("sk-proj-123456"),
                None,
                |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-env".to_string())
            ),
            ProviderType::Llamacpp
        );

        // Key-prefix detection
        assert_eq!(
            resolve_provider_with_env(None, None, Some("AIzaSyTestGeminiKey123456"), None, no_env),
            ProviderType::Gemini
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("sk-ant-api03-test-claude"), None, no_env),
            ProviderType::Anthropic
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("gsk_test_groq_key_12345"), None, no_env),
            ProviderType::Groq
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("sk-or-v1-test-openrouter"), None, no_env),
            ProviderType::Openrouter
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("nvapi-test-nvidia-key"), None, no_env),
            ProviderType::Nim
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("sk-apx-abcdef123456"), None, no_env),
            ProviderType::Apinex
        );
        assert_eq!(
            resolve_provider_with_env(None, None, Some("sk-proj-test-openai-key"), None, no_env),
            ProviderType::Openai
        );

        // Env precedence
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "APINEX_API_KEY").then(|| "sk-apx".to_string())
            }),
            ProviderType::Apinex
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "ANTHROPIC_API_KEY").then(|| "sk-ant".to_string())
            }),
            ProviderType::Anthropic
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "GEMINI_API_KEY").then(|| "AIza".to_string())
            }),
            ProviderType::Gemini
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "GROQ_API_KEY").then(|| "gsk_".to_string())
            }),
            ProviderType::Groq
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "OPENROUTER_API_KEY").then(|| "or-".to_string())
            }),
            ProviderType::Openrouter
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "NVIDIA_API_KEY").then(|| "nvapi-".to_string())
            }),
            ProviderType::Nim
        );
        assert_eq!(
            resolve_provider_with_env(None, None, None, None, |k| {
                (k == "OPENAI_API_KEY").then(|| "sk-".to_string())
            }),
            ProviderType::Openai
        );
    }

    #[test]
    fn build_llm_provider_constructs_expected_variants_and_aliases() {
        let no_env = |_: &str| None;

        let gemini = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("AIza-dummy".to_string()),
                ..base_ctx(Some(ProviderType::Gemini), "gemini-3.8-flash")
            },
            no_env,
            None,
        );
        assert!(matches!(gemini, BuiltProvider::Gemini(_)));
        assert_eq!(gemini.get_model(), "gemini-3.8-flash");

        let anthropic = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("sk-ant-dummy".to_string()),
                ..base_ctx(Some(ProviderType::Anthropic), "claude-sonnet-5.5")
            },
            no_env,
            None,
        );
        assert!(matches!(anthropic, BuiltProvider::Anthropic(_)));
        assert_eq!(anthropic.get_model(), "claude-sonnet-5.5");

        let apinex_ds = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("sk-apx-sample".to_string()),
                ..base_ctx(Some(ProviderType::Apinex), "deepseek")
            },
            no_env,
            None,
        );
        assert_eq!(apinex_ds.get_model(), "free/deepseek-v4.1-flash");
        assert_eq!(apinex_ds.get_num_ctx(), Some(200_000));

        let apinex_gem = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("sk-apx-sample".to_string()),
                ..base_ctx(Some(ProviderType::Apinex), "gemini")
            },
            no_env,
            None,
        );
        assert_eq!(apinex_gem.get_model(), "free/gemini-3.8-flash");

        let groq = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("gsk_dummy".to_string()),
                ..base_ctx(Some(ProviderType::Groq), "qwen3.8-27b")
            },
            no_env,
            None,
        );
        assert!(matches!(groq, BuiltProvider::OpenAICompatible(_)));
        assert_eq!(groq.get_model(), "qwen/qwen3.8-27b");

        let nim = build_llm_provider_with_env(
            &AgentContext {
                api_key: Some("nvapi-dummy".to_string()),
                ..base_ctx(Some(ProviderType::Nim), "")
            },
            no_env,
            None,
        );
        match nim {
            BuiltProvider::OpenAICompatible(ref p) => {
                assert_eq!(p.get_model(), "deepseek/deepseek-v4.1-flash");
                assert_eq!(p.api_base(), "https://integrate.api.nvidia.com/v1");
            }
            _ => panic!("expected OpenAICompatible for nim"),
        }

        let nvidia_local = build_llm_provider_with_env(
            &AgentContext {
                api_base: Some("http://localhost:8000/v1".to_string()),
                ..base_ctx(Some(ProviderType::Nvidia), "deepseek/deepseek-v4.1-flash")
            },
            no_env,
            None,
        );
        match nvidia_local {
            BuiltProvider::OpenAICompatible(ref p) => {
                assert_eq!(p.api_base(), "http://localhost:8000/v1");
            }
            _ => panic!("expected OpenAICompatible for nvidia local"),
        }

        let ollama =
            build_llm_provider_with_env(&base_ctx(Some(ProviderType::Ollama), ""), no_env, None);
        assert!(matches!(ollama, BuiltProvider::Ollama(_)));
        assert_eq!(ollama.get_model(), "qwen3.6:35b-a3b");

        let llamacpp_http = build_llm_provider_with_env(
            &AgentContext {
                api_base: Some("http://127.0.0.1:8080/v1".to_string()),
                ..base_ctx(Some(ProviderType::Llamacpp), "local-gguf")
            },
            no_env,
            None,
        );
        assert!(matches!(llamacpp_http, BuiltProvider::OpenAICompatible(_)));
        assert_eq!(get_env_key_name_for_provider("apinex"), "APINEX_API_KEY");
        assert_eq!(
            get_api_key_for_provider_from("nim", None, |k| {
                (k == "NVAPI_KEY").then(|| "nvapi-alt".to_string())
            })
            .as_deref(),
            Some("nvapi-alt")
        );
    }

    #[tokio::test]
    async fn defaults_and_available_models_without_credentials() {
        assert!(SUPPORTED_PROVIDERS.len() >= 9);
        assert_eq!(
            get_default_model_for_provider(ProviderType::Gemini),
            "gemini-3.6-flash"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Anthropic),
            "claude-sonnet-5.5"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Apinex),
            "free/deepseek-v4.1-flash"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Openai),
            "gpt-6.1-sol"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Openrouter),
            "anthropic/claude-sonnet-5.5"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Groq),
            "qwen/qwen3.8-27b"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Nim),
            "deepseek/deepseek-v4.1-flash"
        );
        assert_eq!(
            get_default_model_for_provider(ProviderType::Ollama),
            "qwen3.6:35b-a3b"
        );

        assert_eq!(
            get_default_context_for_provider(ProviderType::Gemini),
            1_048_576
        );
        assert_eq!(
            get_default_context_for_provider(ProviderType::Anthropic),
            200_000
        );
        assert_eq!(
            get_default_context_for_provider(ProviderType::Apinex),
            200_000
        );
        assert_eq!(
            get_default_context_for_provider(ProviderType::Groq),
            131_072
        );
        assert_eq!(
            get_default_context_for_provider(ProviderType::Openai),
            128_000
        );

        let no_env = |_: &str| None;
        let gemini = build_llm_provider_with_env(
            &base_ctx(Some(ProviderType::Gemini), "gemini-3.6-flash"),
            no_env,
            None,
        );
        let g_models = gemini.get_available_models().await.expect("gemini models");
        assert!(g_models.len() > 1);
        assert!(g_models.iter().any(|m| m == "gemini-3.6-flash"));

        let anthropic = build_llm_provider_with_env(
            &base_ctx(Some(ProviderType::Anthropic), "claude-sonnet-5.5"),
            no_env,
            None,
        );
        let a_models = anthropic
            .get_available_models()
            .await
            .expect("anthropic models");
        assert!(a_models.iter().any(|m| m == "claude-sonnet-5.5"));
    }
}
