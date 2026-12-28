//! Trustworthy token cost estimation, pre-flight budgeting, and reconciliation.
//!
//! Faithful port of `src/runtime/pricing.ts`. Never fabricates pricing for
//! unknown models.

use serde::{Deserialize, Serialize};

/// Per-million-token rates in USD.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
}

/// Reported token usage for a single request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
}

/// Estimated cost from token usage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CostEstimate {
    pub is_known: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_cost: Option<f64>,
}

/// Pre-flight cost projection computed before dispatching a cloud request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightCostEstimate {
    pub is_known: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_cost: Option<f64>,
    pub estimated_prompt_tokens: u64,
    pub projected_output_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffered_prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projected_turn_cost: Option<f64>,
    pub is_exceeded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub can_reduce_output_allowance: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_allowable_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Reconciliation between a pre-flight estimate and actual reported token usage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CostReconciliation {
    pub is_known: bool,
    pub estimated_preflight_cost: f64,
    pub actual_cost: f64,
    pub variance: f64,
    pub prompt_tokens_actual: u64,
    pub completion_tokens_actual: u64,
    pub reconciled_turn_cost: f64,
}

/// Ordered trustworthy pricing table (exact match to `TRUSTWORTHY_MODEL_PRICING` in TS).
pub const TRUSTWORTHY_MODEL_PRICING: &[(&str, ModelPricing)] = &[
    // APINex / Frontier Models
    (
        "free/deepseek-v4.1-flash",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "free/gemini-3.8-flash",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "free/qwen-3.8-max",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "free/kimi-k3",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "free/glm-5.3-flash",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "claude-sonnet-5.5",
        ModelPricing {
            input_per_million: 3.00,
            output_per_million: 15.00,
        },
    ),
    (
        "gpt-6.1-sol",
        ModelPricing {
            input_per_million: 2.50,
            output_per_million: 10.00,
        },
    ),
    (
        "deepseek-v4.1-flash",
        ModelPricing {
            input_per_million: 0.50,
            output_per_million: 0.50,
        },
    ),
    (
        "kimi-k2.8",
        ModelPricing {
            input_per_million: 0.80,
            output_per_million: 0.80,
        },
    ),
    (
        "jev-1.13",
        ModelPricing {
            input_per_million: 1.00,
            output_per_million: 1.00,
        },
    ),
    // Google Gemini
    (
        "gemini-3.8-flash",
        ModelPricing {
            input_per_million: 0.10,
            output_per_million: 0.40,
        },
    ),
    (
        "gemini-flash",
        ModelPricing {
            input_per_million: 0.075,
            output_per_million: 0.30,
        },
    ),
    (
        "gemini-pro",
        ModelPricing {
            input_per_million: 1.25,
            output_per_million: 5.00,
        },
    ),
    // Local models (known free)
    (
        "ollama",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
    (
        "llama-cpp",
        ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        },
    ),
];

fn round_6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

/// Resolves trustworthy pricing for a model/provider pair without guessing unknown rates.
pub fn get_model_pricing(model_name: &str, provider_type: Option<&str>) -> Option<ModelPricing> {
    if matches!(
        provider_type,
        Some("ollama") | Some("llamacpp") | Some("llama-cpp")
    ) {
        return Some(ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        });
    }

    let normalized = model_name.to_ascii_lowercase();
    let normalized = normalized.trim();
    if normalized.starts_with("free/") {
        return Some(ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
        });
    }

    if let Some((_, pricing)) = TRUSTWORTHY_MODEL_PRICING
        .iter()
        .find(|(key, _)| *key == normalized)
    {
        return Some(*pricing);
    }

    for (key, pricing) in TRUSTWORTHY_MODEL_PRICING {
        if *key != "ollama"
            && *key != "llama-cpp"
            && (normalized.starts_with(key) || normalized.contains(key))
        {
            return Some(*pricing);
        }
    }

    None
}

/// Estimates cost from actual token usage. Returns `is_known: false` if pricing is unknown.
pub fn estimate_usage_cost(
    usage: Option<&TokenUsage>,
    model_name: &str,
    provider_type: Option<&str>,
) -> CostEstimate {
    let Some(usage) = usage else {
        return CostEstimate {
            is_known: false,
            cost: None,
            prompt_cost: None,
            completion_cost: None,
        };
    };

    let Some(pricing) = get_model_pricing(model_name, provider_type) else {
        return CostEstimate {
            is_known: false,
            cost: None,
            prompt_cost: None,
            completion_cost: None,
        };
    };

    let prompt_tokens = usage.prompt_tokens.unwrap_or(0) as f64;
    let completion_tokens = usage.completion_tokens.unwrap_or(0) as f64;

    let prompt_cost = (prompt_tokens * pricing.input_per_million) / 1_000_000.0;
    let completion_cost = (completion_tokens * pricing.output_per_million) / 1_000_000.0;
    let cost = prompt_cost + completion_cost;

    CostEstimate {
        is_known: true,
        cost: Some(round_6(cost)),
        prompt_cost: Some(round_6(prompt_cost)),
        completion_cost: Some(round_6(completion_cost)),
    }
}

/// Reconciles a pre-flight estimate against actual reported token usage.
pub fn reconcile_usage_cost(
    estimated_preflight: &PreflightCostEstimate,
    actual_usage: Option<&TokenUsage>,
    current_turn_cost: f64,
    model_name: &str,
    provider_type: Option<&str>,
) -> CostReconciliation {
    let usage_cost = estimate_usage_cost(actual_usage, model_name, provider_type);
    let actual_cost = if usage_cost.is_known {
        usage_cost
            .cost
            .unwrap_or_else(|| estimated_preflight.cost.unwrap_or(0.0))
    } else {
        estimated_preflight.cost.unwrap_or(0.0)
    };
    let estimated = estimated_preflight.cost.unwrap_or(0.0);
    let variance = round_6(actual_cost - estimated);
    let reconciled_turn_cost = round_6(current_turn_cost + actual_cost);

    let prompt_tokens_actual = actual_usage
        .and_then(|u| u.prompt_tokens)
        .unwrap_or(estimated_preflight.estimated_prompt_tokens);
    let completion_tokens_actual = actual_usage
        .and_then(|u| u.completion_tokens)
        .unwrap_or(estimated_preflight.projected_output_tokens);

    CostReconciliation {
        is_known: usage_cost.is_known,
        estimated_preflight_cost: estimated,
        actual_cost,
        variance,
        prompt_tokens_actual,
        completion_tokens_actual,
        reconciled_turn_cost,
    }
}

/// Calculates a conservative pre-flight cost projection with a default 15% prompt-token buffer.
pub fn estimate_preflight_cost(
    prompt_tokens: u64,
    max_output_tokens: u64,
    current_turn_cost: f64,
    model_name: &str,
    provider_type: Option<&str>,
    max_cost_per_turn: Option<f64>,
    token_uncertainty_factor: Option<f64>,
) -> PreflightCostEstimate {
    let Some(pricing) = get_model_pricing(model_name, provider_type) else {
        return PreflightCostEstimate {
            is_known: false,
            cost: None,
            prompt_cost: None,
            completion_cost: None,
            estimated_prompt_tokens: prompt_tokens,
            projected_output_tokens: max_output_tokens,
            buffered_prompt_tokens: None,
            projected_turn_cost: None,
            is_exceeded: false,
            can_reduce_output_allowance: None,
            max_allowable_output_tokens: None,
            reason: Some(format!(
                "Pricing is unknown for model \"{model_name}\" ({}). Spending cannot be predicted.",
                provider_type.unwrap_or("cloud")
            )),
        };
    };

    let factor = token_uncertainty_factor.unwrap_or(1.15);
    let buffered_prompt_tokens = ((prompt_tokens as f64) * factor).ceil().max(0.0) as u64;
    let prompt_cost = (buffered_prompt_tokens as f64 * pricing.input_per_million) / 1_000_000.0;
    let projected_completion_cost =
        (max_output_tokens as f64 * pricing.output_per_million) / 1_000_000.0;
    let projected_request_cost = prompt_cost + projected_completion_cost;
    let projected_total_turn_cost = current_turn_cost + projected_request_cost;

    let is_exceeded = matches!(
        max_cost_per_turn,
        Some(limit) if limit > 0.0 && projected_total_turn_cost > limit
    );

    let mut max_allowable_output_tokens = None;
    let mut can_reduce_output_allowance = false;

    if is_exceeded {
        if let Some(limit) = max_cost_per_turn {
            if pricing.output_per_million > 0.0 {
                let remaining_budget = limit - current_turn_cost;
                let available_for_output = remaining_budget - prompt_cost;
                if available_for_output > 0.0 {
                    let allowable = ((available_for_output * 1_000_000.0)
                        / pricing.output_per_million)
                        .floor() as u64;
                    max_allowable_output_tokens = Some(allowable);
                    can_reduce_output_allowance = allowable >= 256;
                } else {
                    max_allowable_output_tokens = Some(0);
                }
            } else {
                max_allowable_output_tokens = Some(0);
            }
        }
    }

    let reason = if is_exceeded {
        let limit = max_cost_per_turn.unwrap_or(0.0);
        Some(format!(
            "Projected cost (${projected_total_turn_cost:.4}) would exceed maximum allowed spend per turn (${limit:.2})."
        ))
    } else {
        None
    };

    PreflightCostEstimate {
        is_known: true,
        cost: Some(round_6(projected_request_cost)),
        prompt_cost: Some(round_6(prompt_cost)),
        completion_cost: Some(round_6(projected_completion_cost)),
        estimated_prompt_tokens: prompt_tokens,
        projected_output_tokens: max_output_tokens,
        buffered_prompt_tokens: Some(buffered_prompt_tokens),
        projected_turn_cost: Some(round_6(projected_total_turn_cost)),
        is_exceeded,
        can_reduce_output_allowance: Some(can_reduce_output_allowance),
        max_allowable_output_tokens,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_exact_prefix_substring_free_and_unknown_pricing() {
        let gpt = get_model_pricing("gpt-6.1-sol", None).expect("known pricing");
        assert_eq!(gpt.input_per_million, 2.50);
        assert_eq!(gpt.output_per_million, 10.00);

        let local = get_model_pricing("qwen3.6:35b-a3b", Some("ollama")).expect("local free");
        assert_eq!(local.input_per_million, 0.0);
        assert_eq!(local.output_per_million, 0.0);

        let free = get_model_pricing("free/custom-model", None).expect("free prefix");
        assert_eq!(free.input_per_million, 0.0);

        let sub = get_model_pricing("vendor/gemini-flash-latest", None).expect("substring match");
        assert_eq!(sub.input_per_million, 0.075);

        assert!(get_model_pricing("nonexistent-custom-llm-v99", None).is_none());
    }

    #[test]
    fn estimates_usage_cost_and_never_fabricates_unknown() {
        let known = estimate_usage_cost(
            Some(&TokenUsage {
                prompt_tokens: Some(10_000),
                completion_tokens: Some(2_000),
                total_tokens: Some(12_000),
            }),
            "gpt-6.1-sol",
            None,
        );
        assert!(known.is_known);
        assert_eq!(known.cost, Some(0.045));
        assert_eq!(known.prompt_cost, Some(0.025));
        assert_eq!(known.completion_cost, Some(0.02));

        let local = estimate_usage_cost(
            Some(&TokenUsage {
                prompt_tokens: Some(50_000),
                completion_tokens: Some(10_000),
                total_tokens: None,
            }),
            "qwen3.6:35b-a3b",
            Some("ollama"),
        );
        assert!(local.is_known);
        assert_eq!(local.cost, Some(0.0));

        let unknown = estimate_usage_cost(
            Some(&TokenUsage {
                prompt_tokens: Some(50_000),
                completion_tokens: Some(10_000),
                total_tokens: None,
            }),
            "nonexistent-custom-llm-v99",
            None,
        );
        assert!(!unknown.is_known);
        assert_eq!(unknown.cost, None);
    }

    #[test]
    fn preflight_buffers_tokens_flags_overrun_and_computes_output_reduction() {
        let pre = estimate_preflight_cost(
            10_000,
            20_000,
            0.0,
            "claude-sonnet-5.5",
            Some("anthropic"),
            Some(0.20),
            None,
        );
        assert!(pre.is_known);
        assert_eq!(pre.buffered_prompt_tokens, Some(11_500));
        assert!(pre.is_exceeded);
        assert_eq!(pre.can_reduce_output_allowance, Some(true));
        // remaining = 0.20 - 0.0345 = 0.1655 -> floor(0.1655 * 1e6 / 15) = 11033
        assert_eq!(pre.max_allowable_output_tokens, Some(11_033));
        assert!(pre
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("exceed maximum"));

        let rec = reconcile_usage_cost(
            &pre,
            Some(&TokenUsage {
                prompt_tokens: Some(10_000),
                completion_tokens: Some(5_000),
                total_tokens: Some(15_000),
            }),
            0.10,
            "claude-sonnet-5.5",
            None,
        );
        assert!(rec.is_known);
        assert_eq!(rec.actual_cost, 0.105);
        assert_eq!(rec.reconciled_turn_cost, 0.205);
    }

    #[test]
    fn llamacpp_is_free_and_zero_tokens_are_preserved() {
        let p = get_model_pricing("custom-local", Some("llamacpp")).expect("free pricing");
        assert_eq!(p.input_per_million, 0.0);
        assert_eq!(p.output_per_million, 0.0);
        let pre =
            estimate_preflight_cost(100, 100, 0.0, "custom-local", Some("llamacpp"), None, None);
        let rec = reconcile_usage_cost(
            &pre,
            Some(&TokenUsage {
                prompt_tokens: Some(0),
                completion_tokens: Some(0),
                total_tokens: Some(0),
            }),
            0.0,
            "custom-local",
            Some("llamacpp"),
        );
        assert!(rec.is_known);
        assert_eq!(rec.actual_cost, 0.0);
    }
}
