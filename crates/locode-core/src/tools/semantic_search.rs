//! Thin tool adapter for hybrid semantic/local code search.
//!
//! Faithful port of `src/tools/semantic-search.ts` (`FP-S51`).
//!
//! Exposes a clean [`SearchBackend`] trait so `crate::agent::vector_index::LocalVectorIndex`
//! plugs straight in without duplication.

use crate::secret_redactor::redact_secrets;
use crate::types::{ToolDefinitionSchema, ToolParameterProperty, ToolParameters, ToolResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Display;
use std::path::Path;

pub const TOOL_NAME: &str = "semantic_search";
pub const IS_READ_ONLY: bool = true;
pub const NEEDS_APPROVAL: bool = false;
pub const DEFAULT_LIMIT: usize = 8;
pub const MIN_LIMIT: usize = 1;
pub const MAX_LIMIT: usize = 20;

/// Single ranked code chunk returned by a [`SearchBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticSearchHit {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f64,
    pub lexical_score: f64,
    pub vector_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub snippet: String,
}

/// Options forwarded to [`SearchBackend::search`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticSearchOptions {
    pub limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_prefix: Option<String>,
}

/// Tool call arguments for `semantic_search`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SemanticSearchArgs {
    pub query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
}

/// Abstract index backend implemented by `agent::vector_index::LocalVectorIndex`.
pub trait SearchBackend {
    type Error: Display;

    /// Incrementally updates the workspace index.
    fn index_workspace(&mut self) -> Result<(), Self::Error>;

    /// Executes a hybrid query against indexed chunks.
    fn search(
        &self,
        query: &str,
        options: &SemanticSearchOptions,
    ) -> Result<Vec<SemanticSearchHit>, Self::Error>;
}

/// Per-workspace backend cache keyed by normalized path (case-insensitive on Windows).
pub struct WorkspaceSearchCache<B> {
    backends: HashMap<String, B>,
}

impl<B> Default for WorkspaceSearchCache<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B> WorkspaceSearchCache<B> {
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
        }
    }

    pub fn workspace_key(cwd: &Path) -> String {
        let abs = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let s = abs.to_string_lossy().into_owned();
        if cfg!(windows) {
            s.to_ascii_lowercase()
        } else {
            s
        }
    }

    pub fn get_or_insert_with<F>(&mut self, cwd: &Path, factory: F) -> &mut B
    where
        F: FnOnce(&Path) -> B,
    {
        let key = Self::workspace_key(cwd);
        self.backends.entry(key).or_insert_with(|| factory(cwd))
    }

    pub fn remove(&mut self, cwd: &Path) -> Option<B> {
        let key = Self::workspace_key(cwd);
        self.backends.remove(&key)
    }

    pub fn len(&self) -> usize {
        self.backends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }
}

/// Returns the JSON schema metadata for the `semantic_search` tool.
pub fn semantic_search_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "query".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some("Natural language concept or symbol/identifier query.".to_string()),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "path_prefix".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some(
                "Optional workspace-relative path prefix to restrict results (e.g. \"src/agent\")."
                    .to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "limit".to_string(),
        ToolParameterProperty {
            param_type: "number".to_string(),
            description: Some(
                "Maximum number of matching chunks to return (default: 8, max: 20).".to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );

    ToolDefinitionSchema {
        name: TOOL_NAME.to_string(),
        description: "Hybrid local code search (BM25 + offline trigram vector cosine, 0 MB VRAM). Finds relevant functions, classes, and snippets by concept or symbol name.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["query".to_string()]),
        },
    }
}

/// Normalizes raw limit values matching TS `Math.max(1, Math.min(20, Math.floor(rawLimit)))`.
pub fn clamp_limit(raw: Option<f64>) -> usize {
    match raw {
        Some(v) if v.is_finite() => {
            let floored = v.floor();
            if floored < MIN_LIMIT as f64 {
                MIN_LIMIT
            } else if floored > MAX_LIMIT as f64 {
                MAX_LIMIT
            } else {
                floored as usize
            }
        }
        _ => DEFAULT_LIMIT,
    }
}

/// Executes `semantic_search` against any [`SearchBackend`].
pub fn execute_semantic_search<B: SearchBackend>(
    backend: &mut B,
    args: &SemanticSearchArgs,
) -> ToolResult {
    let query = args.query.trim();
    if query.is_empty() {
        return ToolResult {
            result: "semantic_search requires a non-empty \"query\" string.".to_string(),
            is_error: Some(true),
        };
    }

    let limit = clamp_limit(args.limit);
    let path_prefix = args
        .path_prefix
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if let Err(err) = backend.index_workspace() {
        return ToolResult {
            result: format!("semantic_search failed: {err}"),
            is_error: Some(true),
        };
    }

    let options = SemanticSearchOptions { limit, path_prefix };
    let hits = match backend.search(query, &options) {
        Ok(h) => h,
        Err(err) => {
            return ToolResult {
                result: format!("semantic_search failed: {err}"),
                is_error: Some(true),
            };
        }
    };

    if hits.is_empty() {
        return ToolResult {
            result: format!("No relevant code chunks found for \"{query}\"."),
            is_error: None,
        };
    }

    let formatted: Vec<String> = hits
        .into_iter()
        .enumerate()
        .map(|(i, h)| {
            let sym = h
                .symbol
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            let safe_snippet = redact_secrets(&h.snippet);
            format!(
                "{}. {}:{}-{}{} [score={:.4}]\n{}",
                i + 1,
                h.path,
                h.start_line,
                h.end_line,
                sym,
                h.score,
                safe_snippet
            )
        })
        .collect();

    ToolResult {
        result: formatted.join("\n\n"),
        is_error: None,
    }
}

/// Thread-safe adapter connecting [`crate::agent::vector_index::LocalVectorIndex`]
/// to [`SearchBackend`] (bridging `&mut self` lazy loading behind a `Mutex`).
pub struct LocalVectorIndexBackend {
    index: std::sync::Mutex<crate::agent::vector_index::LocalVectorIndex>,
}

impl LocalVectorIndexBackend {
    pub fn new(index: crate::agent::vector_index::LocalVectorIndex) -> Self {
        Self {
            index: std::sync::Mutex::new(index),
        }
    }

    pub fn for_workspace(
        cwd: &Path,
        options: crate::agent::vector_index::LocalVectorIndexOptions,
    ) -> Self {
        Self::new(crate::agent::vector_index::LocalVectorIndex::new(
            cwd, options,
        ))
    }

    pub fn status(&self) -> Result<crate::agent::vector_index::VectorIndexStatus, String> {
        let guard = self
            .index
            .lock()
            .map_err(|_| "local vector index lock poisoned".to_string())?;
        Ok(guard.status())
    }
}

impl SearchBackend for LocalVectorIndexBackend {
    type Error = String;

    fn index_workspace(&mut self) -> Result<(), Self::Error> {
        let mut guard = self
            .index
            .lock()
            .map_err(|_| "local vector index lock poisoned".to_string())?;
        guard
            .index_workspace(false)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn search(
        &self,
        query: &str,
        options: &SemanticSearchOptions,
    ) -> Result<Vec<SemanticSearchHit>, Self::Error> {
        let mut guard = self
            .index
            .lock()
            .map_err(|_| "local vector index lock poisoned".to_string())?;
        let hits = guard.search(
            query,
            &crate::agent::vector_index::VectorSearchOptions {
                limit: Some(options.limit),
                path_prefix: options.path_prefix.clone(),
            },
        );
        Ok(hits
            .into_iter()
            .map(|h| SemanticSearchHit {
                path: h.path,
                start_line: h.start_line,
                end_line: h.end_line,
                score: h.score,
                lexical_score: h.lexical_score,
                vector_score: h.vector_score,
                symbol: h.symbol,
                snippet: h.snippet,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct MockBackend {
        indexed: usize,
        last_options: Rc<RefCell<Option<SemanticSearchOptions>>>,
        hits: Vec<SemanticSearchHit>,
        fail_index: Option<String>,
        fail_search: Option<String>,
    }

    impl SearchBackend for MockBackend {
        type Error = String;

        fn index_workspace(&mut self) -> Result<(), Self::Error> {
            self.indexed += 1;
            if let Some(ref e) = self.fail_index {
                return Err(e.clone());
            }
            Ok(())
        }

        fn search(
            &self,
            _query: &str,
            options: &SemanticSearchOptions,
        ) -> Result<Vec<SemanticSearchHit>, Self::Error> {
            *self.last_options.borrow_mut() = Some(options.clone());
            if let Some(ref e) = self.fail_search {
                return Err(e.clone());
            }
            Ok(self.hits.clone())
        }
    }

    #[test]
    fn validates_query_and_clamps_limits() {
        let last = Rc::new(RefCell::new(None));
        let mut backend = MockBackend {
            indexed: 0,
            last_options: last.clone(),
            hits: vec![],
            fail_index: None,
            fail_search: None,
        };

        let empty = execute_semantic_search(
            &mut backend,
            &SemanticSearchArgs {
                query: "   ".to_string(),
                path_prefix: None,
                limit: None,
            },
        );
        assert_eq!(empty.is_error, Some(true));
        assert_eq!(backend.indexed, 0);

        assert_eq!(clamp_limit(None), 8);
        assert_eq!(clamp_limit(Some(f64::NAN)), 8);
        assert_eq!(clamp_limit(Some(f64::INFINITY)), 8);
        assert_eq!(clamp_limit(Some(0.0)), 1);
        assert_eq!(clamp_limit(Some(-5.0)), 1);
        assert_eq!(clamp_limit(Some(99.9)), 20);
        assert_eq!(clamp_limit(Some(4.8)), 4);

        let zero_hits = execute_semantic_search(
            &mut backend,
            &SemanticSearchArgs {
                query: "missing symbol".to_string(),
                path_prefix: Some(" src/agent ".to_string()),
                limit: Some(50.0),
            },
        );
        assert_eq!(zero_hits.is_error, None);
        assert_eq!(backend.indexed, 1);
        assert_eq!(
            zero_hits.result,
            "No relevant code chunks found for \"missing symbol\"."
        );
        assert_eq!(
            *last.borrow(),
            Some(SemanticSearchOptions {
                limit: 20,
                path_prefix: Some("src/agent".to_string()),
            })
        );
    }

    #[test]
    fn formats_hits_redacts_secrets_and_propagates_errors() {
        let secret = ["sk", "ant", "supersecretvalue1234567890"].join("-");
        let mut backend = MockBackend {
            indexed: 0,
            last_options: Rc::new(RefCell::new(None)),
            hits: vec![SemanticSearchHit {
                path: "src/auth.rs".to_string(),
                start_line: 10,
                end_line: 22,
                score: 0.91234,
                lexical_score: 0.7,
                vector_score: 0.2,
                symbol: Some("verify_token".to_string()),
                snippet: format!("const KEY = \"{secret}\";"),
            }],
            fail_index: None,
            fail_search: None,
        };

        let res = execute_semantic_search(
            &mut backend,
            &SemanticSearchArgs {
                query: "verify token".to_string(),
                path_prefix: None,
                limit: None,
            },
        );
        assert_eq!(res.is_error, None);
        assert!(res
            .result
            .contains("1. src/auth.rs:10-22 (verify_token) [score=0.9123]"));
        assert!(!res.result.contains(&secret));
        assert!(res.result.contains("[REDACTED_SECRET]"));

        backend.fail_index = Some("disk offline".to_string());
        let err_res = execute_semantic_search(
            &mut backend,
            &SemanticSearchArgs {
                query: "verify".to_string(),
                path_prefix: None,
                limit: None,
            },
        );
        assert_eq!(err_res.is_error, Some(true));
        assert!(err_res.result.contains("disk offline"));

        let schema = semantic_search_schema();
        assert_eq!(schema.name, TOOL_NAME);
        const { assert!(IS_READ_ONLY) };
        const { assert!(!NEEDS_APPROVAL) };
    }

    #[test]
    fn workspace_cache_reuses_entries_by_normalized_path() {
        let mut cache: WorkspaceSearchCache<usize> = WorkspaceSearchCache::new();
        let p = Path::new(".");
        *cache.get_or_insert_with(p, |_| 42) = 99;
        assert_eq!(cache.len(), 1);
        assert_eq!(*cache.get_or_insert_with(p, |_| 0), 99);
        assert_eq!(cache.remove(p), Some(99));
        assert!(cache.is_empty());
    }
}
