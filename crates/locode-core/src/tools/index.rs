//! Canonical tool registry and deterministic JSON schemas.
//!
//! Faithful port of `src/tools/index.ts` (`FP-S53`).

use crate::tools::diagnostics::get_diagnostics_schema;
use crate::tools::semantic_search::semantic_search_schema;
use crate::tools::subagent::delegate_task_schema;
use crate::tools::terminal::run_command_schema;
use crate::tools::web::{fetch_web_schema, search_web_schema};
use crate::tools::worktree::{
    worktree_create_schema, worktree_list_schema, worktree_remove_schema,
};
use crate::types::{ToolDefinitionSchema, ToolParameterProperty, ToolParameters};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// OpenAI/Ollama-compatible tool descriptor emitted by [`get_ollama_tools`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: ToolParameters,
}

/// Top-level function tool wrapper matching TS `getOllamaTools()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolSchema {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: OllamaToolFunction,
}

impl From<&ToolDefinitionSchema> for OllamaToolSchema {
    fn from(tool: &ToolDefinitionSchema) -> Self {
        Self {
            tool_type: "function".to_string(),
            function: OllamaToolFunction {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
            },
        }
    }
}

fn str_prop(description: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "string".to_string(),
        description: Some(description.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

fn num_prop(description: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "number".to_string(),
        description: Some(description.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

fn bool_prop(description: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "boolean".to_string(),
        description: Some(description.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

pub fn view_file_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "path".to_string(),
        str_prop("Path to the file to read (relative to workspace or absolute)"),
    );
    properties.insert(
        "start_line".to_string(),
        num_prop("Optional start line number (1-indexed, inclusive)"),
    );
    properties.insert(
        "end_line".to_string(),
        num_prop("Optional end line number (1-indexed, inclusive)"),
    );
    properties.insert(
        "outline".to_string(),
        bool_prop("If true, returns an structural outline of function/class/export signatures with their line numbers. Ideal for large files."),
    );
    ToolDefinitionSchema {
        name: "view_file".to_string(),
        description: "View the contents of a file with line numbers. By default shows the whole file (up to 600 lines) or specify start_line and end_line. For large files (>800 lines), use outline=true or use search_code to locate the exact functions or lines needed.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["path".to_string()]),
        },
    }
}

pub fn batch_read_files_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "paths".to_string(),
        ToolParameterProperty {
            param_type: "array".to_string(),
            description: Some(
                "Array of existing file paths (relative to workspace or absolute) from list_dir or search_code"
                    .to_string(),
            ),
            enum_values: None,
            items: Some(Box::new(ToolParameterProperty {
                param_type: "string".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            })),
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "max_lines_per_file".to_string(),
        num_prop("Maximum lines to read per file (default: 200)"),
    );
    ToolDefinitionSchema {
        name: "batch_read_files".to_string(),
        description: "Inspect multiple files in a single tool call to understand architecture or dependencies without wasting individual turns. Use exact paths returned by list_dir or search_code.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["paths".to_string()]),
        },
    }
}

pub fn write_file_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert("path".to_string(), str_prop("Path of the file to write"));
    properties.insert(
        "content".to_string(),
        str_prop("The complete content to write"),
    );
    ToolDefinitionSchema {
        name: "write_file".to_string(),
        description:
            "Create a new file or completely overwrite an existing file with the provided content."
                .to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["path".to_string(), "content".to_string()]),
        },
    }
}

pub fn edit_file_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert("path".to_string(), str_prop("Path to the file to edit"));
    properties.insert(
        "target_content".to_string(),
        str_prop("The exact string/block of code to find and replace"),
    );
    properties.insert(
        "replacement_content".to_string(),
        str_prop("The new string/block of code to insert"),
    );
    ToolDefinitionSchema {
        name: "edit_file".to_string(),
        description: "Perform a precise search-and-replace edit on an existing file. Provide exact target_content to be replaced and replacement_content.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec![
                "path".to_string(),
                "target_content".to_string(),
                "replacement_content".to_string(),
            ]),
        },
    }
}

pub fn multi_edit_file_schema() -> ToolDefinitionSchema {
    let mut hunk_props = BTreeMap::new();
    hunk_props.insert(
        "target_content".to_string(),
        str_prop("Exact text or hunk to replace"),
    );
    hunk_props.insert(
        "replacement_content".to_string(),
        str_prop("Replacement text"),
    );

    let mut file_entry_props = BTreeMap::new();
    file_entry_props.insert("path".to_string(), str_prop("Path to the file to edit"));
    file_entry_props.insert(
        "edits".to_string(),
        ToolParameterProperty {
            param_type: "array".to_string(),
            description: Some("Sequential hunks to apply to this file".to_string()),
            enum_values: None,
            items: Some(Box::new(ToolParameterProperty {
                param_type: "object".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: Some(hunk_props),
                required: Some(vec![
                    "target_content".to_string(),
                    "replacement_content".to_string(),
                ]),
            })),
            properties: None,
            required: None,
        },
    );

    let mut flat_edit_props = BTreeMap::new();
    flat_edit_props.insert("path".to_string(), str_prop("Path to the file to edit"));
    flat_edit_props.insert(
        "target_content".to_string(),
        str_prop("Exact text or hunk to replace"),
    );
    flat_edit_props.insert(
        "replacement_content".to_string(),
        str_prop("Replacement text"),
    );

    let mut properties = BTreeMap::new();
    properties.insert(
        "files".to_string(),
        ToolParameterProperty {
            param_type: "array".to_string(),
            description: Some(
                "List of files to edit with their corresponding replacement hunks.".to_string(),
            ),
            enum_values: None,
            items: Some(Box::new(ToolParameterProperty {
                param_type: "object".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: Some(file_entry_props),
                required: Some(vec!["path".to_string(), "edits".to_string()]),
            })),
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "edits".to_string(),
        ToolParameterProperty {
            param_type: "array".to_string(),
            description: Some("Alternative flat list of edits across files.".to_string()),
            enum_values: None,
            items: Some(Box::new(ToolParameterProperty {
                param_type: "object".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: Some(flat_edit_props),
                required: Some(vec![
                    "target_content".to_string(),
                    "replacement_content".to_string(),
                ]),
            })),
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "path".to_string(),
        str_prop("Convenience path when editing multiple hunks within a single file."),
    );
    properties.insert(
        "validate_syntax".to_string(),
        bool_prop("If true, verifies candidate TypeScript/JavaScript/JSON syntax in-memory before writing. Aborts and rolls back if errors are detected."),
    );
    properties.insert(
        "validateSyntax".to_string(),
        bool_prop("Alias for validate_syntax"),
    );

    ToolDefinitionSchema {
        name: "multi_edit_file".to_string(),
        description: "Perform atomic, multi-hunk or multi-file edits across one or more files. All edits are validated and computed in-memory first; if any hunk in any file fails to match, zero changes are written to disk (atomic rollback guarantee).".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: None,
        },
    }
}

pub fn list_dir_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "path".to_string(),
        str_prop(r#"Relative path of directory to list (default: ".")"#),
    );
    properties.insert(
        "depth".to_string(),
        num_prop("Maximum depth of recursion (default: 2)"),
    );
    ToolDefinitionSchema {
        name: "list_dir".to_string(),
        description: "List files and directories in the workspace. Supports recursive listing with max_depth (default: 2). Respects .gitignore.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: None,
        },
    }
}

pub fn search_code_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "pattern".to_string(),
        str_prop("Text string or regex pattern to search for"),
    );
    properties.insert(
        "path".to_string(),
        str_prop("Subdirectory or specific file pattern to limit search (optional)"),
    );
    ToolDefinitionSchema {
        name: "search_code".to_string(),
        description: "Search for text or regex patterns across the workspace using ripgrep (or fallback). Respects .gitignore.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["pattern".to_string()]),
        },
    }
}

/// Returns the 16 canonical built-in tool schemas in deterministic order.
pub fn canonical_tool_schemas() -> Vec<ToolDefinitionSchema> {
    vec![
        view_file_schema(),
        batch_read_files_schema(),
        write_file_schema(),
        edit_file_schema(),
        multi_edit_file_schema(),
        list_dir_schema(),
        search_code_schema(),
        semantic_search_schema(),
        run_command_schema(),
        fetch_web_schema(),
        search_web_schema(),
        delegate_task_schema(),
        get_diagnostics_schema(),
        worktree_create_schema(),
        worktree_list_schema(),
        worktree_remove_schema(),
    ]
}

/// Converts the canonical tool list to Ollama/OpenAI function schemas.
pub fn get_ollama_tools() -> Vec<OllamaToolSchema> {
    canonical_tool_schemas()
        .iter()
        .map(OllamaToolSchema::from)
        .collect()
}

/// Ordered registry supporting built-in and dynamically registered MCP tools.
#[derive(Debug, Clone)]
pub struct ToolRegistry {
    tools: Vec<ToolDefinitionSchema>,
    by_name: HashMap<String, usize>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    /// Creates a registry populated with all 16 canonical tools in deterministic order.
    pub fn new() -> Self {
        let mut reg = Self {
            tools: Vec::new(),
            by_name: HashMap::new(),
        };
        for tool in canonical_tool_schemas() {
            reg.register_dynamic_tool(tool);
        }
        reg
    }

    pub fn all_tools(&self) -> &[ToolDefinitionSchema] {
        &self.tools
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&ToolDefinitionSchema> {
        self.by_name.get(name).and_then(|&idx| self.tools.get(idx))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Registers a tool; if a tool with the same name already exists, replaces its schema in place
    /// to preserve deterministic ordering.
    pub fn register_dynamic_tool(&mut self, tool: ToolDefinitionSchema) {
        if let Some(&idx) = self.by_name.get(&tool.name) {
            self.tools[idx] = tool;
        } else {
            let idx = self.tools.len();
            self.by_name.insert(tool.name.clone(), idx);
            self.tools.push(tool);
        }
    }

    pub fn unregister_dynamic_tool(&mut self, tool_name: &str) -> bool {
        if !self.by_name.contains_key(tool_name) {
            return false;
        }
        self.tools.retain(|t| t.name != tool_name);
        self.rebuild_index();
        true
    }

    pub fn unregister_dynamic_tools(&mut self, tool_names: &[&str]) {
        let remove_set: HashSet<&str> = tool_names.iter().copied().collect();
        self.tools.retain(|t| !remove_set.contains(t.name.as_str()));
        self.rebuild_index();
    }

    pub fn get_ollama_tools(&self) -> Vec<OllamaToolSchema> {
        self.tools.iter().map(OllamaToolSchema::from).collect()
    }

    fn rebuild_index(&mut self) {
        self.by_name.clear();
        for (idx, tool) in self.tools.iter().enumerate() {
            self.by_name.insert(tool.name.clone(), idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_registry_order_matches_ts_exactly() {
        let expected = vec![
            "view_file",
            "batch_read_files",
            "write_file",
            "edit_file",
            "multi_edit_file",
            "list_dir",
            "search_code",
            "semantic_search",
            "run_command",
            "fetch_web",
            "search_web",
            "delegate_task",
            "get_diagnostics",
            "worktree_create",
            "worktree_list",
            "worktree_remove",
        ];
        let reg = ToolRegistry::new();
        let actual: Vec<&str> = reg.all_tools().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(actual, expected);
        assert_eq!(reg.len(), 16);
    }

    #[test]
    fn dynamic_register_replace_and_unregister_preserve_order() {
        let mut reg = ToolRegistry::new();
        let mcp_a = ToolDefinitionSchema {
            name: "mcp_alpha".to_string(),
            description: "alpha v1".to_string(),
            parameters: ToolParameters::default(),
        };
        let mcp_b = ToolDefinitionSchema {
            name: "mcp_beta".to_string(),
            description: "beta".to_string(),
            parameters: ToolParameters::default(),
        };
        reg.register_dynamic_tool(mcp_a);
        reg.register_dynamic_tool(mcp_b);
        assert_eq!(reg.len(), 18);
        assert_eq!(reg.all_tools()[16].name, "mcp_alpha");
        assert_eq!(reg.all_tools()[17].name, "mcp_beta");

        reg.register_dynamic_tool(ToolDefinitionSchema {
            name: "mcp_alpha".to_string(),
            description: "alpha v2".to_string(),
            parameters: ToolParameters::default(),
        });
        assert_eq!(reg.len(), 18);
        assert_eq!(
            reg.get("mcp_alpha").map(|t| t.description.as_str()),
            Some("alpha v2")
        );

        assert!(reg.unregister_dynamic_tool("mcp_alpha"));
        assert!(!reg.unregister_dynamic_tool("mcp_alpha"));
        assert!(!reg.contains("mcp_alpha"));
        assert_eq!(reg.all_tools()[16].name, "mcp_beta");

        reg.unregister_dynamic_tools(&["mcp_beta", "delegate_task"]);
        assert_eq!(reg.len(), 15);
        assert!(!reg.contains("mcp_beta"));
        assert!(!reg.contains("delegate_task"));
    }

    #[test]
    fn get_ollama_tools_wraps_function_schemas() {
        let ollama = get_ollama_tools();
        assert_eq!(ollama.len(), 16);
        assert_eq!(ollama[0].tool_type, "function");
        assert_eq!(ollama[0].function.name, "view_file");
        let val = serde_json::to_value(&ollama[0]).expect("serialize ollama tool");
        assert_eq!(val["type"], "function");
        assert_eq!(val["function"]["name"], "view_file");
    }
}
