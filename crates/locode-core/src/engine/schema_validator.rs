//! Pre-execution JSON schema validator for tool arguments.
//!
//! Faithful port of `src/engine/schema-validator.ts` (`FP-S21`).

use crate::engine::types::ToolValidationResult;
use crate::types::ToolDefinitionSchema;
use serde_json::Value;

/// Validates tool invocation arguments against a tool's JSON schema definition.
pub struct ToolSchemaValidator;

impl ToolSchemaValidator {
    /// Validates `raw_args` against `tool.parameters`.
    ///
    /// Matches TypeScript semantics:
    /// - Arguments must be a JSON object (rejects null, arrays, and primitives).
    /// - Required fields must be present and non-null.
    /// - Unknown extra properties are allowed for model compatibility.
    /// - Numeric strings (e.g. `"42"`) are accepted for `number`/`integer` parameters.
    /// - `"true"` / `"false"` strings are accepted for `boolean` parameters.
    /// - `enum` constraints match the stringified value.
    pub fn validate(tool: &ToolDefinitionSchema, raw_args: &Value) -> ToolValidationResult {
        let Some(args_obj) = raw_args.as_object() else {
            return ToolValidationResult {
                valid: false,
                errors: vec![format!(
                    "Tool \"{}\" arguments must be a JSON object, got {}.",
                    tool.name,
                    js_type_name(raw_args)
                )],
            };
        };

        let mut errors = Vec::new();
        let properties = &tool.parameters.properties;

        // 1. Required property checks
        if let Some(required) = &tool.parameters.required {
            for req_field in required {
                match args_obj.get(req_field) {
                    None | Some(Value::Null) => {
                        errors.push(format!(
                            "Missing required parameter \"{req_field}\" for tool \"{}\".",
                            tool.name
                        ));
                    }
                    Some(_) => {}
                }
            }
        }

        // 2. Type and enum checks on provided properties
        for (key, value) in args_obj {
            if value.is_null() {
                continue;
            }

            let Some(prop_schema) = properties.get(key) else {
                // Unknown argument: allowed for model compatibility.
                continue;
            };

            let expected_type = prop_schema.param_type.to_ascii_lowercase();
            match expected_type.as_str() {
                "string" => {
                    if !value.is_string() {
                        errors.push(format!(
                            "Parameter \"{key}\" must be a string, got {}.",
                            js_type_name(value)
                        ));
                    }
                }
                "number" | "integer" => {
                    let valid_num = match value {
                        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
                        Value::String(s) => {
                            let trimmed = s.trim();
                            !trimmed.is_empty() && trimmed.parse::<f64>().is_ok_and(f64::is_finite)
                        }
                        _ => false,
                    };
                    if !valid_num {
                        errors.push(format!(
                            "Parameter \"{key}\" must be a number, got {}.",
                            js_type_name(value)
                        ));
                    }
                }
                "boolean" => {
                    let valid_bool = match value {
                        Value::Bool(_) => true,
                        Value::String(s) => s == "true" || s == "false",
                        _ => false,
                    };
                    if !valid_bool {
                        errors.push(format!(
                            "Parameter \"{key}\" must be a boolean, got {}.",
                            js_type_name(value)
                        ));
                    }
                }
                "array" => {
                    if !value.is_array() {
                        errors.push(format!(
                            "Parameter \"{key}\" must be an array, got {}.",
                            js_type_name(value)
                        ));
                    }
                }
                "object" if !value.is_object() => {
                    errors.push(format!(
                        "Parameter \"{key}\" must be an object, got {}.",
                        js_type_name(value)
                    ));
                }
                _ => {}
            }

            if let Some(enum_values) = &prop_schema.enum_values {
                if !enum_values.is_empty() {
                    let actual = js_stringify(value);
                    if !enum_values.iter().any(|allowed| allowed == &actual) {
                        errors.push(format!(
                            "Parameter \"{key}\" has invalid value \"{actual}\". Allowed values: {}.",
                            enum_values.join(", ")
                        ));
                    }
                }
            }
        }

        ToolValidationResult {
            valid: errors.is_empty(),
            errors,
        }
    }
}

fn js_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn js_stringify(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                if item.is_null() {
                    String::new()
                } else {
                    js_stringify(item)
                }
            })
            .collect::<Vec<_>>()
            .join(","),
        Value::Object(_) => "[object Object]".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolParameterProperty, ToolParameters};
    use serde_json::json;
    use std::collections::BTreeMap;

    fn edit_file_schema() -> ToolDefinitionSchema {
        let mut properties = BTreeMap::new();
        for field in ["path", "target_content", "replacement_content"] {
            properties.insert(
                field.to_string(),
                ToolParameterProperty {
                    param_type: "string".to_string(),
                    description: None,
                    enum_values: None,
                    items: None,
                    properties: None,
                    required: None,
                },
            );
        }
        ToolDefinitionSchema {
            name: "edit_file".to_string(),
            description: "Edit a file".to_string(),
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

    #[test]
    fn catches_missing_required_fields_and_type_mismatches() {
        let tool = edit_file_schema();

        let res1 = ToolSchemaValidator::validate(&tool, &json!({ "path": "index.ts" }));
        assert!(!res1.valid);
        assert!(res1.errors.iter().any(|e| e.contains("target_content")));
        assert!(res1
            .errors
            .iter()
            .any(|e| e.contains("replacement_content")));

        let res2 = ToolSchemaValidator::validate(
            &tool,
            &json!({ "path": 12345, "target_content": "foo", "replacement_content": "bar" }),
        );
        assert!(!res2.valid);
        assert!(res2.errors.iter().any(|e| e.contains("must be a string")));

        let res3 = ToolSchemaValidator::validate(
            &tool,
            &json!({ "path": "index.ts", "target_content": "foo", "replacement_content": "bar" }),
        );
        assert!(res3.valid);
        assert!(res3.errors.is_empty());
    }

    #[test]
    fn rejects_non_object_arguments() {
        let tool = edit_file_schema();
        for (raw, expected) in [
            (json!(null), "got null"),
            (json!([1, 2]), "got array"),
            (json!("str"), "got string"),
            (json!(42), "got number"),
            (json!(true), "got boolean"),
        ] {
            let res = ToolSchemaValidator::validate(&tool, &raw);
            assert!(!res.valid);
            assert!(
                res.errors[0].contains(expected),
                "expected '{expected}' in '{}'",
                res.errors[0]
            );
        }
    }

    #[test]
    fn handles_numeric_boolean_coercions_enums_arrays_and_objects() {
        let mut properties = BTreeMap::new();
        properties.insert(
            "count".to_string(),
            ToolParameterProperty {
                param_type: "integer".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        properties.insert(
            "flag".to_string(),
            ToolParameterProperty {
                param_type: "boolean".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        properties.insert(
            "mode".to_string(),
            ToolParameterProperty {
                param_type: "string".to_string(),
                description: None,
                enum_values: Some(vec!["fast".to_string(), "safe".to_string()]),
                items: None,
                properties: None,
                required: None,
            },
        );
        properties.insert(
            "items".to_string(),
            ToolParameterProperty {
                param_type: "array".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        properties.insert(
            "meta".to_string(),
            ToolParameterProperty {
                param_type: "object".to_string(),
                description: None,
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        let schema = ToolDefinitionSchema {
            name: "complex".to_string(),
            description: "Complex tool".to_string(),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties,
                required: Some(vec!["count".to_string()]),
            },
        };

        // Valid coercions + unknown extra field allowed
        let ok = ToolSchemaValidator::validate(
            &schema,
            &json!({
                "count": "42",
                "flag": "true",
                "mode": "safe",
                "items": [1, 2],
                "meta": { "a": 1 },
                "extra": "ignored"
            }),
        );
        assert!(ok.valid, "unexpected errors: {:?}", ok.errors);

        // Invalid values caught
        let bad = ToolSchemaValidator::validate(
            &schema,
            &json!({
                "count": "   ",
                "flag": "yes",
                "mode": "turbo",
                "items": "not-array",
                "meta": []
            }),
        );
        assert!(!bad.valid);
        assert_eq!(bad.errors.len(), 5);

        // Infinity string is rejected
        let inf = ToolSchemaValidator::validate(&schema, &json!({ "count": "Infinity" }));
        assert!(!inf.valid);

        // Null required field is rejected
        let null_req = ToolSchemaValidator::validate(&schema, &json!({ "count": null }));
        assert!(!null_req.valid);
        assert!(null_req.errors[0].contains("Missing required parameter"));
    }
}
