use crate::LlmError;

/// Parse a schema DSL string into a JSON Schema object.
///
/// Format: comma-separated (or newline-separated) fields.
/// Each field: `name [type][:description]`
/// Types: str (default), int, float, bool
pub fn parse_schema_dsl(input: &str) -> Result<serde_json::Value, LlmError> {
    let input = input.trim();
    if input.is_empty() {
        return Err(LlmError::Config("empty schema DSL input".into()));
    }

    let fields: Vec<&str> = if input.contains('\n') {
        input.split('\n').collect()
    } else {
        input.split(',').collect()
    };

    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();

    for field in fields {
        let field = field.trim();
        if field.is_empty() {
            continue;
        }

        let mut parts = field.splitn(2, char::is_whitespace);
        let name = parts
            .next()
            .ok_or_else(|| LlmError::Config(format!("invalid field: {field}")))?
            .trim();

        let mut json_type = "string".to_string();
        let mut description: Option<String> = None;

        if let Some(rest) = parts.next() {
            let rest = rest.trim();
            if !rest.is_empty() {
                // Check for type:description or just type or just :description
                if let Some((type_part, desc_part)) = rest.split_once(':') {
                    let type_part = type_part.trim();
                    if !type_part.is_empty() {
                        json_type = map_type(type_part)?;
                    }
                    let desc_part = desc_part.trim();
                    if !desc_part.is_empty() {
                        description = Some(desc_part.to_string());
                    }
                } else {
                    json_type = map_type(rest)?;
                }
            }
        }

        let mut prop = serde_json::Map::new();
        prop.insert("type".into(), serde_json::Value::String(json_type));
        if let Some(desc) = description {
            prop.insert("description".into(), serde_json::Value::String(desc));
        }
        properties.insert(name.to_string(), serde_json::Value::Object(prop));
        required.push(serde_json::Value::String(name.to_string()));
    }

    if properties.is_empty() {
        return Err(LlmError::Config("no valid fields in schema DSL".into()));
    }

    Ok(serde_json::json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    }))
}

/// Wrap a schema in an array structure for --schema-multi.
pub fn multi_schema(schema: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": schema,
            }
        },
        "required": ["items"],
        "additionalProperties": false,
    })
}

/// Return a copy of `schema` in which every object sets
/// `additionalProperties: false`, as both providers' structured output modes
/// require. An object that explicitly allows extra properties is an error.
pub fn close_schema(schema: &serde_json::Value) -> Result<serde_json::Value, LlmError> {
    let mut closed = schema.clone();
    close_node(&mut closed, "$")?;
    Ok(closed)
}

/// `path` locates `node` in the user's schema, for error messages.
fn close_node(node: &mut serde_json::Value, path: &str) -> Result<(), LlmError> {
    let Some(node) = node.as_object_mut() else {
        return Ok(());
    };
    let is_object = match node.get("type") {
        Some(serde_json::Value::Array(types)) => types.iter().any(|t| t == "object"),
        Some(t) => t == "object",
        None => false,
    };
    // The keyword constrains objects even where `type` is omitted.
    if node.get("additionalProperties").is_some_and(|v| v != false) {
        return Err(LlmError::Config(format!(
            "schema at {path}: additionalProperties must be false or omitted"
        )));
    }
    if is_object {
        node.insert("additionalProperties".into(), false.into());
    }
    for key in ["properties", "$defs", "definitions"] {
        if let Some(children) = node.get_mut(key).and_then(|v| v.as_object_mut()) {
            for (name, child) in children {
                close_node(child, &format!("{path}.{key}.{name}"))?;
            }
        }
    }
    // By the JSON Schema standard, closed `allOf` branches with different
    // properties forbid each other's keys. Claude's API merges them instead
    // (checked live on claude-haiku-5-5, 2026-12-16), and OpenAI rejects any
    // `allOf`, so closing each branch is right for both.
    for key in ["anyOf", "allOf"] {
        if let Some(branches) = node.get_mut(key).and_then(|v| v.as_array_mut()) {
            for (i, branch) in branches.iter_mut().enumerate() {
                close_node(branch, &format!("{path}.{key}[{i}]"))?;
            }
        }
    }
    if let Some(items) = node.get_mut("items") {
        close_node(items, &format!("{path}.items"))?;
    }
    Ok(())
}

fn map_type(t: &str) -> Result<String, LlmError> {
    match t {
        "str" => Ok("string".into()),
        "int" => Ok("integer".into()),
        "float" => Ok("number".into()),
        "bool" => Ok("boolean".into()),
        other => Err(LlmError::Config(format!("unknown type: {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_string_field() {
        let result = parse_schema_dsl("name str").unwrap();
        assert_eq!(result["type"], "object");
        assert_eq!(result["properties"]["name"]["type"], "string");
        assert_eq!(result["required"][0], "name");
    }

    #[test]
    fn parse_each_type() {
        let result = parse_schema_dsl("a int, b float, c bool, d str").unwrap();
        assert_eq!(result["properties"]["a"]["type"], "integer");
        assert_eq!(result["properties"]["b"]["type"], "number");
        assert_eq!(result["properties"]["c"]["type"], "boolean");
        assert_eq!(result["properties"]["d"]["type"], "string");
    }

    #[test]
    fn parse_multiple_fields() {
        let result = parse_schema_dsl("name str, age int, active bool").unwrap();
        let props = result["properties"].as_object().unwrap();
        assert_eq!(props.len(), 3);
        let required = result["required"].as_array().unwrap();
        assert_eq!(required.len(), 3);
    }

    #[test]
    fn parse_field_with_description() {
        let result = parse_schema_dsl("age int:The person's age").unwrap();
        assert_eq!(result["properties"]["age"]["type"], "integer");
        assert_eq!(
            result["properties"]["age"]["description"],
            "The person's age"
        );
    }

    #[test]
    fn parse_mixed_descriptions() {
        let result = parse_schema_dsl("name str, age int:The age, active bool").unwrap();
        assert!(result["properties"]["name"]["description"].is_null());
        assert_eq!(result["properties"]["age"]["description"], "The age");
        assert!(result["properties"]["active"]["description"].is_null());
    }

    #[test]
    fn parse_default_type_is_string() {
        let result = parse_schema_dsl("name").unwrap();
        assert_eq!(result["properties"]["name"]["type"], "string");
    }

    #[test]
    fn parse_whitespace_tolerance() {
        let result = parse_schema_dsl("  name   str  ,  age   int  ").unwrap();
        assert_eq!(result["properties"]["name"]["type"], "string");
        assert_eq!(result["properties"]["age"]["type"], "integer");
    }

    #[test]
    fn parse_newline_separated() {
        let result = parse_schema_dsl("name str\nage int\nactive bool").unwrap();
        let props = result["properties"].as_object().unwrap();
        assert_eq!(props.len(), 3);
    }

    #[test]
    fn parse_empty_string_error() {
        let result = parse_schema_dsl("");
        assert!(result.is_err());
    }

    #[test]
    fn parse_invalid_type_error() {
        let result = parse_schema_dsl("name xyz");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("unknown type"));
    }

    #[test]
    fn multi_schema_wraps_in_array() {
        let schema = parse_schema_dsl("name str, age int").unwrap();
        let multi = multi_schema(schema.clone());
        assert_eq!(multi["type"], "object");
        assert_eq!(multi["properties"]["items"]["type"], "array");
        assert_eq!(multi["properties"]["items"]["items"], schema);
        assert_eq!(multi["required"][0], "items");
    }

    #[test]
    fn parse_dsl_sets_additional_properties_false() {
        let result = parse_schema_dsl("name str").unwrap();
        assert_eq!(result["additionalProperties"], false);
    }

    #[test]
    fn multi_schema_closes_wrapper_object() {
        let multi = multi_schema(parse_schema_dsl("name str").unwrap());
        assert_eq!(multi["additionalProperties"], false);
    }

    #[test]
    fn close_schema_adds_key_to_root() {
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let closed = close_schema(&schema).unwrap();
        assert_eq!(closed["additionalProperties"], false);
        assert_eq!(closed["properties"], schema["properties"]);
    }

    #[test]
    fn close_schema_recurses_into_properties() {
        let closed = close_schema(&serde_json::json!({
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"geo": {"type": "object", "properties": {}}}
                },
                "name": {"type": "string"}
            }
        }))
        .unwrap();
        let address = &closed["properties"]["address"];
        assert_eq!(address["additionalProperties"], false);
        assert_eq!(address["properties"]["geo"]["additionalProperties"], false);
        assert_eq!(closed["properties"]["name"], serde_json::json!({"type": "string"}));
    }

    #[test]
    fn close_schema_recurses_into_array_items() {
        let closed = close_schema(&serde_json::json!({
            "type": "array",
            "items": {"type": "object", "properties": {}}
        }))
        .unwrap();
        assert_eq!(closed["items"]["additionalProperties"], false);
        assert!(closed.get("additionalProperties").is_none());
    }

    #[test]
    fn close_schema_recurses_into_defs() {
        let closed = close_schema(&serde_json::json!({
            "$ref": "#/$defs/person",
            "$defs": {"person": {"type": "object", "properties": {}}},
            "definitions": {"pet": {"type": "object", "properties": {}}}
        }))
        .unwrap();
        assert_eq!(closed["$defs"]["person"]["additionalProperties"], false);
        assert_eq!(closed["definitions"]["pet"]["additionalProperties"], false);
    }

    #[test]
    fn close_schema_recurses_into_any_of_and_all_of() {
        let closed = close_schema(&serde_json::json!({
            "anyOf": [{"type": "null"}, {"type": "object", "properties": {}}],
            "allOf": [{"type": "object", "properties": {}}]
        }))
        .unwrap();
        assert_eq!(closed["anyOf"][0], serde_json::json!({"type": "null"}));
        assert_eq!(closed["anyOf"][1]["additionalProperties"], false);
        assert_eq!(closed["allOf"][0]["additionalProperties"], false);
    }

    #[test]
    fn close_schema_closes_all_of_branches_with_different_properties() {
        let closed = close_schema(&serde_json::json!({
            "allOf": [
                {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            ]
        }))
        .unwrap();
        assert_eq!(
            closed,
            serde_json::json!({
                "allOf": [
                    {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                        "additionalProperties": false
                    },
                    {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": false
                    }
                ]
            })
        );
    }

    #[test]
    fn close_schema_handles_nullable_object_type() {
        let closed = close_schema(&serde_json::json!({
            "type": ["object", "null"],
            "properties": {}
        }))
        .unwrap();
        assert_eq!(closed["additionalProperties"], false);
    }

    #[test]
    fn close_schema_rejects_explicit_true_with_path() {
        let err = close_schema(&serde_json::json!({
            "type": "object",
            "properties": {
                "address": {"type": "object", "properties": {}, "additionalProperties": true}
            }
        }))
        .unwrap_err();
        assert!(matches!(err, LlmError::Config(_)));
        assert!(
            err.to_string().contains(
                "schema at $.properties.address: additionalProperties must be false or omitted"
            ),
            "{err}"
        );
    }

    #[test]
    fn close_schema_rejects_explicit_true_without_type() {
        let err = close_schema(&serde_json::json!({
            "type": "object",
            "properties": {
                "address": {
                    "properties": {"city": {"type": "string"}},
                    "additionalProperties": true
                }
            }
        }))
        .unwrap_err();
        assert!(
            err.to_string().contains(
                "schema at $.properties.address: additionalProperties must be false or omitted"
            ),
            "{err}"
        );
    }

    #[test]
    fn close_schema_keeps_explicit_false_without_type() {
        let schema = serde_json::json!({
            "properties": {"city": {"type": "string"}},
            "additionalProperties": false
        });
        assert_eq!(close_schema(&schema).unwrap(), schema);
    }

    #[test]
    fn close_schema_rejects_subschema_value() {
        let err = close_schema(&serde_json::json!({
            "type": "array",
            "items": {"type": "object", "additionalProperties": {"type": "string"}}
        }))
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("schema at $.items: additionalProperties must be false or omitted"),
            "{err}"
        );
    }

    #[test]
    fn close_schema_ignores_property_named_additional_properties() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"additionalProperties": {"type": "string"}},
            "additionalProperties": false
        });
        assert_eq!(close_schema(&schema).unwrap(), schema);
    }
}
