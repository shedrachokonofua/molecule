//! Canonical JSON Schema → TypeScript signature renderer and lightweight local
//! argument validator for MCP tools.
//!
//! Kept intentionally compact and conservative: handles the JSON Schema subset
//! used across real MCP servers (objects, required/optional properties, arrays,
//! primitives, nullable types, `enum`, `const`, `anyOf`/`oneOf`/`allOf`, and
//! local `$ref` with cycle/depth guards) and falls back cleanly to `unknown` /
//! `Record<string, unknown>` rather than rejecting valid calls.

use std::collections::HashSet;

use serde_json::Value;

/// Maximum recursion depth when rendering nested JSON Schemas to TypeScript.
const MAX_SCHEMA_DEPTH: usize = 4;

/// Maximum properties rendered inline for an object schema before truncating.
const MAX_INLINE_PROPS: usize = 24;

/// Maximum compact signature length before simplifying to `Record<string, unknown>`.
const MAX_COMPACT_SIG_CHARS: usize = 220;

/// Renders a JSON Schema object into a compact TypeScript type expression.
pub fn schema_to_ts(schema: &Value) -> String {
    render_type(schema, schema, 0, &mut HashSet::new())
}

/// Renders a canonical TypeScript function signature for a tool:
/// `name(args: { ... }): ReturnType`.
pub fn format_ts_signature(name: &str, input: &Value, output: Option<&Value>) -> String {
    let params = schema_to_ts(input);
    let ret = output.map(schema_to_ts).unwrap_or_else(|| "unknown".into());
    format!("{name}(args: {params}): {ret}")
}

/// Renders an ultra-compact inventory entry for deferred tool listings,
/// returning `None` when the tool's parameter signature is too large to inline.
pub fn format_compact_inventory_sig(name: &str, input: &Value) -> Option<String> {
    let props = input.get("properties").and_then(Value::as_object);
    let Some(props) = props else {
        return Some(format!("{name}()"));
    };
    if props.is_empty() {
        return Some(format!("{name}()"));
    }
    if props.len() > 6 {
        return None;
    }
    let req: HashSet<&str> = input
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    let mut parts = Vec::with_capacity(keys.len());
    for k in keys {
        let ty = render_type(&props[k], input, 2, &mut HashSet::new());
        let opt = if req.contains(k.as_str()) { "" } else { "?" };
        parts.push(format!("{}{opt}: {ty}", format_prop_key(k)));
    }
    let sig = format!("{name}({{ {} }})", parts.join(", "));
    (sig.chars().count() <= MAX_COMPACT_SIG_CHARS).then_some(sig)
}

/// Extracts concise `param: description` hints for documented parameters.
pub fn format_param_docs(input: &Value, max_params: usize) -> Vec<String> {
    let Some(props) = input.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    let req: HashSet<&str> = input
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    // Required parameters first, then alphabetical.
    keys.sort_by(|a, b| {
        req.contains(b.as_str())
            .cmp(&req.contains(a.as_str()))
            .then_with(|| a.cmp(b))
    });
    let mut docs = Vec::new();
    for k in keys {
        if docs.len() >= max_params {
            break;
        }
        if let Some(desc) = props[k].get("description").and_then(Value::as_str) {
            let first = desc.lines().next().unwrap_or("").trim();
            if !first.is_empty() {
                let short = if first.chars().count() > 120 {
                    let cut: String = first.chars().take(117).collect();
                    format!("{cut}...")
                } else {
                    first.to_owned()
                };
                docs.push(format!("{k}: {short}"));
            }
        }
    }
    docs
}

/// Validates `args` against the supported subset of JSON Schema `schema`.
///
/// Returns a list of human-readable field-level diagnostics (empty = valid).
/// Unsupported or dynamic schema keywords are treated conservatively so
/// server-side validation remains authoritative.
pub fn validate_tool_args(schema: &Value, args: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    validate_node(
        schema,
        schema,
        args,
        "",
        0,
        &mut HashSet::new(),
        &mut errors,
    );
    errors
}

/// Suggests up to `limit` valid tool names closest to `query` on `server`
/// (or across all candidates if `candidates` are already filtered).
pub fn suggest_similar_names<'a>(
    candidates: impl IntoIterator<Item = &'a str>,
    query: &str,
    limit: usize,
) -> Vec<String> {
    let q = query.to_lowercase();
    let mut scored: Vec<(usize, &str)> = candidates
        .into_iter()
        .filter_map(|cand| {
            let c = cand.to_lowercase();
            let dist = levenshtein(&q, &c);
            let max_dist = (q.len().max(c.len()) / 2).max(3);
            let sub = c.contains(&q) || q.contains(&c);
            if sub || dist <= max_dist {
                // Prioritize prefix/substring matches, then smallest edit distance.
                let rank = if c.starts_with(&q) {
                    0
                } else if sub {
                    1
                } else {
                    2 + dist
                };
                Some((rank, cand))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, s)| s.to_owned())
        .collect()
}

fn format_prop_key(key: &str) -> String {
    let valid_ident = !key.is_empty()
        && key.chars().enumerate().all(|(i, c)| {
            if i == 0 {
                c.is_ascii_alphabetic() || c == '_' || c == '$'
            } else {
                c.is_ascii_alphanumeric() || c == '_' || c == '$'
            }
        });
    if valid_ident {
        key.to_owned()
    } else {
        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""))
    }
}

fn resolve_local_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    root.pointer(pointer)
}

fn render_type(
    schema: &Value,
    root: &Value,
    depth: usize,
    visited_refs: &mut HashSet<String>,
) -> String {
    if depth > MAX_SCHEMA_DEPTH {
        return "unknown".to_owned();
    }
    let Some(obj) = schema.as_object() else {
        return "unknown".to_owned();
    };

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
        if !visited_refs.insert(reference.to_owned()) {
            return "unknown".to_owned();
        }
        let rendered = resolve_local_ref(root, reference)
            .map(|target| render_type(target, root, depth + 1, visited_refs))
            .unwrap_or_else(|| "unknown".to_owned());
        visited_refs.remove(reference);
        return rendered;
    }

    if let Some(c) = obj.get("const") {
        return serde_json::to_string(c).unwrap_or_else(|_| "unknown".to_owned());
    }

    if let Some(values) = obj.get("enum").and_then(Value::as_array)
        && !values.is_empty()
    {
        let mut parts: Vec<String> = values
            .iter()
            .take(12)
            .filter_map(|v| serde_json::to_string(v).ok())
            .collect();
        if values.len() > 12 {
            parts.push("...".to_owned());
        }
        return parts.join(" | ");
    }

    for union_key in ["anyOf", "oneOf"] {
        if let Some(variants) = obj.get(union_key).and_then(Value::as_array)
            && !variants.is_empty()
        {
            let mut rendered = Vec::new();
            for v in variants.iter().take(8) {
                let t = render_type(v, root, depth + 1, visited_refs);
                if !rendered.contains(&t) {
                    rendered.push(t);
                }
            }
            if !rendered.is_empty() {
                return rendered.join(" | ");
            }
        }
    }

    if let Some(all) = obj.get("allOf").and_then(Value::as_array)
        && !all.is_empty()
    {
        let mut rendered = Vec::new();
        for v in all.iter().take(6) {
            let t = render_type(v, root, depth + 1, visited_refs);
            if t != "unknown" && !rendered.contains(&t) {
                rendered.push(t);
            }
        }
        if !rendered.is_empty() {
            return rendered.join(" & ");
        }
    }

    if let Some(types) = obj.get("type").and_then(Value::as_array) {
        let mut rendered = Vec::new();
        for t in types {
            if let Some(name) = t.as_str() {
                let part = render_primitive_or_compound(name, obj, root, depth, visited_refs);
                if !rendered.contains(&part) {
                    rendered.push(part);
                }
            }
        }
        if !rendered.is_empty() {
            return rendered.join(" | ");
        }
    }

    if let Some(ty) = obj.get("type").and_then(Value::as_str) {
        let mut base = render_primitive_or_compound(ty, obj, root, depth, visited_refs);
        if obj.get("nullable").and_then(Value::as_bool) == Some(true)
            && base != "null"
            && !base.contains("null")
        {
            base.push_str(" | null");
        }
        return base;
    }

    if obj.contains_key("properties") {
        return render_object(obj, root, depth, visited_refs);
    }

    "unknown".to_owned()
}

fn render_primitive_or_compound(
    ty: &str,
    obj: &serde_json::Map<String, Value>,
    root: &Value,
    depth: usize,
    visited_refs: &mut HashSet<String>,
) -> String {
    match ty {
        "string" => "string".to_owned(),
        "number" | "integer" => "number".to_owned(),
        "boolean" => "boolean".to_owned(),
        "null" => "null".to_owned(),
        "array" => {
            let item = obj
                .get("items")
                .map(|it| render_type(it, root, depth + 1, visited_refs))
                .unwrap_or_else(|| "unknown".to_owned());
            if item.contains(" | ") || item.contains(" & ") {
                format!("({item})[]")
            } else {
                format!("{item}[]")
            }
        }
        "object" => render_object(obj, root, depth, visited_refs),
        _ => "unknown".to_owned(),
    }
}

fn render_object(
    obj: &serde_json::Map<String, Value>,
    root: &Value,
    depth: usize,
    visited_refs: &mut HashSet<String>,
) -> String {
    let Some(props) = obj.get("properties").and_then(Value::as_object) else {
        if let Some(add) = obj.get("additionalProperties").filter(|v| v.is_object()) {
            let val_ty = render_type(add, root, depth + 1, visited_refs);
            return format!("Record<string, {val_ty}>");
        }
        return "Record<string, unknown>".to_owned();
    };
    if props.is_empty() {
        return "Record<string, unknown>".to_owned();
    }
    let req: HashSet<&str> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    let mut rendered = Vec::with_capacity(keys.len().min(MAX_INLINE_PROPS));
    for k in keys.iter().take(MAX_INLINE_PROPS) {
        let opt = if req.contains(k.as_str()) { "" } else { "?" };
        let val_ty = render_type(&props[*k], root, depth + 1, visited_refs);
        rendered.push(format!("{}{opt}: {val_ty}", format_prop_key(k)));
    }
    if keys.len() > MAX_INLINE_PROPS {
        rendered.push(format!("/* +{} more */", keys.len() - MAX_INLINE_PROPS));
    }
    format!("{{ {} }}", rendered.join("; "))
}

fn validate_node(
    schema: &Value,
    root: &Value,
    val: &Value,
    path: &str,
    depth: usize,
    visited_refs: &mut HashSet<String>,
    errors: &mut Vec<String>,
) {
    if depth > MAX_SCHEMA_DEPTH + 2 || errors.len() >= 8 {
        return;
    }
    let Some(obj) = schema.as_object() else {
        return;
    };

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
        if !visited_refs.insert(reference.to_owned()) {
            return;
        }
        if let Some(target) = resolve_local_ref(root, reference) {
            validate_node(target, root, val, path, depth + 1, visited_refs, errors);
        }
        visited_refs.remove(reference);
        return;
    }

    // Be conservative with composite schemas (anyOf/oneOf/allOf): let the server validate.
    if obj.contains_key("anyOf") || obj.contains_key("oneOf") || obj.contains_key("allOf") {
        return;
    }

    let field = if path.is_empty() { "arguments" } else { path };

    if val.is_null() && obj.get("nullable").and_then(Value::as_bool) == Some(true) {
        return;
    }

    if let Some(expected_const) = obj.get("const")
        && val != expected_const
    {
        errors.push(format!(
            "{field}: expected constant {expected_const}, got {val}"
        ));
        return;
    }

    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
        && !enum_vals.is_empty()
        && !enum_vals.contains(val)
    {
        let allowed: Vec<String> = enum_vals.iter().take(10).map(ToString::to_string).collect();
        errors.push(format!(
            "{field}: invalid value {val}; expected one of [{}]",
            allowed.join(", ")
        ));
        return;
    }

    if let Some(type_val) = obj.get("type") {
        let allowed_types: Vec<&str> = match type_val {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !allowed_types.is_empty() && !allowed_types.iter().any(|t| value_matches_type(val, t)) {
            errors.push(format!(
                "{field}: expected {}, got {}",
                allowed_types.join(" | "),
                json_type_name(val)
            ));
            return;
        }
    }

    if let Some(arr) = val.as_array()
        && let Some(item_schema) = obj.get("items").filter(|v| v.is_object())
    {
        for (i, item) in arr.iter().take(16).enumerate() {
            let child = format!("{field}[{i}]");
            validate_node(
                item_schema,
                root,
                item,
                &child,
                depth + 1,
                visited_refs,
                errors,
            );
        }
    }

    if let Some(map) = val.as_object() {
        if let Some(required) = obj.get("required").and_then(Value::as_array) {
            for req in required.iter().filter_map(Value::as_str) {
                if !map.contains_key(req) {
                    let missing = if path.is_empty() {
                        req.to_owned()
                    } else {
                        format!("{path}.{req}")
                    };
                    errors.push(format!("missing required parameter `{missing}`"));
                }
            }
        }
        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            let disallow_extra =
                obj.get("additionalProperties").and_then(Value::as_bool) == Some(false);
            for (k, v) in map {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                if let Some(prop_schema) = props.get(k) {
                    validate_node(
                        prop_schema,
                        root,
                        v,
                        &child,
                        depth + 1,
                        visited_refs,
                        errors,
                    );
                } else if disallow_extra {
                    let valid: Vec<&str> = props.keys().map(String::as_str).collect();
                    let hints = suggest_similar_names(valid, k, 2);
                    if hints.is_empty() {
                        errors.push(format!("unexpected parameter `{child}`"));
                    } else {
                        errors.push(format!(
                            "unexpected parameter `{child}` (did you mean {}?)",
                            hints.join(" or ")
                        ));
                    }
                }
            }
        }
    }
}

fn value_matches_type(val: &Value, ty: &str) -> bool {
    match ty {
        "string" => val.is_string(),
        "number" => val.is_number(),
        "integer" => val.is_i64() || val.is_u64(),
        "boolean" => val.is_boolean(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        "null" => val.is_null(),
        _ => true,
    }
}

fn json_type_name(val: &Value) -> &'static str {
    match val {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn renders_real_mcp_schemas_to_compact_typescript() {
        let input = json!({
            "type": "object",
            "properties": {
                "connectionId": { "type": "string", "description": "Connection ID" },
                "sql": { "type": "string", "description": "ClickHouse SQL query" },
                "limit": { "type": ["integer", "null"] },
                "mode": { "type": "string", "enum": ["fast", "full"] },
                "filters": { "type": "array", "items": { "type": "string" } },
                "x-header": { "type": "string" }
            },
            "required": ["connectionId", "sql"]
        });
        let output = json!({
            "type": "object",
            "properties": {
                "rows": { "type": "integer" }
            },
            "required": ["rows"]
        });
        let sig = format_ts_signature("clickstack_sql", &input, Some(&output));
        assert_eq!(
            sig,
            r#"clickstack_sql(args: { connectionId: string; filters?: string[]; limit?: number | null; mode?: "fast" | "full"; sql: string; "x-header"?: string }): { rows: number }"#
        );
    }

    #[test]
    fn handles_local_refs_and_cycles_safely() {
        let recursive = json!({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "next": { "$ref": "#/$defs/Node" }
                    },
                    "required": ["name"]
                }
            },
            "type": "object",
            "properties": {
                "root": { "$ref": "#/$defs/Node" }
            },
            "required": ["root"]
        });
        let ts = schema_to_ts(&recursive);
        assert!(
            ts.contains("root: { name: string; next?: unknown }"),
            "{ts}"
        );
    }

    #[test]
    fn validates_required_types_enums_and_extra_props() {
        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": { "type": "string" },
                "limit": { "type": "integer" },
                "mode": { "type": "string", "enum": ["fast", "deep"] }
            },
            "required": ["query"]
        });

        assert!(validate_tool_args(&schema, &json!({"query": "ok", "limit": 5})).is_empty());

        let errs = validate_tool_args(
            &schema,
            &json!({"limit": "five", "mode": "turbo", "quey": "typo"}),
        );
        assert!(
            errs.iter()
                .any(|e| e.contains("missing required parameter `query`")),
            "{errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("limit: expected integer")),
            "{errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("mode: invalid value")),
            "{errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("did you mean query")),
            "{errs:?}"
        );
    }

    #[test]
    fn suggests_misspelled_tool_names() {
        let names = [
            "clickstack_sql",
            "clickstack_search",
            "sourcegull_read_file",
        ];
        let got = suggest_similar_names(names, "clickstack_sq", 2);
        assert_eq!(got.first().map(String::as_str), Some("clickstack_sql"));
    }
}
