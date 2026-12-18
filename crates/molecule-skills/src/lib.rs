//! Shared SKILL.md decoding for WASI discovery and host-side MCP verification.
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const HEADER_LIMIT: usize = 64 * 1024;

pub fn revision(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

/// Preserve the complete mapping, including unknown fields, for MCP comparison.
pub fn decode(text: &str) -> Result<(Value, &str), &'static str> {
    let mut lines = text.trim_start_matches('\u{feff}').split_inclusive('\n');
    let delimiter = |s: &str| s.trim_end_matches(['\r', '\n']) == "---";
    let first = lines
        .next()
        .filter(|s| delimiter(s))
        .ok_or("missing frontmatter")?;
    let rest = &text.trim_start_matches('\u{feff}')[first.len()..];
    let mut n = 0;
    for line in lines {
        if delimiter(line) {
            let yaml: serde_yaml::Value =
                serde_yaml::from_str(&rest[..n]).map_err(|_| "invalid YAML")?;
            let fields = serde_json::to_value(yaml).map_err(|_| "invalid metadata")?;
            for key in ["name", "description"] {
                if fields
                    .get(key)
                    .and_then(Value::as_str)
                    .is_none_or(|s| s.trim().is_empty())
                {
                    return Err("missing or invalid skill metadata");
                }
            }
            return Ok((fields, &rest[n + line.len()..]));
        }
        n += line.len();
        if n > HEADER_LIMIT {
            return Err("frontmatter too large");
        }
    }
    Err("unterminated frontmatter")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_delimiters_and_full_mapping() {
        let (v,body)=decode("---\r\nname: x\r\nmetadata: {name: y}\r\ndescription: |-\r\n  first\r\n  second\r\n---\r\nbody").unwrap();
        assert_eq!(v["description"], "first\nsecond");
        assert_eq!(v["metadata"]["name"], "y");
        assert_eq!(body, "body");
    }
    #[test]
    fn rejects_invalid_headers() {
        for fields in [
            "name: x\nname: y\ndescription: d",
            "name: x\ndescription: []",
            "name: x\nmetadata: {description: d}",
            "name: x\ndescription: null",
            "name: x\ndescription: [",
        ] {
            assert!(decode(&format!("---\n{fields}\n---\n")).is_err());
        }
        assert!(decode("---\nname: x\ndescription: d\n----").is_err());
        assert!(
            decode(&format!(
                "---\nname: x\ndescription: {}\n---",
                "x".repeat(HEADER_LIMIT)
            ))
            .is_err()
        );
    }
}
