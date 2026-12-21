//! Structure-aware JSON truncation using water-filling budget allocation.
//!
//! Adapted from `@cloudflare/codemode`'s `truncate.ts` (MIT License): when a
//! serialized JSON object or array exceeds a character budget, it is shrunk in
//! place — largest leaf strings, arrays, and object entries first — so the
//! output remains syntactically valid compact JSON of the same shape, with
//! explicit `--- TRUNCATED ---` markers wherever data was dropped.

use serde_json::{Map, Value};

/// Marker embedded in every truncated string, array tail, and object omission
/// entry so both models and callers can reliably detect structural truncation.
pub const TRUNCATION_MARKER: &str = "--- TRUNCATED ---";

/// Minimum serialized character floor a string or container is worth keeping at.
/// Children that would receive fewer characters than this are dropped in favour
/// of their siblings rather than reduced to a bare marker.
const MIN_SLOT: usize = 128;

/// Pre-sized JSON tree so repeated size queries during water-filling stay O(1).
#[derive(Debug, Clone)]
enum SizedJson {
    Null,
    Bool(bool),
    Number(serde_json::Number, usize),
    String(String, usize),
    Array(Vec<SizedJson>, usize),
    Object(Vec<(String, usize, SizedJson)>, usize),
}

impl SizedJson {
    fn from_value(value: Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(b),
            Value::Number(n) => {
                let len = n.to_string().chars().count();
                Self::Number(n, len)
            }
            Value::String(s) => {
                let len = json_string_char_len(&s);
                Self::String(s, len)
            }
            Value::Array(items) => {
                let children: Vec<SizedJson> = items.into_iter().map(Self::from_value).collect();
                let len = if children.is_empty() {
                    2
                } else {
                    2 + (children.len() - 1) + children.iter().map(Self::size).sum::<usize>()
                };
                Self::Array(children, len)
            }
            Value::Object(map) => {
                let entries: Vec<(String, usize, SizedJson)> = map
                    .into_iter()
                    .map(|(k, v)| {
                        let klen = json_string_char_len(&k);
                        (k, klen, Self::from_value(v))
                    })
                    .collect();
                let len = if entries.is_empty() {
                    2
                } else {
                    2 + (entries.len() - 1)
                        + entries
                            .iter()
                            .map(|(_, klen, v)| klen + 1 + v.size())
                            .sum::<usize>()
                };
                Self::Object(entries, len)
            }
        }
    }

    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::Number(n, _) => Value::Number(n),
            Self::String(s, _) => Value::String(s),
            Self::Array(items, _) => {
                Value::Array(items.into_iter().map(Self::into_value).collect())
            }
            Self::Object(entries, _) => {
                let mut map = Map::with_capacity(entries.len());
                for (k, _, v) in entries {
                    map.insert(k, v.into_value());
                }
                Value::Object(map)
            }
        }
    }

    fn size(&self) -> usize {
        match self {
            Self::Null => 4,
            Self::Bool(true) => 4,
            Self::Bool(false) => 5,
            Self::Number(_, len)
            | Self::String(_, len)
            | Self::Array(_, len)
            | Self::Object(_, len) => *len,
        }
    }

    fn floor_size(&self, max_chars: usize) -> usize {
        match self {
            Self::Null | Self::Bool(_) | Self::Number(_, _) => self.size(),
            Self::String(_, len) | Self::Array(_, len) | Self::Object(_, len) => {
                (*len).min(MIN_SLOT).min((max_chars / 2).max(2))
            }
        }
    }
}

/// Exact character count of `serde_json::to_string(s)` (including quotes and escapes).
fn json_string_char_len(s: &str) -> usize {
    serde_json::to_string(s)
        .map(|serialized| serialized.chars().count())
        .unwrap_or_else(|_| s.chars().count() + 2)
}

/// Exact compact JSON character count of a `Value`.
fn json_value_char_len(v: &Value) -> usize {
    serde_json::to_string(v)
        .map(|serialized| serialized.chars().count())
        .unwrap_or(0)
}

/// Truncate a parsed JSON value structurally so its compact serialization fits
/// within `max_chars` characters.
///
/// Returns `(compact_json, was_shrunk)`:
/// - If the compact serialization already fits within `max_chars`, returns it
///   intact with `was_shrunk = false`.
/// - Otherwise shrinks strings/arrays/objects by water-filling (smallest
///   siblings keep full size, largest absorb the cut) and returns valid compact
///   JSON with `was_shrunk = true`.
pub fn shrink_json_value(value: Value, max_chars: usize) -> (String, bool) {
    let sized = SizedJson::from_value(value);
    if sized.size() <= max_chars {
        let compact = serde_json::to_string(&sized.into_value()).unwrap_or_default();
        return (compact, false);
    }
    let shrunk = shrink(sized, max_chars);
    let compact = serde_json::to_string(&shrunk).unwrap_or_default();
    (compact, true)
}

fn shrink(node: SizedJson, max_chars: usize) -> Value {
    if node.size() <= max_chars {
        return node.into_value();
    }
    match node {
        SizedJson::Null | SizedJson::Bool(_) | SizedJson::Number(_, _) => node.into_value(),
        SizedJson::String(s, _) => Value::String(shrink_string(&s, max_chars)),
        SizedJson::Array(items, _) => Value::Array(shrink_array(items, max_chars)),
        SizedJson::Object(entries, _) => Value::Object(shrink_object(entries, max_chars)),
    }
}

fn prefix_chars(s: &str, count: usize) -> &str {
    match s.char_indices().nth(count) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn shrink_string(value: &str, max_chars: usize) -> String {
    if json_string_char_len(value) <= max_chars {
        return value.to_string();
    }
    if max_chars < 2 {
        return String::new();
    }
    let total_chars = value.chars().count();
    let suffix = format!("... {TRUNCATION_MARKER} {total_chars} chars");
    let suffix_json_overhead = json_string_char_len(&suffix).saturating_sub(2);
    let mut keep = max_chars.saturating_sub(2 + suffix_json_overhead);
    let mut out = format!("{}{suffix}", prefix_chars(value, keep));

    // Escaped characters (\n, \", \\, \uXXXX) expand serialized length; trim
    // down cleanly until the serialized JSON string fits inside `max_chars`.
    while keep > 0 && json_string_char_len(&out) > max_chars {
        let excess = json_string_char_len(&out) - max_chars;
        keep = keep.saturating_sub(excess.max(1));
        out = format!("{}{suffix}", prefix_chars(value, keep));
    }

    if json_string_char_len(&out) <= max_chars {
        return out;
    }

    // Even the suffix alone didn't fit: keep as much of the marker as fits.
    let marker_room = max_chars.saturating_sub(2);
    prefix_chars(TRUNCATION_MARKER, marker_room).to_string()
}

/// Water-filling budget allocation across sibling values: smallest siblings get
/// their full size first; larger siblings split whatever remains equally.
fn allocate(sizes: &[usize], available: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| sizes[i]);
    let mut allocation = vec![0usize; sizes.len()];
    let mut remaining = available;
    let mut count = sizes.len();
    for i in order {
        let share = remaining.checked_div(count).unwrap_or(0);
        let alloc = sizes[i].min(share);
        allocation[i] = alloc;
        remaining = remaining.saturating_sub(alloc);
        count -= 1;
    }
    allocation
}

fn shrink_array(items: Vec<SizedJson>, max_chars: usize) -> Vec<Value> {
    if max_chars < 2 {
        return Vec::new();
    }
    let marker = |dropped: usize| format!("{TRUNCATION_MARKER} {dropped} more items");
    let skeleton = |count: usize| 2 + count.saturating_sub(1);
    let floors: Vec<usize> = items.iter().map(|i| i.floor_size(max_chars)).collect();
    let total_floors: usize = floors.iter().sum();

    let keep = if total_floors + skeleton(items.len()) <= max_chars {
        items.len()
    } else {
        // Size the tail marker for the worst-case dropped count so the actual
        // marker is guaranteed to fit.
        let tail = json_string_char_len(&marker(items.len())) + 1;
        let mut used = skeleton(0) + tail;
        let mut k = 0;
        while k < items.len() && used + floors[k] < max_chars {
            used += floors[k] + 1;
            k += 1;
        }
        k
    };

    let dropped = items.len() - keep;
    let kept: Vec<SizedJson> = items.into_iter().take(keep).collect();
    let tail_cost = if dropped > 0 {
        json_string_char_len(&marker(dropped)) + usize::from(keep > 0)
    } else {
        0
    };
    let available = max_chars.saturating_sub(skeleton(keep) + tail_cost);
    let sizes: Vec<usize> = kept.iter().map(SizedJson::size).collect();
    let allocs = allocate(&sizes, available);

    let mut out: Vec<Value> = kept
        .into_iter()
        .zip(allocs)
        .map(|(item, budget)| shrink(item, budget))
        .collect();

    if dropped > 0 {
        let marker_val = Value::String(marker(dropped));
        let mut candidate = out.clone();
        candidate.push(marker_val.clone());
        if json_value_char_len(&Value::Array(candidate)) <= max_chars {
            out.push(marker_val);
        }
    }
    out
}

fn shrink_object(entries: Vec<(String, usize, SizedJson)>, max_chars: usize) -> Map<String, Value> {
    if max_chars < 2 {
        return Map::new();
    }

    // Avoid shadowing any real key in the object.
    let mut marker_key = TRUNCATION_MARKER.to_string();
    while entries.iter().any(|(k, _, _)| k == &marker_key) {
        marker_key.push(' ');
    }
    let marker_key_len = json_string_char_len(&marker_key);
    let marker_key_cost = marker_key_len + 1;

    let floors: Vec<usize> = entries
        .iter()
        .map(|(_, klen, v)| klen + 1 + v.floor_size(max_chars))
        .collect();
    let floor_of = |chars: usize| chars.min(MIN_SLOT).min((max_chars / 2).max(2));

    // Drop entries with the largest values first until remaining floors + marker fit.
    let mut by_value_size: Vec<usize> = (0..entries.len()).collect();
    by_value_size.sort_by(|&a, &b| entries[b].2.size().cmp(&entries[a].2.size()));

    let mut dropped = vec![false; entries.len()];
    let mut dropped_count = 0usize;
    let mut present = entries.len();
    let mut floors_sum: usize = floors.iter().sum();
    let mut names_len = 0usize;

    let current_cost =
        |present: usize, dropped_count: usize, floors_sum: usize, names_len: usize| {
            let marker = if dropped_count > 0 {
                let prefix_len = format!("{dropped_count} keys omitted: ").chars().count();
                let note_len = prefix_len + names_len + 2 * dropped_count.saturating_sub(1);
                marker_key_cost + floor_of(note_len + 2)
            } else {
                0
            };
            let count = present + usize::from(dropped_count > 0);
            2 + count.saturating_sub(1) + floors_sum + marker
        };

    for idx in by_value_size {
        if current_cost(present, dropped_count, floors_sum, names_len) <= max_chars {
            break;
        }
        dropped[idx] = true;
        dropped_count += 1;
        present -= 1;
        floors_sum = floors_sum.saturating_sub(floors[idx]);
        names_len += entries[idx].1.saturating_sub(2);
    }

    let mut kept: Vec<(String, usize, SizedJson)> = Vec::with_capacity(present + 1);
    let mut omitted_names: Vec<String> = Vec::with_capacity(dropped_count);
    for (idx, entry) in entries.into_iter().enumerate() {
        if dropped[idx] {
            omitted_names.push(entry.0);
        } else {
            kept.push(entry);
        }
    }

    let note = format!(
        "{} keys omitted: {}",
        omitted_names.len(),
        omitted_names.join(", ")
    );

    if current_cost(present, dropped_count, floors_sum, names_len) > max_chars {
        let mut out = Map::new();
        let room = max_chars.saturating_sub(2 + marker_key_cost);
        if room >= 2 {
            out.insert(marker_key, Value::String(shrink_string(&note, room)));
        }
        return out;
    }

    if !omitted_names.is_empty() {
        let note_len = json_string_char_len(&note);
        kept.push((
            marker_key,
            marker_key_len,
            SizedJson::String(note, note_len),
        ));
    }

    let fixed =
        2 + kept.len().saturating_sub(1) + kept.iter().map(|(_, klen, _)| klen + 1).sum::<usize>();
    let available = max_chars.saturating_sub(fixed);
    let sizes: Vec<usize> = kept.iter().map(|(_, _, v)| v.size()).collect();
    let allocs = allocate(&sizes, available);

    let mut out = Map::with_capacity(kept.len());
    for ((k, _, v), budget) in kept.into_iter().zip(allocs) {
        out.insert(k, shrink(v, budget));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn small_json_passes_through_unchanged() {
        let v = json!({"a": 1, "b": ["x", "y"]});
        let (out, shrunk) = shrink_json_value(v.clone(), 500);
        assert!(!shrunk);
        assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), v);
    }

    #[test]
    fn oversized_object_preserves_small_fields_and_shrinks_large_ones() {
        let v = json!({
            "status": "ok",
            "total": 42,
            "huge_log": "a".repeat(10_000),
            "meta": {"source": "clickstack"}
        });
        let (out, shrunk) = shrink_json_value(v, 500);
        assert!(shrunk);
        assert!(
            out.chars().count() <= 500,
            "got {} chars: {out}",
            out.chars().count()
        );
        let parsed: Value = serde_json::from_str(&out).expect("must remain valid JSON");
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["total"], 42);
        assert_eq!(parsed["meta"]["source"], "clickstack");
        assert!(
            parsed["huge_log"]
                .as_str()
                .unwrap()
                .contains(TRUNCATION_MARKER)
        );
    }

    #[test]
    fn oversized_array_keeps_prefix_and_adds_dropped_count_marker() {
        let items: Vec<Value> = (0..500)
            .map(|i| json!({"id": i, "msg": format!("row payload {i:04}")}))
            .collect();
        let (out, shrunk) = shrink_json_value(Value::Array(items), 800);
        assert!(shrunk);
        assert!(
            out.chars().count() <= 800,
            "got {} chars",
            out.chars().count()
        );
        let parsed: Value = serde_json::from_str(&out).expect("must remain valid JSON");
        let arr = parsed.as_array().unwrap();
        assert!(arr.len() > 2);
        assert_eq!(arr[0]["id"], 0);
        let last = arr.last().unwrap().as_str().unwrap();
        assert!(
            last.contains(TRUNCATION_MARKER) && last.contains("more items"),
            "{last}"
        );
    }

    #[test]
    fn wide_object_omits_largest_keys_and_names_them_in_marker() {
        let mut map = Map::new();
        map.insert("id".into(), json!("task-1"));
        for i in 0..40 {
            map.insert(format!("field_{i:02}"), json!("x".repeat(200)));
        }
        let (out, shrunk) = shrink_json_value(Value::Object(map), 600);
        assert!(shrunk);
        assert!(
            out.chars().count() <= 600,
            "got {} chars",
            out.chars().count()
        );
        let parsed: Value = serde_json::from_str(&out).expect("must remain valid JSON");
        assert_eq!(parsed["id"], "task-1");
        let marker = parsed[TRUNCATION_MARKER].as_str().unwrap();
        assert!(marker.contains("keys omitted:"), "{marker}");
    }

    #[test]
    fn escaped_unicode_strings_never_exceed_budget_or_split_codepoints() {
        let v = json!({
            "emoji": "🚀\"\n\\".repeat(2000),
            "ok": true
        });
        let (out, shrunk) = shrink_json_value(v, 300);
        assert!(shrunk);
        assert!(
            out.chars().count() <= 300,
            "got {} chars: {out}",
            out.chars().count()
        );
        let parsed: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(parsed["ok"], true);
    }
}
