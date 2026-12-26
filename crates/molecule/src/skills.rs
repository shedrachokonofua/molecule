//! Skill catalog. Each `SKILL.md` under the skills root carries front matter with
//! a `name` and a `description`. Only those two lines reach the system prompt; the
//! model reads the rest of a skill with its normal tools when it needs it.

/// One skill as listed in the system prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
}

/// Parses the `name` and `description` keys from a `SKILL.md` front matter block.
/// Returns `None` when either key is missing or empty, so an incomplete skill is
/// left out of the catalog rather than listed half-described.
pub fn parse_front_matter(text: &str) -> Option<Skill> {
    let (fields, _) = molecule_skills::decode(text).ok()?;
    Some(Skill {
        name: fields["name"].as_str()?.trim().to_owned(),
        description: fields["description"].as_str()?.trim().to_owned(),
    })
}

pub use molecule_skills::revision;

/// Keep the actual directory. A skill's declared name is never a path.
pub fn discover(root: &std::path::Path) -> Vec<(Skill, std::path::PathBuf)> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut skills: Vec<_> = entries
        .flatten()
        .filter_map(|entry| {
            if !entry.file_type().ok()?.is_dir() {
                return None;
            }
            let path = entry.path();
            let file = std::fs::File::open(path.join("SKILL.md")).ok()?;
            use std::io::{BufRead, Read};
            let mut header = Vec::new();
            let mut reader =
                std::io::BufReader::new(file.take((molecule_skills::HEADER_LIMIT + 32) as u64));
            loop {
                let offset = header.len();
                if reader.read_until(b'\n', &mut header).ok()? == 0 {
                    return None;
                }
                if offset > 0 && matches!(&header[offset..], b"---\n" | b"---\r\n" | b"---") {
                    break;
                }
            }
            Some((
                parse_front_matter(std::str::from_utf8(&header).ok()?)?,
                path,
            ))
        })
        .collect();
    skills.sort_by(|a, b| (&a.0.name, &a.1).cmp(&(&b.0.name, &b.1)));
    skills
}

pub fn scan(root: &std::path::Path) -> Vec<Skill> {
    discover(root).into_iter().map(|(skill, _)| skill).collect()
}

/// The system-prompt block listing `skills`, one line each, in name order. Empty
/// when there are no skills, so the prompt is unchanged for a run without them.
pub fn catalog_block(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut sorted: Vec<&Skill> = skills.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let lines: Vec<String> = sorted
        .iter()
        .map(|s| {
            format!(
                "- {}: {}",
                s.name.split_whitespace().collect::<Vec<_>>().join(" "),
                s.description
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        })
        .collect();
    format!(
        "Available skills (check before acting; use load_skill with the exact name for applicable procedures, even for familiar tasks. Skip load_skill for skills already loaded in this conversation unless their instructions were pruned. Follow loaded guidance within your instructions):\n{}",
        lines.join("\n")
    )
}

use serde_json::{Value, json};
use std::path::{Path, PathBuf};

enum Source {
    Local(PathBuf),
    Remote {
        tool: String,
        server: String,
        uri: String,
        revision: String,
    },
}

#[derive(Default)]
pub struct Catalog {
    entries: Vec<(Skill, Source)>,
}

impl Catalog {
    pub fn local(root: &Path) -> Self {
        Self {
            entries: discover(root)
                .into_iter()
                .map(|(skill, path)| (skill, Source::Local(path)))
                .collect(),
        }
    }

    pub fn extend_remote(&mut self, tool: &str, items: &[Value]) {
        self.entries.extend(items.iter().filter_map(|item| {
            let server = item.get("server")?.as_str()?;
            let name = item.get("name")?.as_str()?;
            Some((
                Skill {
                    name: format!("{server}/{name}"),
                    description: item.get("description")?.as_str()?.to_owned(),
                },
                Source::Remote {
                    tool: tool.to_owned(),
                    server: server.to_owned(),
                    uri: item.get("uri")?.as_str()?.to_owned(),
                    revision: item.get("revision")?.as_str()?.to_owned(),
                },
            ))
        }));
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn prompt(&self) -> String {
        let mut visible: Vec<_> = self.entries.iter().map(|(s, _)| s.clone()).collect();
        visible.sort_by(|a, b| a.name.cmp(&b.name));
        let overflow = visible.len() > 64;
        visible.truncate(64);
        let mut text = catalog_block(&visible);
        if overflow {
            text.push_str("\nMore skills available via search_skills.");
        }
        text
    }

    pub fn invoke(
        &self,
        action: &str,
        args: &str,
        remote: impl FnOnce(&str, String) -> Result<String, String>,
    ) -> Result<String, String> {
        let args: Value = serde_json::from_str(args).map_err(|e| e.to_string())?;
        if action == "search_skills" {
            let query = args["query"].as_str().unwrap_or_default().to_lowercase();
            let offset = args["offset"].as_u64().unwrap_or_default() as usize;
            let matches: Vec<_> = self
                .entries
                .iter()
                .filter(|(s, _)| {
                    format!("{} {}", s.name, s.description)
                        .to_lowercase()
                        .contains(&query)
                })
                .skip(offset)
                .take(32)
                .map(|(s, _)| json!({"name":s.name,"description":s.description}))
                .collect();
            return Ok(json!(matches).to_string());
        }
        let name = args["name"].as_str().ok_or("skill name required")?;
        let mut matches = self.entries.iter().filter(|(s, _)| s.name == name);
        let (skill, source) = matches.next().ok_or("unknown skill")?;
        if matches.next().is_some() {
            return Err("ambiguous skill name".into());
        }
        let path = if action == "read_skill_file" {
            Some(args["path"].as_str().ok_or("path required")?)
        } else {
            None
        };
        match source {
            Source::Remote {
                tool,
                server,
                uri,
                revision,
            } => {
                let operation = if path.is_some() { "read" } else { "get" };
                let args = json!({"server":server,"uri":uri,"revision":revision,"action":operation,"path":path});
                remote(tool, args.to_string())
            }
            Source::Local(dir) => {
                let mut file = dir.clone();
                for part in path.unwrap_or("SKILL.md").split('/') {
                    if matches!(part, "" | "." | "..") || part.contains(['\\', ':']) {
                        return Err("invalid skill path".into());
                    }
                    file.push(part);
                    if file
                        .symlink_metadata()
                        .map_err(|e| e.to_string())?
                        .is_symlink()
                    {
                        return Err("skill symlink unsupported".into());
                    }
                }
                use std::io::Read;
                let mut content = String::new();
                let input = std::fs::File::open(&file).map_err(|e| e.to_string())?;
                if !input.metadata().map_err(|e| e.to_string())?.is_file() {
                    return Err("expected regular file".into());
                }
                input
                    .take(1024 * 1024 + 1)
                    .read_to_string(&mut content)
                    .map_err(|e| e.to_string())?;
                if content.len() > 1024 * 1024 {
                    return Err("skill file too large for inline loading".into());
                }
                let mut out = json!({"origin":"local","skill":name,"base":dir,"revision":revision(content.as_bytes())});
                if path.is_some() {
                    out["content"] = json!(content);
                } else {
                    if parse_front_matter(&content).as_ref() != Some(skill) {
                        return Err("skill metadata changed".into());
                    }
                    let mut files: Vec<_> = std::fs::read_dir(dir)
                        .map_err(|e| e.to_string())?
                        .flatten()
                        .take(64)
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect();
                    files.sort();
                    out["files"] = json!(files);
                    out["skillMd"] = json!(content);
                }
                Ok(out.to_string())
            }
        }
    }
}

/// Skills whose full `skillMd` body is currently present verbatim in `history`.
///
/// Maps skill name to its verified revision (if present). Skills whose body was
/// pruned or replaced by an elided stub are omitted so callers know to reload.
pub fn active_skills(
    history: &[crate::react::Message],
) -> std::collections::HashMap<String, Option<String>> {
    use crate::react::Message;
    let mut active = std::collections::HashMap::new();
    let mut calls = std::collections::HashMap::new();
    for message in history {
        match message {
            Message::Assistant { tool_calls, .. } => {
                calls.clear();
                for call in tool_calls.iter().filter(|c| c.name == "load_skill") {
                    calls.insert(&call.id, call);
                }
            }
            Message::Observation {
                call_id,
                output,
                is_error: false,
                ..
            } => {
                let Some(call) = calls.get(call_id) else {
                    continue;
                };
                if let Ok(body) = serde_json::from_str::<Value>(output)
                    && body["skillMd"].is_string()
                    && let Ok(args) = serde_json::from_str::<Value>(&call.args_json)
                    && let Some(name) = args["name"].as_str()
                {
                    let rev = body["revision"].as_str().map(str::to_owned);
                    active.insert(name.to_owned(), rev);
                }
            }
            _ => {}
        }
    }
    active
}

/// Per-run state. No skill bodies or reasoning are retained here.
#[derive(Default)]
pub struct Routing {
    last_evidence: Option<String>,
    seen: usize,
    failed_tools: std::collections::HashSet<String>,
    misses: u8,
}

impl Routing {
    // WIT returns only an optional index. Abstentions and provider failures
    // share one streak, including mixed pairs. Count only calls to decide.
    const MISS_LIMIT: u8 = 2;

    pub fn select(
        &mut self,
        catalog: &Catalog,
        input: &str,
        history: &[crate::react::Message],
        decide: impl FnOnce(&str, &[Skill]) -> Option<usize>,
    ) -> Option<String> {
        use crate::react::Message;
        // Folds reset Routing. While paused, check only appended messages.
        let fresh = history.get(self.seen..).unwrap_or(history);
        self.seen = history.len();
        if fresh.iter().any(|m| matches!(m, Message::User(_))) {
            self.last_evidence = None;
            self.failed_tools.clear();
            self.misses = 0;
        } else if self.misses >= Self::MISS_LIMIT
            && !fresh
                .iter()
                .any(|m| matches!(m, Message::Observation { is_error: true, .. }))
        {
            return None;
        }
        let user = history.iter().rposition(|m| matches!(m, Message::User(_)));
        let mut calls = std::collections::HashMap::new();
        let mut task = input;
        let mut progress = "";
        let mut observations = std::collections::VecDeque::new();
        for message in &history[user.unwrap_or(0)..] {
            match message {
                Message::User(text) => {
                    task = text;
                    progress = "";
                    observations.clear();
                }
                Message::Assistant {
                    text, tool_calls, ..
                } => {
                    calls.clear();
                    calls.extend(tool_calls.iter().map(|c| (&c.id, c)));
                    if !text.is_empty() {
                        progress = text;
                    }
                }
                Message::Observation {
                    call_id,
                    output,
                    is_error,
                    ..
                } => {
                    let Some(call) = calls.get(call_id) else {
                        continue;
                    };
                    match call.name.as_str() {
                        "load_skill" | "search_skills" | "read_skill_file" => {}
                        name if name.starts_with("mcp__") && name.ends_with("__mcp_skills") => {}
                        _ => {
                            // Tool observations carry only a failure bit. Use the
                            // tool name as the class, never volatile output or IDs.
                            if *is_error && !self.failed_tools.contains(&call.name) {
                                self.failed_tools.insert(call.name.clone());
                                self.misses = 0;
                            }
                            if observations.len() == 3 {
                                observations.pop_front();
                            }
                            observations.push_back((&call.name, *is_error, output));
                        }
                    }
                }
                Message::Nudge(_) => {}
            }
        }
        if self.misses >= Self::MISS_LIMIT {
            return None;
        }
        let mut context = task[..task.floor_char_boundary(2048)].to_owned();
        if !progress.is_empty() {
            context.push_str("\nLatest progress: ");
            context.push_str(
                &progress[progress.ceil_char_boundary(progress.len().saturating_sub(1024))..],
            );
        }
        for (name, is_error, output) in observations {
            let snippet = &output[output.ceil_char_boundary(output.len().saturating_sub(1024))..];
            let name = &name[..name.floor_char_boundary(128)];
            context.push_str(&format!("\n{name} (error={is_error}): {snippet}"));
        }
        let digest = revision(context.as_bytes());
        if self.last_evidence.as_ref() == Some(&digest) {
            return None;
        }
        self.last_evidence = Some(digest);
        let active = active_skills(history);
        let mut counts = std::collections::BTreeMap::new();
        for (s, _) in &catalog.entries {
            *counts.entry(&s.name).or_insert(0usize) += 1;
        }
        let mut candidates: Vec<_> = catalog
            .entries
            .iter()
            .filter(|(s, _)| {
                s.name.len() <= 128 && counts[&s.name] == 1 && !active.contains_key(&s.name)
            })
            .map(|(s, _)| Skill {
                name: s.name.clone(),
                description: s.description[..s.description.floor_char_boundary(1024)]
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            })
            .collect();
        candidates.sort_by(|a, b| a.name.cmp(&b.name));
        candidates.truncate(64);
        if candidates.is_empty() {
            return None;
        }
        let selected = decide(&context, &candidates).and_then(|i| candidates.get(i));
        self.misses = if selected.is_some() {
            0
        } else {
            self.misses + 1
        };
        selected.map(|s| s.name.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::react::{Message, ToolCall};

    fn routing_catalog() -> Catalog {
        let mut catalog = Catalog::default();
        for name in ["debug", "test"] {
            catalog.extend_remote("mcp",&[json!({"name":name,"server":"team","description":"workflow","revision":"v1","uri":"skill://test"})]);
        }
        catalog
    }

    fn observe(history: &mut Vec<Message>, name: &str, is_error: bool) {
        let id = history.len().to_string();
        history.push(Message::Assistant {
            text: String::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![ToolCall {
                id: id.clone(),
                name: name.into(),
                args_json: "{}".into(),
            }],
        });
        history.push(Message::Observation {
            output: format!("result {id}"),
            call_id: id,
            blocks: vec![],
            is_error,
        });
    }

    #[test]
    fn only_attempts_count_toward_backoff_and_selection_resets_it() {
        let catalog = routing_catalog();
        let mut routing = Routing::default();
        let mut history = vec![Message::User("task".into())];
        let mut attempts = vec![];
        for step in 1..=6 {
            if step > 2 {
                observe(&mut history, "read_file", false);
            }
            routing.select(&catalog, "task", &history, |_, _| {
                attempts.push(step);
                (step == 3).then_some(0)
            });
        }
        // Step 2 duplicates the evidence. Steps 4 and 5 both abstain.
        assert_eq!(attempts, [1, 3, 4, 5]);
    }

    #[test]
    fn steer_and_first_failure_per_tool_rearm_a_failing_router() {
        let catalog = routing_catalog();
        let mut routing = Routing::default();
        let mut history = vec![Message::User("task".into())];
        let mut attempts = vec![];
        for step in 1..=10 {
            match step {
                1 => {}
                4..=6 => observe(&mut history, "bash", true),
                7 => observe(&mut history, "grep", true),
                10 => history.push(Message::User("task".into())),
                _ => observe(&mut history, "read_file", false),
            }
            routing.select(&catalog, "task", &history, |_, _| {
                attempts.push(step);
                None // The guest also sees None on provider error or timeout.
            });
        }
        assert_eq!(attempts, [1, 2, 4, 5, 7, 8, 10]);
    }

    #[test]
    fn new_evidence_routes_without_sending_skill_bodies_or_reasoning() {
        let catalog = routing_catalog();
        let mut routing = Routing::default();
        let mut history = vec![Message::User("task".into())];
        assert_eq!(
            routing
                .select(&catalog, "task", &history, |_, _| Some(0))
                .as_deref(),
            Some("team/debug")
        );
        assert!(
            routing
                .select(&catalog, "task", &history, |_, _| panic!("duplicate"))
                .is_none()
        );
        let call = |id: &str, name: &str| ToolCall {
            id: id.into(),
            name: name.into(),
            args_json: json!({"name":"team/debug"}).to_string(),
        };
        history.push(Message::Assistant {
            text: "progress".into(),
            reasoning: Some("private".into()),
            reasoning_blocks_json: None,
            tool_calls: vec![call("a", "load_skill"), call("b", "read_file")],
        });
        let observation = |id: &str, output: String| Message::Observation {
            call_id: id.into(),
            output,
            blocks: vec![],
            is_error: false,
        };
        history.push(observation("a", json!({"skillMd":"private"}).to_string()));
        history.push(observation(
            "b",
            format!("{}fresh evidence", "界".repeat(2048)),
        ));
        let selected = routing.select(&catalog, "task", &history, |context, skills| {
            assert!(context.contains("fresh evidence"));
            assert!(!context.contains("private"));
            assert_eq!(skills.len(), 1);
            Some(0)
        });
        assert_eq!(selected.as_deref(), Some("team/test"));
        history[2] = observation("a", "pruned".into());
        history.push(Message::User("new task".into()));
        assert!(
            routing
                .select(&catalog, "task", &history, |context, skills| {
                    assert_eq!(context, "new task");
                    assert_eq!(skills.len(), 2);
                    Some(99)
                })
                .is_none()
        );
    }

    #[test]
    fn load_without_shell_and_read_supporting_files() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("actual-directory");
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        std::fs::write(
            dir.join("SKILL.md"),
            "---\nname: debug\ndescription: D\n---\nbody",
        )
        .unwrap();
        std::fs::write(dir.join("refs/one"), "evidence").unwrap();
        let mut catalog = Catalog::local(root.path());
        catalog.extend_remote("mcp",&[json!({"name":"debug","server":"team","description":"remote","revision":"v1","uri":"skill://debug/SKILL.md"})]);
        assert!(!catalog.prompt().contains("body"));
        let load = catalog
            .invoke("load_skill", r#"{"name":"debug"}"#, |_, _| unreachable!())
            .unwrap();
        assert!(load.contains("body") && !load.contains("evidence"));
        assert!(
            catalog
                .invoke(
                    "read_skill_file",
                    r#"{"name":"debug","path":"refs/one"}"#,
                    |_, _| unreachable!()
                )
                .unwrap()
                .contains("evidence")
        );
        assert!(
            catalog
                .invoke(
                    "read_skill_file",
                    r#"{"name":"debug","path":"../one"}"#,
                    |_, _| unreachable!()
                )
                .is_err()
        );
        catalog
            .invoke("load_skill", r#"{"name":"team/debug"}"#, |tool, req| {
                assert_eq!(tool, "mcp");
                assert!(req.contains("v1"));
                Ok(String::new())
            })
            .unwrap();
    }

    #[test]
    fn folded_description_reaches_catalog() {
        let skill = parse_front_matter(
            "---\nname: debug\ndescription: >-\n  Diagnose defects\n  with evidence.\n---\nprivate",
        )
        .unwrap();
        assert_eq!(
            catalog_block(&[skill]).lines().nth(1),
            Some("- debug: Diagnose defects with evidence.")
        );
    }

    #[test]
    fn test_front_matter_yields_name_and_description() {
        let text = "---\nname: pdf-tools\ndescription: Extract text from PDFs.\n---\n# Body\n";
        assert_eq!(
            parse_front_matter(text),
            Some(Skill {
                name: "pdf-tools".to_string(),
                description: "Extract text from PDFs.".to_string(),
            })
        );
    }

    #[test]
    fn test_quoted_front_matter_values_are_unquoted() {
        let text = "---\nname: \"x\"\ndescription: 'quoted text'\n---\n";
        let skill = parse_front_matter(text).expect("skill");
        assert_eq!(skill.name, "x");
        assert_eq!(skill.description, "quoted text");
    }

    #[test]
    fn test_missing_description_is_not_a_skill() {
        assert_eq!(parse_front_matter("---\nname: x\n---\n"), None);
    }

    #[test]
    fn test_text_without_front_matter_is_not_a_skill() {
        assert_eq!(parse_front_matter("# just a readme\n"), None);
    }

    #[test]
    fn test_catalog_lists_one_line_per_skill_in_name_order() {
        let skills = vec![
            Skill {
                name: "b".to_string(),
                description: "second".to_string(),
            },
            Skill {
                name: "a".to_string(),
                description: "first".to_string(),
            },
        ];
        let block = catalog_block(&skills);
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines[1], "- a: first");
        assert_eq!(lines[2], "- b: second");
        assert_eq!(lines.len(), 3, "one header line and one line per skill");
    }

    #[test]
    fn test_scan_lists_each_skill_directory_with_a_valid_skill_md() {
        let root = tempfile::tempdir().expect("tempdir");
        let pdf = root.path().join("pdf-tools");
        std::fs::create_dir_all(&pdf).expect("mkdir");
        std::fs::write(
            pdf.join("SKILL.md"),
            "---\nname: pdf-tools\ndescription: Extract text from PDFs.\n---\n",
        )
        .expect("write");
        let broken = root.path().join("broken");
        std::fs::create_dir_all(&broken).expect("mkdir");
        std::fs::write(broken.join("SKILL.md"), "no front matter\n").expect("write");
        std::fs::create_dir_all(root.path().join("no-file")).expect("mkdir");

        assert_eq!(
            scan(root.path()),
            vec![Skill {
                name: "pdf-tools".to_string(),
                description: "Extract text from PDFs.".to_string(),
            }]
        );
    }

    #[test]
    fn test_scan_of_a_missing_root_finds_no_skills() {
        let root = tempfile::tempdir().expect("tempdir");
        assert_eq!(scan(&root.path().join("absent")), Vec::new());
    }

    #[test]
    fn test_no_skills_adds_nothing_to_the_prompt() {
        assert_eq!(catalog_block(&[]), "");
    }
}
