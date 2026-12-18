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
        "Available skills (use load_skill with the listed name when relevant):\n{}",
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

#[cfg(test)]
mod tests {
    use super::*;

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
