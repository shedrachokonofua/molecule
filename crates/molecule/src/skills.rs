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
    let body = text.strip_prefix("---")?;
    let (front, _) = body.split_once("\n---")?;
    let name = front_value(front, "name")?;
    let description = front_value(front, "description")?;
    Some(Skill { name, description })
}

fn front_value(front: &str, key: &str) -> Option<String> {
    front.lines().find_map(|line| {
        let (k, v) = line.split_once(':')?;
        if k.trim() != key {
            return None;
        }
        let value = v.trim().trim_matches(|c| c == '"' || c == '\'').trim();
        (!value.is_empty()).then(|| value.to_string())
    })
}

/// Every skill under `root`: each subdirectory with a `SKILL.md` whose front matter
/// is complete. A missing root has no skills.
pub fn scan(root: &std::path::Path) -> Vec<Skill> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut skills: Vec<Skill> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| std::fs::read_to_string(entry.path().join("SKILL.md")).ok())
        .filter_map(|text| parse_front_matter(&text))
        .collect();
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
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
        .map(|s| format!("- {}: {}", s.name, s.description))
        .collect();
    format!(
        "Skills available under /skills (read a SKILL.md with bash when a task calls for one):\n{}",
        lines.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
