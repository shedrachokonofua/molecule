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
    fn test_no_skills_adds_nothing_to_the_prompt() {
        assert_eq!(catalog_block(&[]), "");
    }
}
