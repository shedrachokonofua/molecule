//! In-process and rg-based grep.
//!
//! Spec:
//! "grep: spawns rg when `commands()` lists it, otherwise runs IN-PROCESS
//! (regex crate plus a std::fs walk under /work). uutils has no grep."

use regex::RegexBuilder;
use std::path::{Path, PathBuf};

/// Files larger than this are skipped by grep. A whole file is read into memory
/// before it is searched, so the bound caps that memory per file.
pub const MAX_GREP_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Matches beyond this many are dropped, and a note says so. Output is built
/// in memory, so the bound caps its growth before the observation cap applies.
pub const MAX_GREP_MATCHES: usize = 500;

/// Grep execution parameters.
#[derive(Debug, Clone)]
pub struct GrepOptions<'a> {
    pub pattern: &'a str,
    pub path: Option<&'a str>,
    pub case_sensitive: bool,
}

impl<'a> GrepOptions<'a> {
    pub fn new(pattern: &'a str) -> Self {
        Self {
            pattern,
            path: None,
            case_sensitive: true,
        }
    }

    pub fn with_path(mut self, path: Option<&'a str>) -> Self {
        self.path = path;
        self
    }

    pub fn with_case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.case_sensitive = case_sensitive;
        self
    }
}

/// Run in-process grep by recursively walking the directory and applying regex line by line.
pub fn grep_in_process(
    pattern: &str,
    target_path: &Path,
    root_dir: &Path,
    case_sensitive: bool,
) -> Result<String, String> {
    let re = RegexBuilder::new(pattern)
        .case_insensitive(!case_sensitive)
        .build()
        .map_err(|e| format!("invalid regex pattern '{pattern}': {e}"))?;

    let mut output = String::new();
    let mut matches = 0usize;

    if target_path.is_file() {
        grep_file(&re, target_path, root_dir, &mut output, &mut matches)?;
    } else if target_path.is_dir() {
        let mut dirs = vec![target_path.to_path_buf()];
        while let Some(dir) = dirs.pop() {
            let entries = match std::fs::read_dir(&dir) {
                Ok(e) => e,
                Err(_) => continue,
            };

            let mut sorted_entries = Vec::new();
            for entry in entries.flatten() {
                sorted_entries.push(entry);
            }
            // Sort entries for deterministic output
            sorted_entries.sort_by_key(|e| e.path());

            for entry in sorted_entries {
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_symlink() {
                    continue;
                }
                let path = entry.path();
                if file_type.is_dir() {
                    dirs.push(path);
                } else if file_type.is_file() && matches < MAX_GREP_MATCHES {
                    let _ = grep_file(&re, &path, root_dir, &mut output, &mut matches);
                }
            }
        }
    } else {
        return Err(format!("path not found: {}", target_path.display()));
    }

    if matches >= MAX_GREP_MATCHES {
        output.push_str(&format!(
            "[grep stopped: showing first {MAX_GREP_MATCHES} matches]\n"
        ));
    }
    Ok(output)
}

fn grep_file(
    re: &regex::Regex,
    path: &Path,
    root_dir: &Path,
    output: &mut String,
    matches: &mut usize,
) -> Result<(), String> {
    if std::fs::metadata(path).is_ok_and(|m| m.len() > MAX_GREP_FILE_BYTES as u64) {
        return Ok(());
    }
    // Read file if valid UTF-8 text
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Ok(()), // Skip binary or unreadable files
    };

    let display_path = if let Ok(rel) = path.strip_prefix(root_dir) {
        let rel_str = rel.to_string_lossy();
        if rel_str.is_empty() {
            path.to_string_lossy().to_string()
        } else {
            rel_str.to_string()
        }
    } else {
        path.to_string_lossy().to_string()
    };

    for (line_num, line) in content.lines().enumerate() {
        if *matches >= MAX_GREP_MATCHES {
            break;
        }
        if re.is_match(line) {
            output.push_str(&format!("{}:{}:{}\n", display_path, line_num + 1, line));
            *matches += 1;
        }
    }

    Ok(())
}

/// Resolve a target path string relative to root_dir (defaults to `/work`).
pub fn resolve_path(root_dir: &Path, path_str: Option<&str>) -> PathBuf {
    match path_str {
        None | Some("") | Some(".") => root_dir.to_path_buf(),
        Some(p) => {
            let p_path = Path::new(p);
            if p_path.is_absolute() {
                // If it starts with /work, strip /work and join to root_dir, or if root_dir is /work use directly
                if let Ok(rel) = p_path.strip_prefix("/work") {
                    root_dir.join(rel)
                } else {
                    p_path.to_path_buf()
                }
            } else {
                root_dir.join(p_path)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_grep_in_process_finds_matches() {
        let temp = tempdir().unwrap();
        let root = temp.path();

        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        std::fs::write(
            root.join("hello.txt"),
            "hello world\nsecond line\nhello again",
        )
        .unwrap();
        std::fs::write(sub.join("nested.rs"), "fn hello_nested() {}\nfn other() {}").unwrap();

        let result = grep_in_process("hello", root, root, true).unwrap();
        assert!(result.contains("hello.txt:1:hello world"));
        assert!(result.contains("hello.txt:3:hello again"));
        assert!(result.contains("sub/nested.rs:1:fn hello_nested() {}"));
        assert!(!result.contains("second line"));
    }

    #[test]
    fn test_grep_in_process_case_insensitive() {
        let temp = tempdir().unwrap();
        let root = temp.path();

        std::fs::write(root.join("test.txt"), "FooBar\nfoobar\nFOOBAR\nother").unwrap();

        let result = grep_in_process("foobar", root, root, false).unwrap();
        assert_eq!(result.lines().count(), 3);
        assert!(result.contains("test.txt:1:FooBar"));
        assert!(result.contains("test.txt:2:foobar"));
        assert!(result.contains("test.txt:3:FOOBAR"));
    }

    #[test]
    fn test_grep_invalid_regex() {
        let temp = tempdir().unwrap();
        let root = temp.path();

        let result = grep_in_process("[unclosed", root, root, true);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("invalid regex"));
    }

    #[test]
    fn test_grep_skips_files_over_the_size_bound() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let huge = "needle\n".repeat(MAX_GREP_FILE_BYTES / 7 + 1);
        std::fs::write(root.join("huge.txt"), huge).unwrap();
        std::fs::write(root.join("small.txt"), "needle\n").unwrap();

        let result = grep_in_process("needle", root, root, true).unwrap();

        assert_eq!(result, "small.txt:1:needle\n");
    }

    #[test]
    fn test_grep_stops_collecting_matches_at_the_bound() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let lines = "hit\n".repeat(MAX_GREP_MATCHES + 50);
        std::fs::write(root.join("many.txt"), lines).unwrap();

        let result = grep_in_process("hit", root, root, true).unwrap();

        let match_lines = result
            .lines()
            .filter(|l| l.starts_with("many.txt:"))
            .count();
        assert_eq!(match_lines, MAX_GREP_MATCHES);
        assert!(result.ends_with("[grep stopped: showing first 500 matches]\n"));
    }

    #[test]
    fn test_grep_single_file() {
        let temp = tempdir().unwrap();
        let root = temp.path();

        let file = root.join("file.txt");
        std::fs::write(&file, "match this\nskip this").unwrap();

        let result = grep_in_process("match", &file, root, true).unwrap();
        assert_eq!(result.trim(), "file.txt:1:match this");
    }
}
