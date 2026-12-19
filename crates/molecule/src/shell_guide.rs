//! What a model needs to know about the sandboxed shell, generated from the
//! host's live command list: the `bash` tool description and the hints added
//! to `command not found` errors.
//!
//! The shell is brush over WASI: there is no network, no native binary, no
//! package manager and no compiler, only the host's command components. Models
//! reach for `sed`, `find` and `git rev-parse` out of habit; telling them what
//! exists, and what to use instead, saves a failed call each time.

/// The `git` component's subcommands, one per line. The file belongs to the
/// command (`commands/git/src/main.rs` includes it for its own error message);
/// a test below keeps it in step with the command's dispatch.
const GIT_SUBCOMMANDS: &str = include_str!("../../../commands/git/subcommands.txt");

/// The subcommands the `git` command component supports.
pub fn git_subcommands() -> impl Iterator<Item = &'static str> {
    GIT_SUBCOMMANDS.split_whitespace()
}

/// What an alternative needs to be usable.
#[derive(Clone, Copy)]
enum Needs {
    /// A host command of this name.
    Command(&'static str),
    /// A built-in file tool, offered only in the `tools` action space.
    FileTool,
    /// Nothing: a shell builtin or construct.
    Shell,
}

/// An alternative's text and what it needs to be usable.
type Alternative = (&'static str, Needs);

/// Commonly expected commands the sandbox does not have, and what to use
/// instead. An entry applies only while none of its names is a host command.
const ALTERNATIVES: &[(&[&str], &[Alternative])] = &[
    (
        &["sed", "awk"],
        &[
            ("edit_file", Needs::FileTool),
            ("python3", Needs::Command("python3")),
        ],
    ),
    (
        &["find"],
        &[
            ("`rg --files` (-g GLOB)", Needs::Command("rg")),
            ("glob", Needs::FileTool),
        ],
    ),
    (
        &["grep"],
        &[
            ("rg", Needs::Command("rg")),
            ("the grep tool", Needs::FileTool),
        ],
    ),
    (&["diff"], &[("python3 difflib", Needs::Command("python3"))]),
    (&["xargs"], &[("a bash `while read` loop", Needs::Shell)]),
];

fn usable(needs: Needs, available: &dyn Fn(&str) -> bool, file_tools: bool) -> bool {
    match needs {
        Needs::Command(name) => available(name),
        Needs::FileTool => file_tools,
        Needs::Shell => true,
    }
}

/// The usable alternatives for one entry, joined with `or`; `None` when none is usable.
fn alternatives_text(
    uses: &[Alternative],
    available: &dyn Fn(&str) -> bool,
    file_tools: bool,
) -> Option<String> {
    let usable: Vec<&str> = uses
        .iter()
        .filter(|(_, needs)| usable(*needs, available, file_tools))
        .map(|(text, _)| *text)
        .collect();
    (!usable.is_empty()).then(|| usable.join(" or "))
}

/// The paragraph appended to the `bash` tool description: the sandbox's
/// limits, the commands it has, git's subset and the usual substitutes.
/// `file_tools` is whether `edit_file`, `glob` and `grep` are offered as tools.
pub fn bash_environment(commands: &[String], file_tools: bool) -> String {
    let mut names: Vec<&str> = commands.iter().map(String::as_str).collect();
    names.sort_unstable();
    names.dedup();
    let available = |name: &str| names.binary_search(&name).is_ok();
    let mut text = String::from(
        "This is a sandboxed WASI shell: no network, no native binaries, package managers or compilers. Commands: ",
    );
    if names.is_empty() {
        text.push_str("none beyond bash builtins");
    } else {
        text.push_str(&names.join(" "));
    }
    text.push('.');
    if available("git") {
        text.push_str(" git supports only: ");
        text.push_str(&git_subcommands().collect::<Vec<_>>().join(" "));
        text.push('.');
    }
    let substitutes: Vec<String> = ALTERNATIVES
        .iter()
        .filter(|(missing, _)| !missing.iter().any(|m| available(m)))
        .filter_map(|(missing, uses)| {
            let alt = alternatives_text(uses, &available, file_tools)?;
            Some(format!("{} → {alt}", missing.join("/")))
        })
        .collect();
    if !substitutes.is_empty() {
        text.push_str(" Instead of missing tools use: ");
        text.push_str(&substitutes.join("; "));
        text.push('.');
    }
    text
}

/// The hint line for a command the shell could not find. `available` says
/// whether a host command exists. Only shell-side alternatives are named: the
/// shell does not know which tools the model was offered.
pub fn command_not_found_hint(name: &str, available: &dyn Fn(&str) -> bool) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    let alternative = ALTERNATIVES
        .iter()
        .find(|(missing, _)| missing.contains(&base))
        .and_then(|(_, uses)| alternatives_text(uses, available, false));
    match alternative {
        Some(alt) => format!(
            "hint: {base} is not available in this sandboxed WASI shell; use {alt}. The bash tool description lists the available commands.\n"
        ),
        None => "hint: this sandboxed WASI shell has no native binaries, package managers or compilers. The bash tool description lists the available commands.\n".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stock() -> Vec<String> {
        [
            "cat", "ls", "bash", "git", "jq", "js", "python3", "rg", "sqlite3", "timeout",
        ]
        .map(String::from)
        .to_vec()
    }

    #[test]
    fn git_subcommands_match_the_command_dispatch() {
        let source = include_str!("../../../commands/git/src/main.rs");
        let body = source
            .split_once("fn run(args: &[String], out: &mut Vec<u8>)")
            .expect("git's run()")
            .1;
        let arms = body.split_once("match cmd {").expect("dispatch match").1;
        let arms = arms.split_once("other =>").expect("fallback arm").0;
        let dispatched: Vec<&str> = arms
            .lines()
            .filter_map(|line| line.trim().strip_prefix('"')?.split_once("\" =>"))
            .map(|(name, _)| name)
            .collect();
        assert_eq!(dispatched, git_subcommands().collect::<Vec<_>>());
        assert!(source.contains(r#"include_str!("../subcommands.txt")"#));
    }

    #[test]
    fn description_lists_commands_git_subset_and_substitutes() {
        let text = bash_environment(&stock(), true);
        assert!(text.contains("no network"), "{text}");
        assert!(
            text.contains("Commands: bash cat git jq js ls python3 rg sqlite3 timeout."),
            "{text}"
        );
        assert!(
            text.contains(
                "git supports only: version init add status diff log commit branch checkout show clone fetch pull push."
            ),
            "{text}"
        );
        assert!(text.contains("sed/awk → edit_file or python3"), "{text}");
        assert!(
            text.contains("find → `rg --files` (-g GLOB) or glob"),
            "{text}"
        );
        assert!(text.contains("grep → rg or the grep tool"), "{text}");
        assert!(text.contains("diff → python3 difflib"), "{text}");
    }

    #[test]
    fn description_names_only_offered_alternatives() {
        let text = bash_environment(&["cat".to_string(), "sed".to_string()], false);
        assert!(!text.contains("git supports"), "{text}");
        assert!(
            !text.contains("sed/awk"),
            "a present command needs no substitute: {text}"
        );
        assert!(!text.contains("edit_file"), "no file tools offered: {text}");
        assert!(!text.contains("python3"), "python3 is absent: {text}");
        assert!(text.contains("xargs → a bash `while read` loop"), "{text}");
    }

    #[test]
    fn not_found_hints_name_the_nearest_alternative() {
        let commands = stock();
        let available = |n: &str| commands.iter().any(|c| c == n);
        assert!(command_not_found_hint("sed", &available).contains("use python3."));
        assert!(command_not_found_hint("find", &available).contains("use `rg --files` (-g GLOB)."));
        assert!(command_not_found_hint("/usr/bin/grep", &available).contains("use rg."));
        let generic = command_not_found_hint("cargo", &available);
        assert!(generic.contains("no native binaries"), "{generic}");
        assert!(
            generic.contains("lists the available commands"),
            "{generic}"
        );
        let without_python = command_not_found_hint("sed", &|_: &str| false);
        assert!(
            without_python.contains("no native binaries"),
            "{without_python}"
        );
    }
}
