//! A git porcelain subset over libgit2, built as a WASI component.
//!
//! Output mirrors native git 2.39 for the supported subcommands so that the
//! parity test can compare stdout byte-for-byte. Hooks never run: libgit2 does
//! not execute them, and nothing here calls one.

use git2::{
    BranchType, CheckoutNotificationType, Commit, Delta, DiffFindOptions, DiffFormat, DiffOptions,
    ErrorCode, IndexAddOption, Oid, Repository, RepositoryInitOptions, Signature, Sort, Status,
    StatusOptions, Time,
};
use std::env;
use std::io::{self, Write};
use std::path::Path;

mod remote;
mod transport;

pub type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

/// The subcommands `run` dispatches, one per line. The SDK includes the same
/// file to describe git to the model; its test keeps the two in step.
const SUBCOMMANDS: &str = include_str!("../subcommands.txt");

/// A command native git refuses with exit 1 rather than a fatal (exit 128). The message is
/// printed to stderr without a `fatal:` prefix; `Silent` exits 1 with nothing on stderr,
/// for refusals whose explanation is already on stdout.
#[derive(Debug)]
enum Refusal {
    Message(String),
    Silent,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Message(msg) => f.write_str(msg),
            Refusal::Silent => Ok(()),
        }
    }
}

impl std::error::Error for Refusal {}

/// A bad option argument that native git reports as `error:` with exit 128, where a
/// `fatal:` would print the prefix instead.
#[derive(Debug)]
struct OptionError(String);

impl std::fmt::Display for OptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OptionError {}

fn checkout_conflict(paths: &[String]) -> Refusal {
    use std::fmt::Write as _;
    let mut msg = String::from(
        "error: Your local changes to the following files would be overwritten by checkout:\n",
    );
    for path in paths {
        let _ = writeln!(msg, "\t{path}");
    }
    msg.push_str("Please commit your changes or stash them before you switch branches.\nAborting");
    Refusal::Message(msg)
}

fn main() {
    if let Some(cwd) = wasi::cli::environment::initial_cwd() {
        let _ = env::set_current_dir(cwd);
    }
    if let Err(error) = transport::register() {
        eprintln!("fatal: {error}");
        wasi::cli::exit::exit_with_code(128);
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out = Vec::new();
    let code = match run(&args, &mut out) {
        Ok(()) => 0,
        Err(e) => report(e.as_ref()),
    };
    let _ = io::stdout().write_all(&out);
    let _ = io::stdout().flush();
    // `exit_with_code` is the only way to return a code other than 0 or 1 from a
    // wasi:cli/run guest: returning `ExitCode` collapses every failure to 1.
    wasi::cli::exit::exit_with_code(code);
}

/// Prints the error the way native git does and returns its exit code.
fn report(e: &(dyn std::error::Error + 'static)) -> u8 {
    if let Some(refusal) = e.downcast_ref::<Refusal>() {
        if let Refusal::Message(_) = refusal {
            eprintln!("{refusal}");
        }
        return 1;
    }
    if e.is::<OptionError>() {
        eprintln!("error: {e}");
        return 128;
    }
    eprintln!("fatal: {e}");
    128
}

/// Splits bundled short options (`-qm msg` → `-q -m msg`) the way git's parser does.
/// A bundle is expanded only when every letter is a known flag, so paths and messages
/// that merely start with `-` pass through. A value-taking flag (`m`, `n`) ends the
/// bundle: the rest of the token is its value, as in `-mmsg`.
fn expand_short_bundles(args: &[String]) -> Vec<String> {
    const FLAGS: &str = "qsbn";
    const VALUE_FLAGS: &str = "mn";
    let mut out = Vec::with_capacity(args.len());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let letters = match arg.strip_prefix('-') {
            Some(l) if !l.is_empty() && !l.starts_with('-') => l,
            _ => {
                out.push(arg.clone());
                continue;
            }
        };
        let known = letters
            .chars()
            .all(|c| FLAGS.contains(c) || VALUE_FLAGS.contains(c));
        if !known || letters.len() < 2 {
            out.push(arg.clone());
            continue;
        }
        for (i, c) in letters.char_indices() {
            out.push(format!("-{c}"));
            if VALUE_FLAGS.contains(c) {
                let value = &letters[i + c.len_utf8()..];
                if value.is_empty() {
                    if let Some(next) = iter.next() {
                        out.push(next.clone());
                    }
                } else {
                    out.push(value.to_string());
                }
                break;
            }
        }
    }
    out
}

/// The version line `git --version` and `git version` print: native git 2.39's
/// output format, naming this component as what implements it.
const VERSION_LINE: &str = "git version 2.39.0 (molecule libgit2 subset)";

/// `init.defaultBranch` from `-c`, else native git 2.39's default.
static DEFAULT_BRANCH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// `-c` keys whose native effect this component already has: it never signs,
/// colours, pages or prints advice.
fn config_is_inert(key: &str) -> bool {
    matches!(
        key,
        "commit.gpgsign" | "tag.gpgsign" | "core.pager" | "safe.directory"
    ) || ["color.", "pager.", "advice."]
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

/// Applies one `-c name=value`. An identity key fills the matching
/// `GIT_AUTHOR_*`/`GIT_COMMITTER_*` variable only when it is unset, because
/// native git lets those variables win over configuration.
fn apply_config(pair: &str) -> Result<()> {
    let (key, value) = pair.split_once('=').unwrap_or((pair, "true"));
    let key = key.to_ascii_lowercase();
    match key.as_str() {
        "user.name" | "user.email" => {
            let suffix = if key == "user.name" { "NAME" } else { "EMAIL" };
            for role in ["GIT_AUTHOR", "GIT_COMMITTER"] {
                let var = format!("{role}_{suffix}");
                if env::var_os(&var).is_none() {
                    env::set_var(var, value);
                }
            }
        }
        "init.defaultbranch" => {
            let _ = DEFAULT_BRANCH.set(value.to_string());
        }
        _ if config_is_inert(&key) => {}
        _ => return Err(OptionError(format!("unsupported configuration '{key}' for -c")).into()),
    }
    Ok(())
}

/// Consumes git's global options (`-C <path>`, `-c <name>=<value>`,
/// `--no-pager`, `--version`) and returns the subcommand and its arguments.
/// `None` means the options answered the call themselves.
fn global_options<'a>(args: &'a [String], out: &mut Vec<u8>) -> Result<Option<&'a [String]>> {
    let mut index = 0;
    while let Some(arg) = args.get(index) {
        match arg.as_str() {
            "-C" | "-c" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    OptionError(format!("switch `{}' requires a value", &arg[1..]))
                })?;
                if arg == "-C" {
                    if !value.is_empty() {
                        env::set_current_dir(value)
                            .map_err(|e| format!("cannot change to '{value}': {e}"))?;
                    }
                } else {
                    apply_config(value)?;
                }
                index += 2;
            }
            "--no-pager" | "--no-replace-objects" => index += 1,
            "--version" => {
                writeln!(out, "{VERSION_LINE}")?;
                return Ok(None);
            }
            _ => return Ok(Some(&args[index..])),
        }
    }
    Ok(Some(&args[index..]))
}

fn run(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let args = expand_short_bundles(args);
    let Some(args) = global_options(&args, out)? else {
        return Ok(());
    };
    let (cmd, rest) = match args.split_first() {
        Some((c, r)) => (c.as_str(), r),
        None => return Err("no subcommand given".into()),
    };
    match cmd {
        "version" => {
            writeln!(out, "{VERSION_LINE}")?;
            Ok(())
        }
        "init" => cmd_init(rest, out),
        "add" => cmd_add(rest),
        "status" => cmd_status(rest, out),
        "diff" => cmd_diff(rest, out),
        "log" => cmd_log(rest, out),
        "commit" => cmd_commit(rest, out),
        "branch" => cmd_branch(rest, out),
        "checkout" => cmd_checkout(rest),
        "show" => cmd_show(rest, out),
        "clone" => remote::clone(rest, out),
        "fetch" => remote::fetch(rest, out),
        "pull" => remote::pull(rest, out),
        "push" => remote::push(rest, out),
        other => Err(format!(
            "unsupported subcommand '{other}' (supported: {})",
            SUBCOMMANDS.split_whitespace().collect::<Vec<_>>().join(", ")
        )
        .into()),
    }
}

fn open() -> Result<Repository> {
    Ok(Repository::discover(".")?)
}

fn cmd_init(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let quiet = args.iter().any(|a| a == "-q" || a == "--quiet");
    let dir = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map_or(".", String::as_str);
    std::fs::create_dir_all(dir)?;
    let existed = Repository::open(dir).is_ok_and(|r| !r.is_bare() && r.workdir().is_some());
    let mut opts = RepositoryInitOptions::new();
    opts.initial_head(DEFAULT_BRANCH.get().map_or("master", String::as_str));
    let repo = Repository::init_opts(dir, &opts)?;
    if quiet {
        return Ok(());
    }
    let git_dir = repo
        .path()
        .canonicalize()
        .unwrap_or_else(|_| repo.path().to_path_buf());
    let banner = if existed {
        "Reinitialized existing Git repository in"
    } else {
        "Initialized empty Git repository in"
    };
    writeln!(out, "{banner} {}/", git_dir.display())?;
    Ok(())
}

fn cmd_add(paths: &[String]) -> Result<()> {
    let repo = open()?;
    let mut index = repo.index()?;
    if paths.is_empty() {
        return Err("nothing specified, nothing added".into());
    }
    for path in paths {
        let tracked = index.get_path(Path::new(path), 0).is_some();
        let on_disk = Path::new(path).exists();
        if !tracked && !on_disk {
            return Err(format!("pathspec '{path}' did not match any files").into());
        }
    }
    index.add_all(paths.iter(), IndexAddOption::DEFAULT, None)?;
    index.update_all(paths.iter(), None)?;
    index.write()?;
    Ok(())
}

/// The options native `git status` uses by default: untracked directories are collapsed
/// to one entry (a nested repository is one such entry), ignored files are hidden, and
/// renames are detected in both the index and the worktree.
fn status_options() -> StatusOptions {
    let mut opts = StatusOptions::new();
    opts.include_untracked(true)
        .recurse_untracked_dirs(false)
        .include_ignored(false)
        .renames_head_to_index(true)
        .renames_index_to_workdir(true);
    opts
}

/// One line of `git status`: the path, its status bits, and the rename source when the
/// entry is a rename (native prints `old -> new`).
struct StatusEntry {
    path: String,
    from: Option<String>,
    status: Status,
}

impl StatusEntry {
    /// The path as native prints it: `new`, or `old -> new` for a rename.
    fn label(&self) -> String {
        match &self.from {
            Some(from) => format!("{from} -> {}", self.path),
            None => self.path.clone(),
        }
    }
}

fn status_entries(repo: &Repository) -> Result<Vec<StatusEntry>> {
    let statuses = repo.statuses(Some(&mut status_options()))?;
    Ok(statuses
        .iter()
        .map(|e| {
            let rename = e
                .head_to_index()
                .or_else(|| e.index_to_workdir())
                .filter(|d| d.status() == Delta::Renamed);
            let (path, from) = match rename {
                Some(d) => (
                    d.new_file().path(),
                    d.old_file().path().map(|p| p.display().to_string()),
                ),
                None => (e.path().map(Path::new), None),
            };
            StatusEntry {
                path: path.map(|p| p.display().to_string()).unwrap_or_default(),
                from,
                status: e.status(),
            }
        })
        .collect())
}

fn cmd_status(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let short = args
        .iter()
        .any(|a| a == "-s" || a == "--porcelain" || a == "--short");
    let repo = open()?;
    let entries = status_entries(&repo)?;
    if short {
        for entry in &entries {
            let st = entry.status;
            writeln!(
                out,
                "{}{} {}",
                index_code(st),
                worktree_code(st),
                entry.label()
            )?;
        }
        return Ok(());
    }
    write_long_status(&repo, &entries, "No commits yet", out)
}

fn index_code(st: Status) -> char {
    if st.is_index_new() {
        'A'
    } else if st.is_index_modified() {
        'M'
    } else if st.is_index_deleted() {
        'D'
    } else if st.is_index_renamed() {
        'R'
    } else if st.is_index_typechange() {
        'T'
    } else if st.is_wt_new() || st.is_ignored() {
        if st.is_wt_new() {
            '?'
        } else {
            ' '
        }
    } else {
        ' '
    }
}

fn worktree_code(st: Status) -> char {
    if st.is_wt_new() {
        '?'
    } else if st.is_wt_modified() {
        'M'
    } else if st.is_wt_deleted() {
        'D'
    } else if st.is_wt_renamed() {
        'R'
    } else if st.is_wt_typechange() {
        'T'
    } else {
        ' '
    }
}

fn write_long_status(
    repo: &Repository,
    entries: &[StatusEntry],
    unborn_heading: &str,
    out: &mut Vec<u8>,
) -> Result<()> {
    let unborn = matches!(&repo.head(), Err(e) if e.code() == ErrorCode::UnbornBranch);
    let branch = match repo.find_reference("HEAD") {
        Ok(head) => head
            .symbolic_target()
            .and_then(|target| target.strip_prefix("refs/heads/"))
            .unwrap_or("HEAD")
            .to_string(),
        Err(_) => "HEAD".to_string(),
    };
    writeln!(out, "On branch {branch}")?;
    if unborn {
        writeln!(out)?;
        writeln!(out, "{unborn_heading}")?;
        writeln!(out)?;
    }

    let staged: Vec<_> = entries
        .iter()
        .filter(|e| has_index_change(e.status))
        .collect();
    let unstaged: Vec<_> = entries
        .iter()
        .filter(|e| {
            e.status.is_wt_modified() || e.status.is_wt_deleted() || e.status.is_wt_typechange()
        })
        .collect();
    let untracked: Vec<_> = entries.iter().filter(|e| e.status.is_wt_new()).collect();

    if entries.is_empty() {
        if unborn {
            writeln!(
                out,
                "nothing to commit (create/copy files and use \"git add\" to track)"
            )?;
        } else {
            writeln!(out, "nothing to commit, working tree clean")?;
        }
        return Ok(());
    }

    if !staged.is_empty() {
        writeln!(out, "Changes to be committed:")?;
        if unborn {
            writeln!(out, "  (use \"git rm --cached <file>...\" to unstage)")?;
        } else {
            writeln!(out, "  (use \"git restore --staged <file>...\" to unstage)")?;
        }
        for e in &staged {
            writeln!(out, "\t{}", change_line(index_label(e.status), &e.label()))?;
        }
        writeln!(out)?;
    }
    if !unstaged.is_empty() {
        writeln!(out, "Changes not staged for commit:")?;
        let has_deletion = unstaged.iter().any(|e| e.status.is_wt_deleted());
        let add = if has_deletion { "add/rm" } else { "add" };
        writeln!(
            out,
            "  (use \"git {add} <file>...\" to update what will be committed)"
        )?;
        writeln!(
            out,
            "  (use \"git restore <file>...\" to discard changes in working directory)"
        )?;
        for e in &unstaged {
            writeln!(
                out,
                "\t{}",
                change_line(worktree_label(e.status), &e.label())
            )?;
        }
        writeln!(out)?;
    }
    if !untracked.is_empty() {
        writeln!(out, "Untracked files:")?;
        writeln!(
            out,
            "  (use \"git add <file>...\" to include in what will be committed)"
        )?;
        for e in &untracked {
            writeln!(out, "\t{}", e.label())?;
        }
        writeln!(out)?;
    }
    if staged.is_empty() {
        if !unstaged.is_empty() {
            writeln!(
                out,
                "no changes added to commit (use \"git add\" and/or \"git commit -a\")"
            )?;
        } else {
            writeln!(
                out,
                "nothing added to commit but untracked files present (use \"git add\" to track)"
            )?;
        }
    }
    Ok(())
}

fn has_index_change(st: Status) -> bool {
    st.is_index_new()
        || st.is_index_modified()
        || st.is_index_deleted()
        || st.is_index_renamed()
        || st.is_index_typechange()
}

/// One long-format change line. Native pads the `label:` to the width of `modified:`, then
/// separates it from the path by three spaces, so the paths line up.
fn change_line(label: &str, path: &str) -> String {
    const WIDTH: usize = "modified:".len();
    format!("{:<WIDTH$}   {path}", format!("{label}:"))
}

fn index_label(st: Status) -> &'static str {
    if st.is_index_new() {
        "new file"
    } else if st.is_index_deleted() {
        "deleted"
    } else if st.is_index_renamed() {
        "renamed"
    } else if st.is_index_typechange() {
        "typechange"
    } else {
        "modified"
    }
}

fn worktree_label(st: Status) -> &'static str {
    if st.is_wt_deleted() {
        "deleted"
    } else if st.is_wt_renamed() {
        "renamed"
    } else if st.is_wt_typechange() {
        "typechange"
    } else {
        "modified"
    }
}

fn cmd_diff(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let cached = args.iter().any(|a| a == "--cached" || a == "--staged");
    let repo = open()?;
    let mut opts = DiffOptions::new();
    let diff = if cached {
        let head_tree = match repo.head() {
            Ok(h) => Some(h.peel_to_tree()?),
            Err(e) if e.code() == ErrorCode::UnbornBranch => None,
            Err(e) => return Err(e.into()),
        };
        let mut diff = repo.diff_tree_to_index(head_tree.as_ref(), None, Some(&mut opts))?;
        find_renames(&mut diff)?;
        diff
    } else {
        repo.diff_index_to_workdir(None, Some(&mut opts))?
    };
    diff.print(DiffFormat::Patch, |_, _, line| {
        let origin = line.origin();
        if matches!(origin, '+' | '-' | ' ') {
            out.push(origin as u8);
        }
        out.extend_from_slice(line.content());
        true
    })?;
    Ok(())
}

/// Pairs deleted and added files as renames, as native git's diff does by default.
fn find_renames(diff: &mut git2::Diff) -> Result<()> {
    let mut find = DiffFindOptions::new();
    find.renames(true);
    diff.find_similar(Some(&mut find))?;
    Ok(())
}

fn cmd_log(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let oneline = args.iter().any(|a| a == "--oneline");
    let limit = parse_count(args)?;
    let repo = open()?;
    let mut walk = repo.revwalk()?;
    walk.set_sorting(Sort::TIME)?;
    walk.push_head()?;
    for (i, oid) in walk.enumerate() {
        if limit.is_some_and(|n| i >= n) {
            break;
        }
        let commit = repo.find_commit(oid?)?;
        if oneline {
            write_oneline(&commit, out)?;
            continue;
        }
        if i > 0 {
            writeln!(out)?;
        }
        write_full(&commit, out)?;
    }
    Ok(())
}

/// The commit limit native git's `log` takes from `-n <n>`, `-n<n>`, `-<n>` or
/// `--max-count=<n>`. The last one wins. Each value is read as a C `int` would be, so
/// anything else is fatal (`-n foo`, `-2n`), and a negative count means no limit.
fn parse_count(args: &[String]) -> Result<Option<usize>> {
    let mut limit: Option<usize> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let value = if a == "-n" || a == "--max-count" {
            it.next()
                .ok_or_else(|| OptionError("-n requires an argument".into()))?
                .as_str()
        } else if let Some(v) = a
            .strip_prefix("--max-count=")
            .or_else(|| a.strip_prefix("-n"))
        {
            v
        } else if let Some(v) = a
            .strip_prefix('-')
            .filter(|v| v.starts_with(|c: char| c.is_ascii_digit()))
        {
            v
        } else {
            continue;
        };
        let n: i32 = value
            .parse()
            .map_err(|_| format!("'{value}': not an integer"))?;
        limit = usize::try_from(n).ok();
    }
    Ok(limit)
}

fn write_oneline(commit: &Commit, out: &mut Vec<u8>) -> Result<()> {
    let short = commit.as_object().short_id()?;
    let summary = commit.summary().unwrap_or("");
    writeln!(out, "{} {}", short.as_str().unwrap_or(""), summary)?;
    Ok(())
}

fn write_full(commit: &Commit, out: &mut Vec<u8>) -> Result<()> {
    writeln!(out, "commit {}", commit.id())?;
    let author = commit.author();
    writeln!(out, "Author: {}", format_ident(&author))?;
    writeln!(out, "Date:   {}", format_date(&author.when()))?;
    writeln!(out)?;
    for line in commit.message().unwrap_or("").lines() {
        writeln!(out, "    {line}")?;
    }
    Ok(())
}

fn format_ident(sig: &Signature) -> String {
    format!(
        "{} <{}>",
        sig.name().unwrap_or(""),
        sig.email().unwrap_or("")
    )
}

/// Formats a timestamp the way git's default date format does: `Tue Nov 14 22:15:00 2023 +0000`.
fn format_date(when: &Time) -> String {
    let offset_min = when.offset_minutes();
    let local = when.seconds() + i64::from(offset_min) * 60;
    let (year, month, day, hour, min, sec, wday) = civil_from_unix(local);
    const WD: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MO: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let sign = if offset_min < 0 { '-' } else { '+' };
    let abs = offset_min.abs();
    format!(
        "{} {} {} {:02}:{:02}:{:02} {} {}{:02}{:02}",
        WD[wday as usize],
        MO[(month - 1) as usize],
        day,
        hour,
        min,
        sec,
        year,
        sign,
        abs / 60,
        abs % 60
    )
}

/// Returns (year, month 1-12, day, hour, minute, second, weekday 0=Sun) for a unix time.
fn civil_from_unix(t: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let days = t.div_euclid(86_400);
    let secs = t.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    let wday = (days + 4).rem_euclid(7) as u32;
    (
        year,
        m,
        d,
        (secs / 3600) as u32,
        ((secs % 3600) / 60) as u32,
        (secs % 60) as u32,
        wday,
    )
}

fn cmd_commit(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let message = match args.iter().position(|a| a == "-m") {
        Some(i) => args
            .get(i + 1)
            .ok_or("option '-m' requires a value")?
            .clone(),
        None => return Err("commit requires -m <message>".into()),
    };
    let repo = open()?;
    let mut index = repo.index()?;
    let tree_oid = index.write_tree()?;
    let tree = repo.find_tree(tree_oid)?;
    let author = signature_from_env("GIT_AUTHOR")?;
    let committer = signature_from_env("GIT_COMMITTER")?;

    let parents: Vec<Commit> = match repo.head() {
        Ok(head) => vec![head.peel_to_commit()?],
        Err(e) if e.code() == ErrorCode::UnbornBranch => Vec::new(),
        Err(e) => return Err(e.into()),
    };
    let parent_refs: Vec<&Commit> = parents.iter().collect();

    let parent_tree = parents.first().map(Commit::tree).transpose()?;
    let mut stats = repo.diff_tree_to_tree(parent_tree.as_ref(), Some(&tree), None)?;
    find_renames(&mut stats)?;
    if stats.deltas().len() == 0 {
        write_long_status(&repo, &status_entries(&repo)?, "Initial commit", out)?;
        return Err(Refusal::Silent.into());
    }

    let message = git2::message_prettify(&message, None)?;
    if message.is_empty() {
        return Err(Refusal::Message("Aborting commit due to empty commit message.".into()).into());
    }
    let oid: Oid = repo.commit(
        Some("HEAD"),
        &author,
        &committer,
        &message,
        &tree,
        &parent_refs,
    )?;

    let root = if parents.is_empty() {
        " (root-commit)"
    } else {
        ""
    };
    let branch = repo.head()?.shorthand().unwrap_or("HEAD").to_string();
    let summary = message.lines().next().unwrap_or("");
    writeln!(out, "[{branch}{root} {}] {summary}", &oid.to_string()[..7])?;
    if author.name() != committer.name() || author.email() != committer.email() {
        writeln!(out, " Author: {}", format_ident(&author))?;
    }
    write_commit_stat(&stats, out)?;
    Ok(())
}

/// Writes native git's post-commit diffstat: the totals line, then one mode line for each
/// added or deleted file, in path order.
fn write_commit_stat(diff: &git2::Diff, out: &mut Vec<u8>) -> Result<()> {
    let stats = diff.stats()?;
    write!(out, " {} changed", plural(stats.files_changed(), "file"))?;
    let (ins, del) = (stats.insertions(), stats.deletions());
    if ins > 0 || del == 0 {
        write!(out, ", {}(+)", plural(ins, "insertion"))?;
    }
    if del > 0 || ins == 0 {
        write!(out, ", {}(-)", plural(del, "deletion"))?;
    }
    writeln!(out)?;

    let mut modes = Vec::new();
    for delta in diff.deltas() {
        // libgit2 does not expose the similarity score, so only identical blobs (100%) are
        // reported as renames; a partial rename is left out of the stat.
        if delta.status() == Delta::Renamed && delta.old_file().id() == delta.new_file().id() {
            let old = delta.old_file().path().unwrap_or(Path::new("")).display();
            let new = delta.new_file().path().unwrap_or(Path::new("")).display();
            modes.push(format!(" rename {old} => {new} (100%)\n"));
            continue;
        }
        let kind = match delta.status() {
            Delta::Added => "create",
            Delta::Deleted => "delete",
            _ => continue,
        };
        let file = if kind == "create" {
            delta.new_file()
        } else {
            delta.old_file()
        };
        let path = file.path().unwrap_or(Path::new("")).display().to_string();
        modes.push(format!(
            " {kind} mode {:06o} {path}\n",
            u32::from(file.mode())
        ));
    }
    modes.sort();
    for line in modes {
        out.extend_from_slice(line.as_bytes());
    }
    Ok(())
}

fn plural(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// Reads `<prefix>_NAME`, `<prefix>_EMAIL` and `<prefix>_DATE` from the environment.
fn signature_from_env(prefix: &str) -> Result<Signature<'static>> {
    let name = env::var(format!("{prefix}_NAME")).unwrap_or_default();
    let email = env::var(format!("{prefix}_EMAIL")).unwrap_or_default();
    let when = match env::var(format!("{prefix}_DATE")) {
        Ok(d) => parse_git_date(&d)?,
        Err(_) => Time::new(now_unix(), 0),
    };
    Ok(Signature::new(&name, &email, &when)?)
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Parses the `<unix-seconds> <+|-HHMM>` and ISO 8601 `YYYY-MM-DDTHH:MM:SS+HH:MM` forms
/// that git accepts for `GIT_*_DATE`.
fn parse_git_date(s: &str) -> Result<Time> {
    if s.as_bytes().get(4) == Some(&b'-') {
        return parse_iso_date(s);
    }
    let mut parts = s.split_whitespace();
    let secs: i64 = parts
        .next()
        .ok_or("empty date")?
        .trim_start_matches('@')
        .parse()?;
    let offset = match parts.next() {
        None => 0,
        Some(tz) => {
            let (sign, digits) = match tz.as_bytes().first() {
                Some(b'-') => (-1, &tz[1..]),
                Some(b'+') => (1, &tz[1..]),
                _ => return Err(format!("invalid date offset '{tz}'").into()),
            };
            if digits.len() != 4 {
                return Err(format!("invalid date offset '{tz}'").into());
            }
            let hours: i32 = digits[..2].parse()?;
            let mins: i32 = digits[2..].parse()?;
            sign * (hours * 60 + mins)
        }
    };
    Ok(Time::new(secs, offset))
}

/// Parses `YYYY-MM-DD`, then `T` or a space, then `HH:MM:SS`, then a zone of `Z`, `+HH:MM`,
/// `-HHMM` and the like. The zone's offset is kept on the returned time, so the commit
/// records the same local time and offset native git writes.
fn parse_iso_date(s: &str) -> Result<Time> {
    let invalid = || format!("invalid date '{s}'");
    let (date, rest) = s.split_once(['T', ' ']).ok_or_else(invalid)?;
    let (clock, zone) = rest.split_at_checked(8).ok_or_else(invalid)?;
    let [year, month, day] = parse_fields::<3>(date, '-').ok_or_else(invalid)?;
    let [hour, min, sec] = parse_fields::<3>(clock, ':').ok_or_else(invalid)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(invalid().into());
    }
    let offset = parse_zone_minutes(zone.trim_start()).ok_or_else(invalid)?;
    let local = days_from_civil(year, month, day) * 86_400 + hour * 3_600 + min * 60 + sec;
    Ok(Time::new(local - offset * 60, offset as i32))
}

/// Offset in minutes for `Z`, `+HH:MM`, `-HHMM` and the like; `None` if malformed.
fn parse_zone_minutes(zone: &str) -> Option<i64> {
    if zone == "Z" {
        return Some(0);
    }
    let (sign, digits) = match zone.as_bytes() {
        [b'+', rest @ ..] => (1, rest),
        [b'-', rest @ ..] => (-1, rest),
        _ => return None,
    };
    let (hh, mm) = match digits {
        [h1, h2, b':', m1, m2] | [h1, h2, m1, m2]
            if [h1, h2, m1, m2].iter().all(|b| b.is_ascii_digit()) =>
        {
            ([*h1, *h2], [*m1, *m2])
        }
        _ => return None,
    };
    let hours = std::str::from_utf8(&hh).ok()?.parse::<i64>().ok()?;
    let mins = std::str::from_utf8(&mm).ok()?.parse::<i64>().ok()?;
    Some(sign * (hours * 60 + mins))
}

/// Splits `s` on `sep` into exactly `N` unsigned integers, or `None` if any field is not one.
fn parse_fields<const N: usize>(s: &str, sep: char) -> Option<[i64; N]> {
    let mut out = [0i64; N];
    let mut parts = s.split(sep);
    for slot in &mut out {
        let part = parts.next()?;
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *slot = part.parse().ok()?;
    }
    parts.next().is_none().then_some(out)
}

/// Days since 1970-01-01 for a proleptic Gregorian date; inverse of `civil_from_unix`.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn cmd_branch(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let repo = open()?;
    match args.first() {
        None => {
            let current = repo
                .head()
                .ok()
                .and_then(|h| h.shorthand().map(str::to_string));
            let mut names: Vec<String> = repo
                .branches(Some(BranchType::Local))?
                .filter_map(|b| b.ok())
                .filter_map(|(b, _)| b.name().ok().flatten().map(str::to_string))
                .collect();
            names.sort();
            for name in names {
                let marker = if current.as_deref() == Some(name.as_str()) {
                    "* "
                } else {
                    "  "
                };
                writeln!(out, "{marker}{name}")?;
            }
            Ok(())
        }
        Some(name) => {
            let head = repo.head()?.peel_to_commit()?;
            repo.branch(name, &head, false)?;
            Ok(())
        }
    }
}

fn cmd_checkout(args: &[String]) -> Result<()> {
    let repo = open()?;
    let quiet = args.iter().any(|a| a == "-q" || a == "--quiet");
    let args: Vec<&String> = args
        .iter()
        .filter(|a| *a != "-q" && *a != "--quiet")
        .collect();
    let (create, name) = match args.as_slice() {
        [flag, name] if flag.as_str() == "-b" => (true, name.as_str()),
        [name] => (false, name.as_str()),
        _ => return Err("usage: checkout [-b] <branch>".into()),
    };
    let say = |msg: String| {
        if !quiet {
            eprintln!("{msg}");
        }
    };
    let refname = format!("refs/heads/{name}");
    let current = repo
        .head()
        .ok()
        .and_then(|h| h.shorthand().map(str::to_string));
    let head_commit = match repo.head() {
        Ok(head) => Some(head.peel_to_commit()?),
        Err(e) if e.code() == ErrorCode::UnbornBranch => None,
        Err(e) => return Err(e.into()),
    };
    let target = match (create, head_commit) {
        (true, None) => {
            repo.reference_symbolic("HEAD", &refname, true, "checkout: create unborn branch")?;
            say(format!("Switched to a new branch '{name}'"));
            return Ok(());
        }
        (true, Some(commit)) => commit,
        (false, _) => repo.find_reference(&refname)?.peel_to_commit()?,
    };
    let conflicts = std::cell::RefCell::new(Vec::new());
    let checked_out = {
        let mut co = git2::build::CheckoutBuilder::new();
        co.safe()
            .notify_on(CheckoutNotificationType::CONFLICT)
            .notify(|_, path, _, _, _| {
                conflicts
                    .borrow_mut()
                    .extend(path.map(|p| p.display().to_string()));
                false
            });
        repo.checkout_tree(target.as_object(), Some(&mut co))
    };
    let conflicts = conflicts.into_inner();
    if !conflicts.is_empty() {
        return Err(checkout_conflict(&conflicts).into());
    }
    checked_out?;

    if create {
        repo.branch(name, &target, false)?;
        repo.set_head(&refname)?;
        say(format!("Switched to a new branch '{name}'"));
    } else {
        repo.set_head(&refname)?;
        if current.as_deref() == Some(name) {
            say(format!("Already on '{name}'"));
        } else {
            say(format!("Switched to branch '{name}'"));
        }
    }
    Ok(())
}

fn cmd_show(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let rev = args.first().map(String::as_str).unwrap_or("HEAD");
    let repo = open()?;
    let object = repo.revparse_single(rev)?;
    let commit = object.peel_to_commit()?;
    write_full(&commit, out)?;
    writeln!(out)?;

    let tree = commit.tree()?;
    let parent_tree = match commit.parent_count() {
        0 => None,
        _ => Some(commit.parent(0)?.tree()?),
    };
    let diff = repo.diff_tree_to_tree(parent_tree.as_ref(), Some(&tree), None)?;
    diff.print(DiffFormat::Patch, |_, _, line| {
        let origin = line.origin();
        if matches!(origin, '+' | '-' | ' ') {
            out.push(origin as u8);
        }
        out.extend_from_slice(line.content());
        true
    })?;
    Ok(())
}
