//! Remote porcelain. Pull never merges or forces a checkout.

use crate::{open, Result};
use git2::Repository;
use std::io::Write;
use std::path::Path;

fn arguments(args: &[String], ff_only: bool) -> Result<(bool, Vec<&str>)> {
    let mut quiet = false;
    let mut positional = Vec::new();
    let mut options = true;
    for arg in args {
        match arg.as_str() {
            "--" if options => options = false,
            "-q" | "--quiet" if options => quiet = true,
            "--ff-only" if options && ff_only => (),
            value if options && value.starts_with('-') => {
                return Err(format!("unsupported option '{value}'").into());
            }
            value => positional.push(value),
        }
    }
    Ok((quiet, positional))
}

#[derive(Default)]
struct FetchArgs<'a> {
    quiet: bool,
    depth: Option<i32>,
    branch: Option<&'a str>,
    single_branch: bool,
    no_tags: bool,
    positional: Vec<&'a str>,
}

fn fetch_arguments(args: &[String]) -> Result<FetchArgs<'_>> {
    let mut result = FetchArgs::default();
    let mut args = args.iter();
    let mut options = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--" if options => options = false,
            "-q" | "--quiet" if options => result.quiet = true,
            "--single-branch" if options => result.single_branch = true,
            "--no-tags" if options => result.no_tags = true,
            "--depth" if options => {
                let value = args.next().ok_or("--depth requires a value")?;
                result.depth = Some(
                    value
                        .parse::<i32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("--depth requires a positive integer")?,
                );
            }
            "--branch" | "-b" if options => {
                result.branch = Some(args.next().ok_or("--branch requires a value")?)
            }
            value if options && value.starts_with('-') => {
                return Err(format!("unsupported option '{value}'").into())
            }
            value => result.positional.push(value),
        }
    }
    Ok(result)
}

fn fetch_options(args: &FetchArgs<'_>) -> git2::FetchOptions<'static> {
    let mut options = git2::FetchOptions::new();
    if let Some(depth) = args.depth {
        options.depth(depth);
    }
    if args.no_tags {
        options.download_tags(git2::AutotagOption::None);
    }
    options
}

fn default_branch(remote: &mut git2::Remote<'_>) -> std::result::Result<String, git2::Error> {
    remote.connect(git2::Direction::Fetch)?;
    let branch = remote
        .default_branch()?
        .as_str()
        .ok_or_else(|| git2::Error::from_str("remote branch is not UTF-8"))?
        .to_owned();
    remote.disconnect()?;
    Ok(branch)
}

pub fn clone(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let args = fetch_arguments(args)?;
    let (url, directory) = match args.positional.as_slice() {
        [url] => (*url, None),
        [url, directory] => (*url, Some(*directory)),
        _ => return Err("usage: git clone [-q] <url> [<directory>]".into()),
    };
    let default = url
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim_end_matches(".git");
    let directory = directory.unwrap_or(default);
    if directory.is_empty() {
        return Err("clone destination is empty".into());
    }
    let mut builder = git2::build::RepoBuilder::new();
    builder.fetch_options(fetch_options(&args));
    if let Some(branch) = args.branch {
        builder.branch(branch);
    }
    if args.single_branch || args.depth.is_some() {
        builder.clone_local(git2::build::CloneLocal::None);
        let branch = args.branch.map(str::to_owned);
        builder.remote_create(move |repo, name, url| {
            let reference = match &branch {
                Some(branch) => format!("refs/heads/{branch}"),
                None => default_branch(&mut repo.remote_anonymous(url)?)?,
            };
            let short = reference.strip_prefix("refs/heads/").unwrap_or(&reference);
            repo.remote_with_fetch(
                name,
                url,
                &format!("+{reference}:refs/remotes/{name}/{short}"),
            )
        });
    }
    let repo = builder.clone(url, Path::new(directory))?;
    if args.no_tags {
        // Stock libgit2 forces tags during clone; the WASI build patches this upstream behavior.
        for reference in repo.references_glob("refs/tags/*")? {
            reference?.delete()?;
        }
        repo.config()?
            .set_str("remote.origin.tagOpt", "--no-tags")?;
    }
    if !args.quiet {
        writeln!(out, "Cloning into '{directory}'...")?;
    }
    Ok(())
}

pub fn fetch(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let args = fetch_arguments(args)?;
    let repo = open()?;
    let name = args.positional.first().copied().unwrap_or("origin");
    let mut remote = repo.find_remote(name)?;
    let branch = if let Some(branch) = args.branch {
        Some(format!("refs/heads/{branch}"))
    } else if args.single_branch {
        Some(default_branch(&mut remote)?)
    } else {
        None
    };
    let reference = branch.as_ref().map(|branch| {
        let short = branch.strip_prefix("refs/heads/").unwrap_or(branch);
        format!("+{branch}:refs/remotes/{name}/{short}")
    });
    let refspecs = if let Some(reference) = reference.as_deref() {
        vec![reference]
    } else {
        args.positional[1.min(args.positional.len())..].to_vec()
    };
    remote.fetch(&refspecs, Some(&mut fetch_options(&args)), None)?;
    if !args.quiet {
        writeln!(out, "From {}", remote.url().unwrap_or(name))?;
    }
    Ok(())
}

fn current_branch(repo: &Repository) -> Result<git2::Branch<'_>> {
    let head = repo.head()?;
    if !head.is_branch() {
        return Err("operation requires a local branch (HEAD is detached)".into());
    }
    Ok(git2::Branch::wrap(head))
}

pub fn pull(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let (quiet, positional) = arguments(args, true)?;
    if positional.len() > 2 {
        return Err("usage: git pull [-q] [--ff-only] [<remote> [<branch>]]".into());
    }
    let repo = open()?;
    let branch = current_branch(&repo)?;
    let branch_name = branch.name()?.ok_or("branch name is not UTF-8")?;
    let config = repo.config()?;
    let name = positional
        .first()
        .copied()
        .map(str::to_owned)
        .or_else(|| {
            config
                .get_string(&format!("branch.{branch_name}.remote"))
                .ok()
        })
        .ok_or("no upstream remote configured; specify a remote and branch")?;
    let target = positional
        .get(1)
        .copied()
        .map(str::to_owned)
        .or_else(|| {
            config
                .get_string(&format!("branch.{branch_name}.merge"))
                .ok()
        })
        .ok_or("no upstream branch configured; specify a branch")?;
    let mut remote = repo.find_remote(&name)?;
    remote.fetch(&[target.as_str()], None, None)?;
    let fetched = repo.find_reference("FETCH_HEAD")?;
    let target = repo.reference_to_annotated_commit(&fetched)?;
    let (analysis, _) = repo.merge_analysis(&[&target])?;
    if analysis.is_up_to_date() {
        if !quiet {
            writeln!(out, "Already up to date.")?;
        }
        return Ok(());
    }
    if !analysis.is_fast_forward() {
        return Err("not possible to fast-forward; aborting".into());
    }
    let old = branch.get().target().ok_or("branch has no target")?;
    let commit = repo.find_commit(target.id())?;
    let mut checkout = git2::build::CheckoutBuilder::new();
    checkout.safe();
    // Keep HEAD on the old tree until checkout succeeds. SAFE checks index,
    // worktree and untracked collisions before writing; unrelated edits survive.
    repo.checkout_tree(commit.as_object(), Some(&mut checkout))?;
    let mut reference = branch.into_reference();
    reference.set_target(target.id(), "pull: fast-forward")?;
    if !quiet {
        writeln!(out, "Updating {old}..{}\nFast-forward", target.id())?;
    }
    Ok(())
}

pub fn push(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let (quiet, positional) = arguments(args, false)?;
    let repo = open()?;
    let branch = current_branch(&repo)?;
    let branch_name = branch.name()?.ok_or("branch name is not UTF-8")?;
    let config = repo.config()?;
    let configured = config
        .get_string(&format!("branch.{branch_name}.remote"))
        .ok();
    let name = positional
        .first()
        .copied()
        .or(configured.as_deref())
        .unwrap_or("origin");
    let mut remote = repo.find_remote(name)?;
    let default;
    let default_refspecs;
    let refspecs = if positional.len() > 1 {
        &positional[1..]
    } else {
        // Like push.default=simple: refuse an upstream with a different name.
        if let Ok(upstream) = config.get_string(&format!("branch.{branch_name}.merge")) {
            if upstream != format!("refs/heads/{branch_name}") {
                return Err("upstream branch name differs; specify a push refspec".into());
            }
        }
        default = format!("refs/heads/{branch_name}:refs/heads/{branch_name}");
        default_refspecs = [default.as_str()];
        &default_refspecs
    };
    let mut callbacks = git2::RemoteCallbacks::new();
    callbacks.push_update_reference(|reference, status| match status {
        Some(reason) => Err(git2::Error::from_str(&format!(
            "push rejected for {reference}: {reason}"
        ))),
        None => Ok(()),
    });
    let mut options = git2::PushOptions::new();
    options.remote_callbacks(callbacks);
    remote.push(refspecs, Some(&mut options))?;
    if !quiet {
        writeln!(out, "To {}", remote.url().unwrap_or(name))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clone_accepts_shallow_branch_flags() {
        let args = [
            "--depth",
            "1",
            "--branch",
            "main",
            "--single-branch",
            "--no-tags",
            "missing-url",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        let err = clone(&args, &mut Vec::new()).unwrap_err().to_string();
        assert!(!err.contains("unsupported option"), "{err}");
    }

    #[test]
    fn fetch_accepts_shallow_and_no_tags_flags() {
        let args = ["--depth", "1", "--no-tags", "missing-remote"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let err = fetch(&args, &mut Vec::new()).unwrap_err().to_string();
        assert!(!err.contains("unsupported option"), "{err}");
    }

    #[test]
    fn clone_single_branch_does_not_import_other_branches_or_tags() {
        let root = std::env::temp_dir().join(format!("molecule-git-clone-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source");
        let destination = root.join("destination");
        let repo = Repository::init(&source).unwrap();
        let tree_id = repo.treebuilder(None).unwrap().write().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        let signature = git2::Signature::now("test", "test@example.com").unwrap();
        let id = repo
            .commit(
                Some("refs/heads/main"),
                &signature,
                &signature,
                "first",
                &tree,
                &[],
            )
            .unwrap();
        let commit = repo.find_commit(id).unwrap();
        repo.branch("other", &commit, false).unwrap();
        repo.tag_lightweight("v1", commit.as_object(), false)
            .unwrap();
        repo.set_head("refs/heads/main").unwrap();
        let args = vec![
            "--branch".into(),
            "other".into(),
            "--single-branch".into(),
            "--no-tags".into(),
            source.to_str().unwrap().into(),
            destination.to_str().unwrap().into(),
        ];
        clone(&args, &mut Vec::new()).unwrap();
        let cloned = Repository::open(&destination).unwrap();
        assert!(cloned.find_reference("refs/remotes/origin/other").is_ok());
        assert!(cloned.find_reference("refs/remotes/origin/main").is_err());
        assert!(cloned.find_reference("refs/tags/v1").is_err());
        drop(cloned);
        drop(commit);
        drop(tree);
        drop(repo);
        std::fs::remove_dir_all(root).unwrap();
    }
}
