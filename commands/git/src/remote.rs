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

pub fn clone(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let (quiet, positional) = arguments(args, false)?;
    let (url, directory) = match positional.as_slice() {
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
    git2::build::RepoBuilder::new().clone(url, Path::new(directory))?;
    if !quiet {
        writeln!(out, "Cloning into '{directory}'...")?;
    }
    Ok(())
}

pub fn fetch(args: &[String], out: &mut Vec<u8>) -> Result<()> {
    let (quiet, positional) = arguments(args, false)?;
    let repo = open()?;
    let name = positional.first().copied().unwrap_or("origin");
    let mut remote = repo.find_remote(name)?;
    remote.fetch(&positional[1.min(positional.len())..], None, None)?;
    if !quiet {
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
        if let Ok(upstream) = branch.upstream() {
            let upstream_name = upstream.name()?.ok_or("upstream name is not UTF-8")?;
            if upstream_name.rsplit('/').next()
                != Some(branch_name.rsplit('/').next().unwrap_or(branch_name))
            {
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
