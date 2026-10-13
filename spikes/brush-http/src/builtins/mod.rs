//! Builtins copied from sd2k/conch (its "lite" set: no subprocess spawning),
//! minus `tool`, which needs conch's host interface.
mod cat;
mod cp;
mod grep;
mod head;
mod jq;
mod ls;
mod mkdir;
mod mv;
mod rm;
mod tail;
mod touch;
mod wc;

use std::collections::HashMap;

use brush_core::{builtins, extensions::ShellExtensions};

pub fn register_builtins<SE: ShellExtensions>(set: &mut HashMap<String, builtins::Registration<SE>>) {
    set.insert("cat".into(), builtins::simple_builtin::<cat::CatCommand, SE>());
    set.insert("cp".into(), builtins::simple_builtin::<cp::CpCommand, SE>());
    set.insert("grep".into(), builtins::simple_builtin::<grep::GrepCommand, SE>());
    set.insert("head".into(), builtins::simple_builtin::<head::HeadCommand, SE>());
    set.insert("jq".into(), builtins::simple_builtin::<jq::JqCommand, SE>());
    set.insert("ls".into(), builtins::simple_builtin::<ls::LsCommand, SE>());
    set.insert("mkdir".into(), builtins::simple_builtin::<mkdir::MkdirCommand, SE>());
    set.insert("mv".into(), builtins::simple_builtin::<mv::MvCommand, SE>());
    set.insert("rm".into(), builtins::simple_builtin::<rm::RmCommand, SE>());
    set.insert("tail".into(), builtins::simple_builtin::<tail::TailCommand, SE>());
    set.insert("touch".into(), builtins::simple_builtin::<touch::TouchCommand, SE>());
    set.insert("wc".into(), builtins::simple_builtin::<wc::WcCommand, SE>());
}
