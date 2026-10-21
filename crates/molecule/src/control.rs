//! Control messages the loop applies between steps. The embedder sends them
//! (steer, approval, cancel) and the loop drains them with `poll` at the start
//! of each turn, after compaction, after each model call, and after each tool
//! result. A source that returns nothing is a run that is never redirected.

/// One control message, mirroring `molecule:agent/types.control`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Control {
    /// A person's redirect, appended to the history as a user message.
    Steer(String),
    /// The decision for a pending `ask` with this id.
    Approval { id: String, approved: bool },
    /// Stop at the next step. The run ends as `canceled`; the reason is not kept.
    Cancel(String),
}

/// Where the loop reads control from. `poll` drains whatever has arrived since
/// the last call and never blocks, so an approval wait is a loop of polls with a
/// pause between them.
pub trait ControlSource {
    fn poll(&mut self) -> Vec<Control>;
}

/// A source that never sends anything; the loop's default when no embedder
/// steers the run.
pub struct NoControl;

impl ControlSource for NoControl {
    fn poll(&mut self) -> Vec<Control> {
        Vec::new()
    }
}
