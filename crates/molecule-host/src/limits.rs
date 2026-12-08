use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use wasmtime::{Error, ResourceLimiter};

/// Default maximum elements permitted per Wasm table.
pub const DEFAULT_MAX_TABLE_ELEMENTS: usize = 100_000;

/// Configuration for execution limits: wall-clock epoch deadline and linear memory cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub epoch_deadline: Duration,
    pub memory_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            epoch_deadline: Duration::from_secs(30),
            memory_bytes: 512 * 1024 * 1024, // 512 MiB
        }
    }
}

impl Limits {
    pub const TICK_INTERVAL: Duration = Duration::from_millis(10);

    /// Compute the number of epoch ticks corresponding to the configured deadline.
    pub fn deadline_ticks(&self) -> u64 {
        let millis = self.epoch_deadline.as_millis();
        let tick_ms = Self::TICK_INTERVAL.as_millis().max(1);
        let ticks = (millis / tick_ms) as u64;
        ticks.max(1)
    }
}

/// Shared atomic memory reservation pool bounding aggregate linear memory
/// across all Wasm stores in a workload (root agent, subagents, and nested
/// commands), optionally capped by a parent runner-wide pool.
///
/// Reservations are non-blocking and fail fast so `memory_growing` can never
/// deadlock across parent/child stores.
#[derive(Clone, Debug)]
pub struct SharedMemoryBudget {
    max_bytes: usize,
    used_bytes: Arc<AtomicUsize>,
    parent: Option<Box<SharedMemoryBudget>>,
}

impl SharedMemoryBudget {
    /// Create a standalone shared memory budget with a hard cap of `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: Arc::new(AtomicUsize::new(0)),
            parent: None,
        }
    }

    /// Create a workload budget capped at `max_bytes` that also reserves from
    /// a parent runner-wide `SharedMemoryBudget`.
    pub fn with_parent(max_bytes: usize, parent: SharedMemoryBudget) -> Self {
        Self {
            max_bytes,
            used_bytes: Arc::new(AtomicUsize::new(0)),
            parent: Some(Box::new(parent)),
        }
    }

    /// Hard byte ceiling enforced by this budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Bytes currently reserved against this budget.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    /// Atomically reserve `delta` bytes against this budget (and its parent, if
    /// any). Fails fast without blocking if either cap would be exceeded,
    /// rolling back the local reservation if the parent rejects.
    pub fn try_reserve(&self, delta: usize) -> Result<(), String> {
        if delta == 0 {
            return Ok(());
        }
        let mut current = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(delta)
                .ok_or_else(|| "memory limit exceeded: aggregate overflow".to_string())?;
            if next > self.max_bytes {
                return Err(format!(
                    "memory limit exceeded: shared budget {} bytes exceeded (current {}, requested +{})",
                    self.max_bytes, current, delta
                ));
            }
            match self.used_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        if let Some(parent) = &self.parent
            && let Err(err) = parent.try_reserve(delta)
        {
            self.release_local(delta);
            return Err(err);
        }
        Ok(())
    }

    /// Release `bytes` previously reserved from this budget (and its parent).
    pub fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.release_local(bytes);
        if let Some(parent) = &self.parent {
            parent.release(bytes);
        }
    }

    fn release_local(&self, bytes: usize) {
        let mut current = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = current.saturating_sub(bytes);
            match self.used_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

/// A wasmtime `ResourceLimiter` that enforces hard linear-memory and table
/// caps, optionally reserving from a [`SharedMemoryBudget`] and releasing its
/// remaining allocation exactly once on [`Drop`].
pub struct MemoryLimiter {
    pub max_bytes: usize,
    pub allocated_bytes: usize,
    pub max_table_elements: usize,
    last_growth_delta: usize,
    budget: Option<SharedMemoryBudget>,
}

impl MemoryLimiter {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            allocated_bytes: 0,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            last_growth_delta: 0,
            budget: None,
        }
    }

    /// Create a per-store limiter backed by a shared workload/runner memory ledger.
    pub fn with_budget(budget: SharedMemoryBudget) -> Self {
        let max_bytes = budget.max_bytes();
        Self::with_limit_and_budget(max_bytes, budget)
    }

    /// Create a per-store limiter enforcing both an explicit `max_bytes`
    /// ceiling and a shared workload/runner memory ledger.
    pub fn with_limit_and_budget(max_bytes: usize, budget: SharedMemoryBudget) -> Self {
        Self {
            max_bytes: max_bytes.min(budget.max_bytes()),
            allocated_bytes: 0,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            last_growth_delta: 0,
            budget: Some(budget),
        }
    }

    /// Override the per-table element ceiling (default: [`DEFAULT_MAX_TABLE_ELEMENTS`]).
    pub fn with_max_table_elements(mut self, max_table_elements: usize) -> Self {
        self.max_table_elements = max_table_elements;
        self
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    pub fn budget(&self) -> Option<&SharedMemoryBudget> {
        self.budget.as_ref()
    }
}

impl Drop for MemoryLimiter {
    fn drop(&mut self) {
        let remaining = std::mem::take(&mut self.allocated_bytes);
        self.last_growth_delta = 0;
        if remaining > 0
            && let Some(budget) = &self.budget
        {
            budget.release(remaining);
        }
    }
}

impl ResourceLimiter for MemoryLimiter {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> Result<bool, Error> {
        let delta = desired.saturating_sub(current);
        let new_total = self
            .allocated_bytes
            .checked_add(delta)
            .ok_or_else(|| wasmtime::Error::msg("memory limit exceeded: aggregate overflow"))?;

        if new_total > self.max_bytes {
            // Returning an Err causes memory.grow to raise a WebAssembly trap
            return Err(wasmtime::Error::msg(format!(
                "memory limit exceeded: requested {} bytes, total allocated {} bytes, limit is {} bytes",
                desired, new_total, self.max_bytes
            )));
        }

        if let Some(budget) = &self.budget {
            budget.try_reserve(delta).map_err(wasmtime::Error::msg)?;
        }

        self.allocated_bytes = new_total;
        self.last_growth_delta = delta;
        Ok(true)
    }

    fn memory_grow_failed(&mut self, error: Error) -> Result<(), Error> {
        let _ = error;
        let delta = std::mem::take(&mut self.last_growth_delta);
        self.allocated_bytes = self.allocated_bytes.saturating_sub(delta);
        if delta > 0
            && let Some(budget) = &self.budget
        {
            budget.release(delta);
        }
        Ok(())
    }

    fn table_growing(
        &mut self,
        _current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> Result<bool, Error> {
        if desired > self.max_table_elements {
            Err(wasmtime::Error::msg(format!(
                "table limit exceeded: requested {} elements, limit is {}",
                desired, self.max_table_elements
            )))
        } else {
            Ok(true)
        }
    }
}

/// A background ticker that increments engine epochs every 10 ms.
pub struct EpochTicker {
    shutdown: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl EpochTicker {
    pub fn spawn(engine: wasmtime::Engine) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);

        let thread = std::thread::Builder::new()
            .name("molecule-epoch-ticker".to_string())
            .spawn(move || {
                while !shutdown_clone.load(Ordering::Relaxed) {
                    std::thread::park_timeout(Limits::TICK_INTERVAL);
                    engine.increment_epoch();
                }
            })
            .ok();

        Self { shutdown, thread }
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::ResourceLimiter;

    #[test]
    fn shared_memory_budget_enforces_workload_and_parent_caps_and_releases_once_on_drop() {
        let runner = SharedMemoryBudget::new(1_000);
        let workload = SharedMemoryBudget::with_parent(700, runner.clone());

        let mut store_a = MemoryLimiter::with_budget(workload.clone());
        let mut store_b = MemoryLimiter::with_budget(workload.clone());

        assert!(store_a.memory_growing(0, 400, None).unwrap());
        assert_eq!(workload.used_bytes(), 400);
        assert_eq!(runner.used_bytes(), 400);

        // Second store can reserve up to workload ceiling (700 total -> 300 left).
        assert!(store_b.memory_growing(0, 300, None).unwrap());
        assert_eq!(workload.used_bytes(), 700);
        assert_eq!(runner.used_bytes(), 700);

        // Exceeding workload cap fails fast without blocking or leaking reservation.
        assert!(store_b.memory_growing(300, 301, None).is_err());
        assert_eq!(workload.used_bytes(), 700);
        assert_eq!(runner.used_bytes(), 700);

        // Simulate allocation failure in Wasmtime: rollback last_growth_delta to both pools.
        store_b
            .memory_grow_failed(wasmtime::Error::msg("alloc failed"))
            .unwrap();
        assert_eq!(store_b.allocated_bytes(), 0);
        assert_eq!(workload.used_bytes(), 400);
        assert_eq!(runner.used_bytes(), 400);

        // A second workload sharing `runner` is capped by the runner-wide remaining 600 bytes.
        let workload_2 = SharedMemoryBudget::with_parent(700, runner.clone());
        let mut store_c = MemoryLimiter::with_budget(workload_2.clone());
        assert!(store_c.memory_growing(0, 601, None).is_err());
        assert_eq!(workload_2.used_bytes(), 0);
        assert_eq!(runner.used_bytes(), 400);
        assert!(store_c.memory_growing(0, 600, None).unwrap());
        assert_eq!(runner.used_bytes(), 1_000);

        // Dropping stores releases exact allocated bytes once back to 0.
        drop(store_a);
        drop(store_b);
        drop(store_c);
        assert_eq!(workload.used_bytes(), 0);
        assert_eq!(workload_2.used_bytes(), 0);
        assert_eq!(runner.used_bytes(), 0);
    }

    #[test]
    fn table_growing_enforces_max_table_elements() {
        let mut limiter = MemoryLimiter::new(1024 * 1024).with_max_table_elements(128);
        assert!(limiter.table_growing(0, 128, None).unwrap());
        assert!(limiter.table_growing(128, 129, None).is_err());
    }
}
