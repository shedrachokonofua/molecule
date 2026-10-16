use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use wasmtime::{Error, ResourceLimiter};

/// Configuration for execution limits: wall-clock epoch deadline and linear memory cap.
///
/// NOTE: `memory_bytes` bounds Wasm linear memory growth across the run. Table element
/// growth is not constrained by this cap.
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

/// A wasmtime `ResourceLimiter` that enforces a hard memory cap and traps on exceeding it.
pub struct MemoryLimiter {
    pub max_bytes: usize,
    pub allocated_bytes: usize,
    last_growth_delta: usize,
}

impl MemoryLimiter {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            allocated_bytes: 0,
            last_growth_delta: 0,
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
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
            Err(wasmtime::Error::msg(format!(
                "memory limit exceeded: requested {} bytes, total allocated {} bytes, limit is {} bytes",
                desired, new_total, self.max_bytes
            )))
        } else {
            self.allocated_bytes = new_total;
            self.last_growth_delta = delta;
            Ok(true)
        }
    }

    fn memory_grow_failed(&mut self, error: Error) -> Result<(), Error> {
        let _ = error;
        self.allocated_bytes = self.allocated_bytes.saturating_sub(self.last_growth_delta);
        self.last_growth_delta = 0;
        Ok(())
    }

    /// Note: Table growth is not constrained by `max_bytes`, which caps only linear memory.
    fn table_growing(
        &mut self,
        _current: usize,
        _desired: usize,
        _maximum: Option<usize>,
    ) -> Result<bool, Error> {
        Ok(true)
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
