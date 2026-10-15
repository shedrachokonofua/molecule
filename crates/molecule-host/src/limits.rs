use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use wasmtime::{Error, ResourceLimiter};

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

/// A wasmtime `ResourceLimiter` that enforces a hard memory cap and traps on exceeding it.
pub struct MemoryLimiter {
    pub max_bytes: usize,
}

impl MemoryLimiter {
    pub fn new(max_bytes: usize) -> Self {
        Self { max_bytes }
    }
}

impl ResourceLimiter for MemoryLimiter {
    fn memory_growing(
        &mut self,
        _current: usize,
        desired: usize,
        _maximum: Option<usize>,
    ) -> Result<bool, Error> {
        if desired > self.max_bytes {
            // Returning an Err causes memory.grow to raise a WebAssembly trap
            Err(wasmtime::Error::msg(format!(
                "memory limit exceeded: requested {} bytes, limit is {} bytes",
                desired, self.max_bytes
            )))
        } else {
            Ok(true)
        }
    }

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
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl EpochTicker {
    pub fn spawn(engine: wasmtime::Engine) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);

        let handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Limits::TICK_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            while !shutdown_clone.load(Ordering::Relaxed) {
                interval.tick().await;
                engine.increment_epoch();
            }
        });

        Self {
            shutdown,
            handle: Some(handle),
        }
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}
