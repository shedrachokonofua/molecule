use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use wasmtime::Engine;
use wasmtime::component::Component;

use crate::limits::EpochTicker;

/// Registry of precompiled WASI/molecule command components.
#[derive(Clone)]
pub struct Registry {
    engine: Engine,
    components: HashMap<String, Component>,
    names: Vec<String>,
    _ticker: Arc<EpochTicker>,
    /// Compiled agent binaries, keyed by their exact bytes.
    ///
    /// `Host::run_agent` accepts raw wasm, so without this every run of the
    /// same binary pays a full wasmtime compile. Keying by the bytes keeps
    /// each component tied to the binary that produced it, and clones of the
    /// registry share one cache.
    agent_cache: Arc<Mutex<HashMap<Vec<u8>, Component>>>,
}

/// Rejects engines without epoch interruption: every store the host builds sets an epoch
/// deadline, which is a no-op without it, so a guest loop would never be interrupted.
fn require_epoch_interruption(engine: &Engine) -> anyhow::Result<()> {
    anyhow::ensure!(
        engine.get_epoch_interruption(),
        "registry engine must enable epoch_interruption"
    );
    Ok(())
}

impl Registry {
    /// Create a new empty Registry for an engine.
    ///
    /// The engine must have `epoch_interruption` enabled; other engines are rejected.
    ///
    /// Breaking change: earlier releases returned `Self` infallibly, so callers must now
    /// handle the `Result`.
    pub fn new(engine: Engine) -> anyhow::Result<Self> {
        require_epoch_interruption(&engine)?;
        let ticker = Arc::new(EpochTicker::spawn(engine.clone()));
        Ok(Self {
            engine,
            components: HashMap::new(),
            names: Vec::new(),
            _ticker: ticker,
            agent_cache: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Precompiles every `<name>.wasm` in `dir` and caches it as `<name>.cwasm`.
    /// Also reads optional `<name>.names` file for alias names (one per line).
    ///
    /// Note: If a `<name>.cwasm` precompiled file already exists, it is loaded directly.
    /// Operators must remove `<name>.cwasm` when updating or replacing `<name>.wasm` components.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        let engine = Engine::new(&config)?;
        Self::load_with_engine(dir, engine)
    }

    /// Load registry using an existing engine.
    ///
    /// The engine must have `epoch_interruption` enabled; other engines are rejected.
    pub fn load_with_engine(dir: &Path, engine: Engine) -> anyhow::Result<Self> {
        require_epoch_interruption(&engine)?;
        let mut components = HashMap::new();
        let mut names = Vec::new();

        let ticker = Arc::new(EpochTicker::spawn(engine.clone()));
        if !dir.exists() {
            return Ok(Self {
                engine,
                components,
                names,
                _ticker: ticker,
                agent_cache: Arc::new(Mutex::new(HashMap::new())),
            });
        }

        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("wasm") {
                let stem = match path.file_stem().and_then(|s| s.to_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };

                let cwasm_path = path.with_extension("cwasm");
                let wasm_bytes = fs::read(&path)?;

                let component = if cwasm_path.exists() {
                    // Try to load cached cwasm
                    let cwasm_bytes = fs::read(&cwasm_path)?;
                    unsafe {
                        match Component::deserialize(&engine, &cwasm_bytes) {
                            Ok(c) => c,
                            Err(_) => {
                                // Recompile if deserialization failed
                                let precompiled = engine.precompile_component(&wasm_bytes)?;
                                let _ = fs::write(&cwasm_path, &precompiled);
                                Component::deserialize(&engine, &precompiled)?
                            }
                        }
                    }
                } else {
                    let precompiled = engine.precompile_component(&wasm_bytes)?;
                    let _ = fs::write(&cwasm_path, &precompiled);
                    unsafe { Component::deserialize(&engine, &precompiled)? }
                };

                // Insert canonical name
                components.insert(stem.clone(), component.clone());
                if !names.contains(&stem) {
                    names.push(stem.clone());
                }

                // Check for <stem>.names file
                let names_file = path.with_extension("names");
                if names_file.exists() {
                    let extra_content = fs::read_to_string(&names_file)?;
                    for line in extra_content.lines() {
                        let name = line.trim();
                        if !name.is_empty() {
                            components.insert(name.to_string(), component.clone());
                            if !names.contains(&name.to_string()) {
                                names.push(name.to_string());
                            }
                        }
                    }
                }
            }
        }

        names.sort();

        Ok(Self {
            engine,
            components,
            names,
            _ticker: ticker,
            agent_cache: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Add a component directly into the registry (useful for testing).
    pub fn insert(&mut self, name: String, component: Component) {
        if !self.names.contains(&name) {
            self.names.push(name.clone());
            self.names.sort();
        }
        self.components.insert(name, component);
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn get(&self, name: &str) -> Option<&Component> {
        self.components.get(name)
    }

    pub fn names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// Compile an agent binary for this registry's engine, reusing an earlier
    /// compilation of the same bytes.
    ///
    /// The cache lock is held across the compile, so concurrent runs of one
    /// binary compile it once. A different binary never reuses a component.
    pub fn component_from_bytes(&self, bytes: &[u8]) -> anyhow::Result<Component> {
        let mut cache = self.agent_cache.lock().expect("agent component cache");
        if let Some(component) = cache.get(bytes) {
            return Ok(component.clone());
        }
        let component = Component::from_binary(&self.engine, bytes)?;
        cache.insert(bytes.to_vec(), component.clone());
        Ok(component)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_cache_keeps_different_binaries_distinct() {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        let registry = Registry::new(Engine::new(&config).expect("engine")).expect("registry");
        let binary = |value| {
            wat::parse_str(format!(
                r#"(component
                    (core module $m
                        (func (export "value") (result i32) i32.const {value}))
                    (core instance $i (instantiate $m))
                    (func (export "value") (result s32)
                        (canon lift (core func $i "value"))))"#
            ))
            .expect("component bytes")
        };
        let first = binary(17);
        let second = binary(29);
        for (bytes, expected) in [(&first, 17), (&second, 29), (&first, 17)] {
            let component = registry.component_from_bytes(bytes).expect("compile");
            let mut store = wasmtime::Store::new(registry.engine(), ());
            store.set_epoch_deadline(10_000);
            let linker = wasmtime::component::Linker::new(registry.engine());
            let instance = linker
                .instantiate(&mut store, &component)
                .expect("instance");
            let function = instance
                .get_typed_func::<(), (i32,)>(&mut store, "value")
                .expect("value export");
            assert_eq!(function.call(&mut store, ()).expect("call"), (expected,));
            function.post_return(&mut store).expect("post return");
        }
    }

    fn engine_without_epochs() -> Engine {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        Engine::new(&config).expect("engine")
    }

    #[test]
    fn test_constructors_accept_engine_with_epoch_interruption() {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        let engine = Engine::new(&config).expect("engine");
        let dir = tempfile::tempdir().expect("tempdir");

        Registry::new(engine.clone()).expect("new accepts epoch engine");
        Registry::load_with_engine(dir.path(), engine)
            .expect("load_with_engine accepts epoch engine");
    }

    #[test]
    fn test_new_rejects_engine_without_epoch_interruption() {
        let err = Registry::new(engine_without_epochs())
            .err()
            .expect("engine without epoch interruption must be rejected");
        assert!(
            format!("{err:#}").contains("epoch_interruption"),
            "got: {err:#}"
        );
    }

    #[test]
    fn test_load_with_engine_rejects_engine_without_epoch_interruption() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = Registry::load_with_engine(dir.path(), engine_without_epochs())
            .err()
            .expect("engine without epoch interruption must be rejected");
        assert!(
            format!("{err:#}").contains("epoch_interruption"),
            "got: {err:#}"
        );
    }
}
