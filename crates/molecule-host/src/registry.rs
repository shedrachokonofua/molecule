use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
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
    /// Where precompiled components are kept between processes, if anywhere.
    cache_dir: Option<PathBuf>,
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
            cache_dir: None,
        })
    }

    /// Precompiles every `<name>.wasm` in `dir`, caching the result in `dir`
    /// (see [`Registry::load_cached`]). Also reads optional `<name>.names` file
    /// for alias names (one per line).
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        Self::load_cached(dir, Some(dir))
    }

    /// Precompiles every `<name>.wasm` in `dir`, reusing and writing
    /// precompiled components in `cache` when one is given.
    ///
    /// A cache entry is `<name>-<sha256 of the .wasm>.cwasm`, so a replaced
    /// `.wasm` is recompiled instead of served from a stale entry, and the
    /// entry it replaces is removed. An entry this engine cannot load (another
    /// wasmtime version or configuration) is recompiled too. A cache that
    /// cannot be written, such as a read-only directory, only costs the
    /// compile.
    pub fn load_cached(dir: &Path, cache: Option<&Path>) -> anyhow::Result<Self> {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        let engine = Engine::new(&config)?;
        Self::load_inner(dir, engine, cache)
    }

    /// Load registry using an existing engine, caching in `dir`.
    ///
    /// The engine must have `epoch_interruption` enabled; other engines are rejected.
    pub fn load_with_engine(dir: &Path, engine: Engine) -> anyhow::Result<Self> {
        Self::load_inner(dir, engine, Some(dir))
    }

    fn load_inner(dir: &Path, engine: Engine, cache: Option<&Path>) -> anyhow::Result<Self> {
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
                cache_dir: cache.map(Path::to_path_buf),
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

                let wasm_bytes = fs::read(&path)?;
                let component = compile_cached(&engine, cache, &stem, &wasm_bytes)?;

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
            cache_dir: cache.map(Path::to_path_buf),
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
    /// compilation of the same bytes: in memory, then in the cache directory.
    ///
    /// The cache lock is held across the compile, so concurrent runs of one
    /// binary compile it once. A different binary never reuses a component.
    /// Fast-path lookup for an already-compiled agent component without
    /// cloning `bytes` or blocking on compilation.
    pub fn cached_component_for_bytes(&self, bytes: &[u8]) -> Option<Component> {
        self.agent_cache
            .lock()
            .expect("agent component cache")
            .get(bytes)
            .cloned()
    }

    pub fn component_from_bytes(&self, bytes: &[u8]) -> anyhow::Result<Component> {
        let mut cache = self.agent_cache.lock().expect("agent component cache");
        if let Some(component) = cache.get(bytes) {
            return Ok(component.clone());
        }
        let component = compile_cached(&self.engine, self.cache_dir.as_deref(), "agent", bytes)?;
        cache.insert(bytes.to_vec(), component.clone());
        Ok(component)
    }
}

/// Compiles `wasm` for `engine`, through the cache entry
/// `<cache>/<stem>-<sha256>.cwasm` when there is a cache. A fresh entry
/// replaces the other `<stem>-*.cwasm` entries, except for agents, which a
/// registry may hold several of.
fn compile_cached(
    engine: &Engine,
    cache: Option<&Path>,
    stem: &str,
    wasm: &[u8],
) -> anyhow::Result<Component> {
    use sha2::{Digest, Sha256};

    let Some(cache) = cache else {
        return Ok(Component::from_binary(engine, wasm)?);
    };
    let digest: String = Sha256::digest(wasm)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let entry = cache.join(format!("{stem}-{digest}.cwasm"));
    if let Ok(precompiled) = fs::read(&entry) {
        // SAFETY: the entry was written by `precompile_component` for this
        // content, in a cache directory only the embedder writes; wasmtime
        // refuses bytes from another version or configuration, which then
        // fall through to a recompile.
        if let Ok(component) = unsafe { Component::deserialize(engine, &precompiled) } {
            return Ok(component);
        }
    }
    let precompiled = engine.precompile_component(wasm)?;
    if write_entry(cache, &entry, &precompiled).is_ok() && stem != "agent" {
        remove_stale(cache, stem, &entry);
    }
    // SAFETY: `precompiled` came from `precompile_component` on this engine.
    Ok(unsafe { Component::deserialize(engine, &precompiled) }?)
}

/// Writes through a temp file and a rename, so a concurrent reader never sees
/// a partial entry.
fn write_entry(cache: &Path, entry: &Path, bytes: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(cache)?;
    let tmp = tempfile::NamedTempFile::new_in(cache)?;
    fs::write(tmp.path(), bytes)?;
    tmp.persist(entry).map_err(|e| e.error)?;
    Ok(())
}

/// Removes `<stem>-<64 hex digits>.cwasm` entries other than `keep`.
fn remove_stale(cache: &Path, stem: &str, keep: &Path) {
    let Ok(entries) = fs::read_dir(cache) else {
        return;
    };
    let prefix = format!("{stem}-");
    for path in entries.flatten().map(|entry| entry.path()) {
        let stale = path != keep
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix(&prefix))
                .and_then(|rest| rest.strip_suffix(".cwasm"))
                .is_some_and(|hash| {
                    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                });
        if stale {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value_component(value: i32) -> Vec<u8> {
        wat::parse_str(format!(
            r#"(component
                (core module $m
                    (func (export "value") (result i32) i32.const {value}))
                (core instance $i (instantiate $m))
                (func (export "value") (result s32)
                    (canon lift (core func $i "value"))))"#
        ))
        .expect("component bytes")
    }

    fn call_value(engine: &Engine, component: &Component) -> i32 {
        let mut store = wasmtime::Store::new(engine, ());
        store.set_epoch_deadline(10_000);
        let linker = wasmtime::component::Linker::new(engine);
        let instance = linker.instantiate(&mut store, component).expect("instance");
        let function = instance
            .get_typed_func::<(), (i32,)>(&mut store, "value")
            .expect("value export");
        function.call(&mut store, ()).expect("call").0
    }

    #[test]
    fn test_agent_cache_keeps_different_binaries_distinct() {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        let registry = Registry::new(Engine::new(&config).expect("engine")).expect("registry");
        let first = value_component(17);
        let second = value_component(29);
        for (bytes, expected) in [(&first, 17), (&second, 29), (&first, 17)] {
            let component = registry.component_from_bytes(bytes).expect("compile");
            assert_eq!(call_value(registry.engine(), &component), expected);
        }
    }

    #[test]
    fn test_a_replaced_component_is_recompiled_not_served_from_the_cache() {
        let dir = tempfile::tempdir().expect("components");
        let cache = tempfile::tempdir().expect("cache");
        let component = dir.path().join("value.wasm");

        std::fs::write(&component, value_component(1)).expect("write");
        let registry = Registry::load_cached(dir.path(), Some(cache.path())).expect("load");
        assert_eq!(
            call_value(registry.engine(), registry.get("value").unwrap()),
            1
        );

        std::fs::write(&component, value_component(2)).expect("replace");
        let registry = Registry::load_cached(dir.path(), Some(cache.path())).expect("reload");
        assert_eq!(
            call_value(registry.engine(), registry.get("value").unwrap()),
            2
        );

        let entries: Vec<_> = std::fs::read_dir(cache.path())
            .expect("cache dir")
            .flatten()
            .map(|entry| entry.file_name().into_string().unwrap())
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "the replaced entry is removed: {entries:?}"
        );
        assert!(entries[0].starts_with("value-") && entries[0].ends_with(".cwasm"));
    }

    #[test]
    fn test_agents_compile_through_the_cache_dir() {
        let dir = tempfile::tempdir().expect("components");
        let cache = tempfile::tempdir().expect("cache");
        let registry = Registry::load_cached(dir.path(), Some(cache.path())).expect("load");
        let component = registry
            .component_from_bytes(&value_component(5))
            .expect("compile");
        assert_eq!(call_value(registry.engine(), &component), 5);
        let cached = std::fs::read_dir(cache.path()).expect("cache dir").count();
        assert_eq!(cached, 1, "the agent's precompiled form is kept");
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
