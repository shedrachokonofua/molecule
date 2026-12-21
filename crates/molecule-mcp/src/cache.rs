//! Host-wide cache of MCP servers' raw tool lists and verified skill resources,
//! shared across sessions so a new session lists tools without a network round
//! trip (MCP `2026-07-28` `ttlMs`/`cacheScope` hints + `subscriptions/listen`
//! invalidation).
//!
//! Entries never cross [`McpScope`] boundaries: the key names the scope,
//! server name, and upstream URL. Credentials are neither key nor value, and
//! responses marked `cacheScope: "private"` are never placed in the shared
//! cache.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rmcp::model::{CacheScope, ProtocolVersion, ServerCapabilities};
use sha2::{Digest, Sha256};

/// Default TTL when an MCP server omits `ttlMs`.
pub const MCP_TOOLS_TTL: Duration = Duration::from_secs(10 * 60);

/// Maximum cached server tool lists; least recently used is evicted first.
pub const MCP_TOOLS_CAPACITY: usize = 256;

/// Maximum verified `skill://` resource blobs cached per host process.
pub const MCP_SKILL_FILES_CAPACITY: usize = 512;

/// Maximum total cached bytes across all verified `skill://` blobs.
pub const MCP_SKILL_FILES_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Opaque isolation scope for shared MCP caching (e.g. `"org/project/agent"`
/// in multi-tenant runners, or `"default"` in a single-user CLI).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct McpScope(String);

impl McpScope {
    /// Creates an isolation scope from any string identifier.
    pub fn new(scope: impl Into<String>) -> Self {
        Self(scope.into())
    }

    /// The scope string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for McpScope {
    fn default() -> Self {
        Self("default".to_owned())
    }
}

/// Cache key: one server's upstream within one [`McpScope`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct McpCacheKey {
    /// Isolation scope.
    pub scope: McpScope,
    /// Server name.
    pub server: String,
    /// Normalized upstream URL.
    pub upstream: String,
}

impl McpCacheKey {
    /// Builds a cache key for `(scope, server, upstream)`.
    pub fn new(scope: McpScope, server: impl Into<String>, upstream: &url::Url) -> Self {
        Self {
            scope,
            server: server.into(),
            upstream: upstream.as_str().to_owned(),
        }
    }
}

/// What [`McpToolCache::get`] found for a key.
pub enum CacheLookup {
    /// Within its effective TTL: serve immediately.
    Fresh(Arc<Vec<rmcp::model::Tool>>),
    /// Past TTL: serve the stale list while at most one caller refreshes.
    Stale {
        /// The cached tool list.
        tools: Arc<Vec<rmcp::model::Tool>>,
        /// Whether this caller should spawn the background refresh.
        refresh: bool,
    },
    /// Not cached: caller must fetch inline.
    Miss,
}

struct Entry {
    tools: Arc<Vec<rmcp::model::Tool>>,
    capabilities: Option<ServerCapabilities>,
    protocol_version: Option<ProtocolVersion>,
    instructions: Option<String>,
    fetched: Instant,
    ttl: Duration,
    used: u64,
    refreshing: bool,
}

#[derive(Default)]
struct State {
    entries: HashMap<McpCacheKey, Entry>,
    subscriptions: HashSet<McpCacheKey>,
    clock: u64,
}

/// RAII guard releasing a host-wide `subscriptions/listen` claim on drop.
pub struct SubscriptionClaim {
    cache: Arc<McpToolCache>,
    key: McpCacheKey,
}

impl Drop for SubscriptionClaim {
    fn drop(&mut self) {
        self.cache.release_subscription(&self.key);
    }
}

/// Shared MCP tool list cache + digest-verified skill blob cache.
pub struct McpToolCache {
    ttl: Duration,
    capacity: usize,
    state: std::sync::Mutex<State>,
    skills: McpSkillCache,
}

impl Default for McpToolCache {
    fn default() -> Self {
        Self::new(MCP_TOOLS_TTL, MCP_TOOLS_CAPACITY)
    }
}

impl McpToolCache {
    /// Creates a cache with default fallback `ttl` and `capacity`.
    pub fn new(ttl: Duration, capacity: usize) -> Self {
        Self {
            ttl,
            capacity,
            state: std::sync::Mutex::new(State::default()),
            skills: McpSkillCache::default(),
        }
    }

    /// Access to the digest-verified `skill://` resource blob cache (SEP-2640).
    pub fn skills(&self) -> &McpSkillCache {
        &self.skills
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Looks up `key`, marking stale entries as refreshing for the first caller.
    pub fn get(&self, key: &McpCacheKey) -> CacheLookup {
        let mut state = self.lock();
        state.clock += 1;
        let tick = state.clock;
        let Some(entry) = state.entries.get_mut(key) else {
            return CacheLookup::Miss;
        };
        entry.used = tick;
        if entry.ttl > Duration::ZERO && entry.fetched.elapsed() < entry.ttl {
            CacheLookup::Fresh(Arc::clone(&entry.tools))
        } else {
            let refresh = !entry.refreshing;
            entry.refreshing = true;
            CacheLookup::Stale {
                tools: Arc::clone(&entry.tools),
                refresh,
            }
        }
    }

    /// Returns cached tools if present and still within TTL, without starting a refresh.
    pub fn peek(&self, key: &McpCacheKey) -> Option<Arc<Vec<rmcp::model::Tool>>> {
        let state = self.lock();
        let entry = state.entries.get(key)?;
        (entry.ttl > Duration::ZERO && entry.fetched.elapsed() < entry.ttl)
            .then(|| Arc::clone(&entry.tools))
    }

    /// Returns cached [`ServerCapabilities`] for `key`, if previously stored.
    ///
    /// Preserves `mcp_resources` / `mcp_prompts` / `mcp_skills` / `mcp_events`
    /// visibility across warm cache hits before a session opens a connection.
    pub fn capabilities(&self, key: &McpCacheKey) -> Option<ServerCapabilities> {
        let state = self.lock();
        state.entries.get(key)?.capabilities.clone()
    }

    /// Returns the cached negotiated [`ProtocolVersion`] for `key`, if
    /// previously stored.
    ///
    /// Preserves protocol-version-gated capability visibility (such as MCP
    /// `2026-07-28` `mcp_skills`) across warm cache hits before a session opens
    /// a connection.
    pub fn protocol_version(&self, key: &McpCacheKey) -> Option<ProtocolVersion> {
        let state = self.lock();
        state.entries.get(key)?.protocol_version.clone()
    }

    /// Returns the cached server-provided instructions for `key`, if stored.
    pub fn instructions(&self, key: &McpCacheKey) -> Option<String> {
        let state = self.lock();
        state.entries.get(key)?.instructions.clone()
    }

    /// Atomically returns cached [`ServerCapabilities`] paired with the
    /// negotiated [`ProtocolVersion`] for `key`, if capabilities were stored.
    pub(crate) fn capabilities_and_version(
        &self,
        key: &McpCacheKey,
    ) -> Option<(ServerCapabilities, Option<ProtocolVersion>)> {
        let state = self.lock();
        let entry = state.entries.get(key)?;
        let caps = entry.capabilities.clone()?;
        Some((caps, entry.protocol_version.clone()))
    }

    /// Inserts `tools` using the default TTL.
    pub fn insert(&self, key: McpCacheKey, tools: Arc<Vec<rmcp::model::Tool>>) {
        self.insert_with_capabilities_and_version(key, tools, None, None, None, None);
    }

    /// Inserts `tools` honoring MCP `2026-07-28` `ttlMs` and `cacheScope` hints.
    ///
    /// Responses marked [`CacheScope::Private`] are withheld from the shared
    /// cache and any existing shared entry for `key` is removed.
    pub fn insert_with_hint(
        &self,
        key: McpCacheKey,
        tools: Arc<Vec<rmcp::model::Tool>>,
        ttl_ms: Option<u64>,
        cache_scope: Option<CacheScope>,
    ) {
        self.insert_with_capabilities_and_version(key, tools, ttl_ms, cache_scope, None, None);
    }

    /// Inserts `tools` together with optional [`ServerCapabilities`] honoring
    /// MCP `2026-07-28` `ttlMs` and `cacheScope` hints.
    pub fn insert_with_capabilities(
        &self,
        key: McpCacheKey,
        tools: Arc<Vec<rmcp::model::Tool>>,
        ttl_ms: Option<u64>,
        cache_scope: Option<CacheScope>,
        capabilities: Option<ServerCapabilities>,
    ) {
        self.insert_with_capabilities_and_version(
            key,
            tools,
            ttl_ms,
            cache_scope,
            capabilities,
            None,
        );
    }

    /// Inserts `tools` together with optional [`ServerCapabilities`] and
    /// negotiated [`ProtocolVersion`], honoring MCP `2026-07-28` `ttlMs` and
    /// `cacheScope` hints.
    pub fn insert_with_capabilities_and_version(
        &self,
        key: McpCacheKey,
        tools: Arc<Vec<rmcp::model::Tool>>,
        ttl_ms: Option<u64>,
        cache_scope: Option<CacheScope>,
        capabilities: Option<ServerCapabilities>,
        protocol_version: Option<ProtocolVersion>,
    ) {
        self.insert_with_peer_meta(
            key,
            tools,
            ttl_ms,
            cache_scope,
            capabilities,
            protocol_version,
            None,
        );
    }

    /// Inserts `tools` together with optional [`ServerCapabilities`], negotiated
    /// [`ProtocolVersion`], and server-provided `instructions`, honoring MCP
    /// `2026-07-28` `ttlMs` and `cacheScope` hints.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_peer_meta(
        &self,
        key: McpCacheKey,
        tools: Arc<Vec<rmcp::model::Tool>>,
        ttl_ms: Option<u64>,
        cache_scope: Option<CacheScope>,
        capabilities: Option<ServerCapabilities>,
        protocol_version: Option<ProtocolVersion>,
        instructions: Option<String>,
    ) {
        if cache_scope == Some(CacheScope::Private) {
            self.remove(&key);
            return;
        }
        let ttl = ttl_ms.map(Duration::from_millis).unwrap_or(self.ttl);
        let mut state = self.lock();
        if self.capacity == 0 {
            return;
        }
        if !state.entries.contains_key(&key)
            && state.entries.len() >= self.capacity
            && let Some(oldest) = state
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(k, _)| k.clone())
        {
            state.entries.remove(&oldest);
        }
        let preserved_caps = capabilities.or_else(|| {
            state
                .entries
                .get(&key)
                .and_then(|existing| existing.capabilities.clone())
        });
        let preserved_version = protocol_version.or_else(|| {
            state
                .entries
                .get(&key)
                .and_then(|existing| existing.protocol_version.clone())
        });
        let preserved_instructions = instructions.filter(|s| !s.trim().is_empty()).or_else(|| {
            state
                .entries
                .get(&key)
                .and_then(|existing| existing.instructions.clone())
        });
        state.clock += 1;
        let tick = state.clock;
        state.entries.insert(
            key,
            Entry {
                tools,
                capabilities: preserved_caps,
                protocol_version: preserved_version,
                instructions: preserved_instructions,
                fetched: Instant::now(),
                ttl,
                used: tick,
                refreshing: false,
            },
        );
    }

    /// Removes `key` from the shared cache.
    pub fn remove(&self, key: &McpCacheKey) {
        self.lock().entries.remove(key);
    }

    /// Clears the `refreshing` flag without replacing the cached entry.
    pub fn finish_refresh(&self, key: &McpCacheKey) {
        if let Some(entry) = self.lock().entries.get_mut(key) {
            entry.refreshing = false;
        }
    }

    /// Invalidates all entries for `(scope, server)` (e.g. on `notifications/tools/list_changed`).
    pub fn invalidate_server(&self, scope: &McpScope, server: &str) {
        self.lock()
            .entries
            .retain(|k, _| !(k.scope == *scope && k.server == server));
    }

    /// Claims the host-wide `subscriptions/listen` stream for `key`, returning
    /// `None` if another connection already holds it.
    pub fn claim_subscription(self: &Arc<Self>, key: McpCacheKey) -> Option<SubscriptionClaim> {
        let mut state = self.lock();
        if state.subscriptions.insert(key.clone()) {
            Some(SubscriptionClaim {
                cache: Arc::clone(self),
                key,
            })
        } else {
            None
        }
    }

    fn release_subscription(&self, key: &McpCacheKey) {
        self.lock().subscriptions.remove(key);
    }

    /// Number of currently cached server tool lists.
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Whether no tool lists are currently cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Digest-verified LRU cache for `skill://` resource files (SEP-2640).
pub struct McpSkillCache {
    capacity: usize,
    max_bytes: usize,
    state: std::sync::Mutex<SkillCacheState>,
}

#[derive(Default)]
struct SkillCacheState {
    entries: HashMap<String, SkillEntry>,
    total_bytes: usize,
    clock: u64,
}

struct SkillEntry {
    bytes: Arc<[u8]>,
    used: u64,
}

impl Default for McpSkillCache {
    fn default() -> Self {
        Self::new(MCP_SKILL_FILES_CAPACITY, MCP_SKILL_FILES_MAX_BYTES)
    }
}

impl McpSkillCache {
    /// Creates a skill blob cache bounded by `capacity` entries and `max_bytes`.
    pub fn new(capacity: usize, max_bytes: usize) -> Self {
        Self {
            capacity,
            max_bytes,
            state: std::sync::Mutex::new(SkillCacheState::default()),
        }
    }

    /// Returns cached bytes for `sha256_hex` if present.
    pub fn get(&self, sha256_hex: &str) -> Option<Arc<[u8]>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.clock += 1;
        let tick = state.clock;
        let entry = state.entries.get_mut(sha256_hex)?;
        entry.used = tick;
        Some(Arc::clone(&entry.bytes))
    }

    /// Verifies `bytes` against `expected_sha256` (optional `"sha256:"` prefix,
    /// case-insensitive hex) and stores it in the cache on match.
    pub fn verify_and_insert(
        &self,
        expected_sha256: &str,
        bytes: Vec<u8>,
    ) -> Result<Arc<[u8]>, String> {
        let expected = expected_sha256
            .strip_prefix("sha256:")
            .unwrap_or(expected_sha256)
            .to_ascii_lowercase();
        let actual = hex::encode(Sha256::digest(&bytes));
        if actual != expected {
            return Err(format!(
                "skill resource sha256 mismatch: expected {expected}, got {actual}"
            ));
        }
        let arc: Arc<[u8]> = Arc::from(bytes);
        if self.capacity == 0 || arc.len() > self.max_bytes {
            return Ok(arc);
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.entries.contains_key(&actual) {
            while (state.entries.len() >= self.capacity
                || state.total_bytes + arc.len() > self.max_bytes)
                && let Some(oldest) = state
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.used)
                    .map(|(k, _)| k.clone())
            {
                if let Some(removed) = state.entries.remove(&oldest) {
                    state.total_bytes = state.total_bytes.saturating_sub(removed.bytes.len());
                }
            }
            state.clock += 1;
            let tick = state.clock;
            state.total_bytes += arc.len();
            state.entries.insert(
                actual,
                SkillEntry {
                    bytes: Arc::clone(&arc),
                    used: tick,
                },
            );
        }
        Ok(arc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(server: &str) -> McpCacheKey {
        McpCacheKey::new(
            McpScope::new("acme/proj/agent"),
            server,
            &"http://mcp.example/mcp".parse().unwrap(),
        )
    }

    #[test]
    fn fresh_stale_private_and_zero_ttl_semantics() {
        let cache = McpToolCache::new(Duration::from_secs(60), 4);
        let k = key("web");
        assert!(matches!(cache.get(&k), CacheLookup::Miss));
        cache.insert(k.clone(), Arc::new(Vec::new()));
        assert!(matches!(cache.get(&k), CacheLookup::Fresh(_)));

        // Private scope removes any shared entry and is never shared.
        cache.insert_with_hint(
            k.clone(),
            Arc::new(Vec::new()),
            Some(60_000),
            Some(CacheScope::Private),
        );
        assert!(matches!(cache.get(&k), CacheLookup::Miss));

        // ttlMs = 0 is immediately stale on next lookup, handing refresh to one caller.
        cache.insert_with_hint(k.clone(), Arc::new(Vec::new()), Some(0), None);
        assert!(matches!(
            cache.get(&k),
            CacheLookup::Stale { refresh: true, .. }
        ));
        assert!(matches!(
            cache.get(&k),
            CacheLookup::Stale { refresh: false, .. }
        ));
    }

    #[test]
    fn subscription_claims_deduplicate_and_release_on_drop() {
        let cache = Arc::new(McpToolCache::default());
        let k = key("events");
        let first = cache.claim_subscription(k.clone());
        assert!(first.is_some());
        assert!(cache.claim_subscription(k.clone()).is_none());
        drop(first);
        assert!(cache.claim_subscription(k).is_some());
    }

    #[test]
    fn skill_cache_verifies_digest_and_rejects_tampering() {
        let cache = McpSkillCache::default();
        let data = b"# Skill\nhello".to_vec();
        let digest = hex::encode(Sha256::digest(&data));
        let stored = cache
            .verify_and_insert(&format!("sha256:{digest}"), data.clone())
            .unwrap();
        assert_eq!(stored.as_ref(), data.as_slice());
        assert_eq!(cache.get(&digest).unwrap().as_ref(), data.as_slice());
        assert!(
            cache
                .verify_and_insert(&digest, b"tampered".to_vec())
                .is_err()
        );
    }

    #[test]
    fn capabilities_are_cached_and_preserved_across_hint_inserts() {
        let cache = McpToolCache::new(Duration::from_secs(60), 4);
        let k = key("docs");
        let mut caps = ServerCapabilities::default();
        caps.resources = Some(Default::default());
        caps.prompts = Some(Default::default());

        cache.insert_with_capabilities(k.clone(), Arc::new(Vec::new()), None, None, Some(caps));
        let cached = cache.capabilities(&k).expect("cached capabilities");
        assert!(cached.resources.is_some());
        assert!(cached.prompts.is_some());

        // Subsequent insert without capabilities preserves prior cached capabilities.
        cache.insert_with_hint(k.clone(), Arc::new(Vec::new()), Some(60_000), None);
        let still_cached = cache.capabilities(&k).expect("preserved capabilities");
        assert!(still_cached.resources.is_some());
        assert!(still_cached.prompts.is_some());
    }

    #[test]
    fn protocol_version_round_trips_and_is_preserved_across_hint_inserts() {
        let cache = McpToolCache::new(Duration::from_secs(60), 4);
        let k = key("meridian");
        assert_eq!(cache.protocol_version(&k), None);

        let mut caps = ServerCapabilities::default();
        caps.resources = Some(Default::default());
        cache.insert_with_capabilities_and_version(
            k.clone(),
            Arc::new(Vec::new()),
            Some(60_000),
            Some(CacheScope::Public),
            Some(caps.clone()),
            Some(ProtocolVersion::V_2026_07_28),
        );
        assert_eq!(
            cache.protocol_version(&k),
            Some(ProtocolVersion::V_2026_07_28)
        );
        let (cached_caps, cached_version) = cache
            .capabilities_and_version(&k)
            .expect("cached capabilities and version");
        assert!(cached_caps.resources.is_some());
        assert_eq!(cached_version, Some(ProtocolVersion::V_2026_07_28));

        // Subsequent inserts that omit protocol_version preserve the cached value.
        cache.insert_with_hint(k.clone(), Arc::new(Vec::new()), Some(60_000), None);
        assert_eq!(
            cache.protocol_version(&k),
            Some(ProtocolVersion::V_2026_07_28)
        );
        cache.insert_with_capabilities(
            k.clone(),
            Arc::new(Vec::new()),
            Some(60_000),
            None,
            Some(caps.clone()),
        );
        assert_eq!(
            cache.protocol_version(&k),
            Some(ProtocolVersion::V_2026_07_28)
        );

        // Passing an explicit new version updates the cached value.
        cache.insert_with_capabilities_and_version(
            k.clone(),
            Arc::new(Vec::new()),
            Some(60_000),
            None,
            Some(caps),
            Some(ProtocolVersion::V_2025_11_25),
        );
        assert_eq!(
            cache.protocol_version(&k),
            Some(ProtocolVersion::V_2025_11_25)
        );

        // Private responses evict the shared entry including protocol_version.
        cache.insert_with_capabilities_and_version(
            k.clone(),
            Arc::new(Vec::new()),
            Some(60_000),
            Some(CacheScope::Private),
            None,
            Some(ProtocolVersion::V_2026_07_28),
        );
        assert_eq!(cache.protocol_version(&k), None);
        assert!(cache.capabilities_and_version(&k).is_none());
    }
}
