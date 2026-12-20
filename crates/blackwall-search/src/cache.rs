use lru::LruCache;
use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Mutex as Gate;

/// TTL + LRU cache with per-key single-flight. A repeated query is answered from memory,
/// and concurrent identical queries make one engine request. Cache hits never reach a
/// provider, so they cost no search quota.
pub struct Cache {
    enabled: bool,
    ttl: Duration,
    max_bytes: usize,
    entries: Mutex<Entries>,
    gates: Mutex<HashMap<String, Arc<Gate<()>>>>,
}

struct Entries {
    used: usize,
    lru: LruCache<String, (Instant, Arc<String>)>,
}

struct Flight<'a> {
    gates: &'a Mutex<HashMap<String, Arc<Gate<()>>>>,
    key: &'a str,
    gate: Arc<Gate<()>>,
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut gates = self.gates.lock().expect("gate lock");
        // The map and this flight are the last owners only when no waiter remains.
        if Arc::strong_count(&self.gate) == 2 {
            gates.remove(self.key);
        }
    }
}

impl Cache {
    pub fn new(entries: usize, ttl: Duration, enabled: bool, max_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(entries.max(1)).expect("non-zero");
        Self {
            enabled: enabled && entries > 0 && max_bytes > 0 && !ttl.is_zero(),
            ttl,
            max_bytes,
            entries: Mutex::new(Entries {
                used: 0,
                lru: LruCache::new(cap),
            }),
            gates: Mutex::new(HashMap::new()),
        }
    }

    fn lookup(&self, key: &str) -> Option<Arc<String>> {
        let mut c = self.entries.lock().expect("cache lock");
        match c.lru.get(key) {
            Some((at, value)) if at.elapsed() < self.ttl => Some(value.clone()),
            Some(_) => {
                if let Some((k, (_, v))) = c.lru.pop_entry(key) {
                    c.used -= k.len() + v.len();
                }
                None
            }
            None => None,
        }
    }

    fn store(&self, key: String, value: Arc<String>) {
        let size = key.len() + value.len();
        if size > self.max_bytes {
            return;
        }
        let mut entries = self.entries.lock().expect("cache lock");
        while entries.used > self.max_bytes - size {
            let (k, (_, v)) = entries.lru.pop_lru().expect("accounted entry");
            entries.used -= k.len() + v.len();
        }
        if let Some((k, (_, v))) = entries.lru.push(key, (Instant::now(), value)) {
            entries.used -= k.len() + v.len();
        }
        entries.used += size;
    }

    pub async fn get_or_load<F, Fut, E>(&self, key: String, load: F) -> Result<Arc<String>, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<String, E>>,
    {
        self.get_or_load_when(key, load, |_| true).await
    }

    /// `keep` decides whether a freshly loaded value is worth caching. A degraded or
    /// empty answer is not: caching it would replay a bad provider moment for the whole
    /// TTL, and repeated queries would keep refreshing it.
    pub async fn get_or_load_when<F, Fut, E, P>(
        &self,
        key: String,
        load: F,
        keep: P,
    ) -> Result<Arc<String>, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<String, E>>,
        P: Fn(&str) -> bool,
    {
        if !self.enabled {
            return Ok(Arc::new(load().await?));
        }
        if let Some(v) = self.lookup(&key) {
            return Ok(v);
        }
        let gate = {
            let mut g = self.gates.lock().expect("gate lock");
            g.entry(key.clone())
                .or_insert_with(|| Arc::new(Gate::new(())))
                .clone()
        };
        let flight = Flight {
            gates: &self.gates,
            key: &key,
            gate,
        };
        let _held = flight.gate.lock().await;
        if let Some(v) = self.lookup(&key) {
            return Ok(v);
        }
        let value = Arc::new(load().await?);
        if keep(&value) {
            self.store(key.clone(), value.clone());
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn evicts_by_bytes_not_by_count() {
        let c = Cache::new(100, Duration::from_secs(60), true, 1000);
        let big = "x".repeat(600);
        let a = c
            .get_or_load("k1".into(), || async { Ok::<_, String>(big.clone()) })
            .await
            .unwrap();
        assert_eq!(a.len(), 600);
        c.get_or_load("k2".into(), || async { Ok::<_, String>(big.clone()) })
            .await
            .unwrap();
        // 1200 bytes against a 1000-byte ceiling: the first key must be gone
        assert!(
            c.lookup("k1").is_none(),
            "oldest entry evicted to stay under the ceiling"
        );
        assert!(c.lookup("k2").is_some());
    }

    #[tokio::test]
    async fn expiry_reclaims_the_byte_budget() {
        let c = Cache::new(8, Duration::from_secs(60), true, 10);
        c.store("expired".into(), Arc::new("a".into()));
        c.entries.lock().unwrap().lru.peek_mut("expired").unwrap().0 =
            Instant::now() - Duration::from_secs(61);
        c.store("b".into(), Arc::new("c".into()));
        assert!(c.lookup("expired").is_none());
        c.store("new".into(), Arc::new("value".into()));
        assert!(c.lookup("b").is_some());
        assert_eq!(c.entries.lock().unwrap().used, 10);
    }

    #[tokio::test]
    async fn an_oversized_value_preserves_existing_entries() {
        let c = Cache::new(8, Duration::from_secs(60), true, 10);
        c.store("small".into(), Arc::new("yes".into()));
        let value = c
            .get_or_load("large".into(), || async { Ok::<_, String>("x".repeat(60)) })
            .await
            .unwrap();
        assert_eq!(value.len(), 60);
        assert!(c.lookup("small").is_some());
        assert!(c.lookup("large").is_none());
        assert!(c.gates.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn cancelling_a_load_removes_its_gate() {
        let c = Arc::new(Cache::new(8, Duration::from_secs(60), true, 64));
        let (started, ready) = tokio::sync::oneshot::channel();
        let cache = Arc::clone(&c);
        let task = tokio::spawn(async move {
            cache
                .get_or_load("key".into(), || async {
                    started.send(()).unwrap();
                    std::future::pending::<Result<String, String>>().await
                })
                .await
        });
        ready.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(c.gates.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_value_the_caller_rejects_is_not_cached() {
        let c = Cache::new(8, Duration::from_secs(60), true, 1 << 20);
        let first = c
            .get_or_load_when(
                "k".into(),
                || async { Ok::<_, String>("bad".into()) },
                |v| v == "good",
            )
            .await
            .unwrap();
        assert_eq!(*first, "bad");
        assert!(
            c.lookup("k").is_none(),
            "the caller rejected it, so it was not stored"
        );
        let second = c
            .get_or_load_when(
                "k".into(),
                || async { Ok::<_, String>("good".into()) },
                |v| v == "good",
            )
            .await
            .unwrap();
        assert_eq!(*second, "good");
        assert!(c.lookup("k").is_some());
    }

    #[tokio::test]
    async fn a_disabled_cache_always_reloads() {
        let c = Cache::new(8, Duration::from_secs(60), false, 1 << 20);
        let first = c
            .get_or_load("k".into(), || async { Ok::<_, String>("one".into()) })
            .await
            .unwrap();
        let second = c
            .get_or_load("k".into(), || async { Ok::<_, String>("two".into()) })
            .await
            .unwrap();
        assert_eq!(*first, "one");
        assert_eq!(*second, "two");
    }

    #[tokio::test]
    async fn concurrent_identical_requests_make_one_load() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let c = std::sync::Arc::new(Cache::new(8, Duration::from_secs(60), true, 1 << 20));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = c.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_load("same".into(), || async {
                    CALLS.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Ok::<_, String>("value".into())
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            assert_eq!(*h.await.unwrap(), "value");
        }
        assert!(c.gates.lock().unwrap().is_empty());
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            1,
            "one engine load for eight callers"
        );
    }
}
