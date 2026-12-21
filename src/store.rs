use crate::config::data_dir;
use serde::{Deserialize, Serialize};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Store {
    #[serde(default)]
    pub projects: Vec<Project>,
    #[serde(default)]
    pub active_project_id: Option<String>,
    #[serde(default)]
    pub active_thread_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub path: String,
    #[serde(default = "default_true")]
    pub expanded: bool,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub threads: Vec<Thread>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Thread {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    #[serde(default)]
    pub provider_name: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub reasoning_level: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub unread_finished: bool,
    #[serde(default)]
    pub finished_at: u64,
    #[serde(default)]
    pub messages: Vec<StoredMessage>,
    /// Model-authored rolling checkpoint replacing stored messages older than
    /// `context_summary_covers` in API requests. The visible transcript is
    /// never deleted; the full pre-compaction messages are archived on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_summary: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub context_summary_covers: usize,
}

fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub attachments: Vec<String>,
    #[serde(default)]
    pub tool_events: Vec<String>,
}

fn default_true() -> bool {
    true
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn make_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}-{nanos:x}")
}

impl Store {
    pub fn load() -> Self {
        let p = data_dir().join("store.json");
        if let Ok(text) = fs::read_to_string(&p)
            && let Ok(s) = serde_json::from_str::<Store>(&text) {
                return s;
            }
        Store::default()
    }

    pub fn save(&self) -> Result<(), String> {
        let dir = data_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("create store dir: {e}"))?;
        let text = serde_json::to_string_pretty(self).map_err(|e| format!("serialize store: {e}"))?;
        fs::write(dir.join("store.json"), text).map_err(|e| format!("write store: {e}"))
    }

    pub fn create_project(&mut self, name: String, path: String) -> String {
        let id = make_id("proj");
        self.projects.push(Project {
            id: id.clone(),
            name,
            path,
            expanded: true,
            pinned: false,
            threads: Vec::new(),
        });
        self.active_project_id = Some(id.clone());
        self.active_thread_id = None;
        id
    }

    pub fn create_thread(&mut self, project_id: &str, title: String) -> Option<String> {
        let p = self.projects.iter_mut().find(|p| p.id == project_id)?;
        p.expanded = true;
        // Reuse an existing empty "New thread" instead of stacking duplicates.
        if title == "New thread"
            && let Some(existing) = p
                .threads
                .iter()
                .find(|t| t.messages.is_empty() && t.title == "New thread")
            {
                let eid = existing.id.clone();
                self.active_project_id = Some(project_id.to_string());
                self.active_thread_id = Some(eid.clone());
                return Some(eid);
            }
        let tid = make_id("thr");
        p.threads.insert(
            0,
            Thread {
                id: tid.clone(),
                title,
                created_at: now_unix(),
                provider_name: None,
                model_id: None,
                reasoning_level: None,
                pinned: false,
                unread_finished: false,
                finished_at: 0,
                messages: Vec::new(),
                context_summary: None,
                context_summary_covers: 0,
            },
        );
        self.sort_threads_in(project_id);
        self.active_project_id = Some(project_id.to_string());
        self.active_thread_id = Some(tid.clone());
        Some(tid)
    }

    pub fn sort_projects(&mut self) {
        self.projects.sort_by_key(|p| !p.pinned);
    }

    pub fn sort_threads_in(&mut self, project_id: &str) {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id) {
            p.threads.sort_by(|a, b| {
                b.pinned
                    .cmp(&a.pinned)
                    .then_with(|| b.unread_finished.cmp(&a.unread_finished))
                    .then_with(|| b.finished_at.cmp(&a.finished_at))
                    .then_with(|| b.created_at.cmp(&a.created_at))
            });
        }
    }

    pub fn toggle_pin_project(&mut self, project_id: &str) {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id) {
            p.pinned = !p.pinned;
        }
        self.sort_projects();
    }

    pub fn delete_project(&mut self, project_id: &str) {
        // Attachment storage lives exactly as long as its thread.
        let thread_ids: Vec<String> = self
            .projects
            .iter()
            .find(|p| p.id == project_id)
            .map(|p| p.threads.iter().map(|t| t.id.clone()).collect())
            .unwrap_or_default();
        for tid in &thread_ids {
            crate::media::delete_thread_storage(tid);
        }
        self.projects.retain(|p| p.id != project_id);
        if self.active_project_id.as_deref() == Some(project_id) {
            self.active_project_id = self.projects.first().map(|p| p.id.clone());
            self.active_thread_id = self
                .projects
                .first()
                .and_then(|p| p.threads.first().map(|t| t.id.clone()));
        }
    }

    pub fn toggle_pin_thread(&mut self, project_id: &str, thread_id: &str) {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id) {
                t.pinned = !t.pinned;
            }
        self.sort_threads_in(project_id);
    }

    pub fn delete_thread(&mut self, project_id: &str, thread_id: &str) {
        crate::media::delete_thread_storage(thread_id);
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id) {
            p.threads.retain(|t| t.id != thread_id);
            if self.active_thread_id.as_deref() == Some(thread_id) {
                self.active_thread_id = p.threads.first().map(|t| t.id.clone());
            }
        }
    }

    pub fn mark_thread_finished(&mut self, project_id: &str, thread_id: &str, is_viewing: bool) {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id) {
                t.finished_at = now_unix();
                if !is_viewing {
                    t.unread_finished = true;
                }
            }
        self.sort_threads_in(project_id);
    }

    pub fn clear_unread(&mut self, project_id: &str, thread_id: &str) -> bool {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id)
                && t.unread_finished {
                    t.unread_finished = false;
                    return true;
                }
        false
    }

    pub fn set_context_summary(
        &mut self,
        project_id: &str,
        thread_id: &str,
        summary: String,
        covers: usize,
    ) -> bool {
        let Some(thread) = self
            .projects
            .iter_mut()
            .find(|p| p.id == project_id)
            .and_then(|p| p.threads.iter_mut().find(|t| t.id == thread_id))
        else {
            return false;
        };
        thread.context_summary = Some(summary);
        thread.context_summary_covers = covers;
        true
    }

    pub fn active_thread_mut(&mut self) -> Option<&mut Thread> {
        let pid = self.active_project_id.clone()?;
        let tid = self.active_thread_id.clone()?;
        self.thread_mut(&pid, &tid)
    }

    pub fn thread_mut(&mut self, project_id: &str, thread_id: &str) -> Option<&mut Thread> {
        let p = self.projects.iter_mut().find(|p| p.id == project_id)?;
        p.threads.iter_mut().find(|t| t.id == thread_id)
    }

    pub fn active_thread(&self) -> Option<&Thread> {
        let pid = self.active_project_id.as_deref()?;
        let tid = self.active_thread_id.as_deref()?;
        let p = self.projects.iter().find(|p| p.id == pid)?;
        p.threads.iter().find(|t| t.id == tid)
    }

    pub fn active_project_path(&self) -> String {
        if let Some(pid) = self.active_project_id.as_deref()
            && let Some(p) = self.projects.iter().find(|p| p.id == pid) {
                return p.path.clone();
            }
        ".".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thread(id: &str) -> Thread {
        Thread {
            id: id.into(),
            title: id.into(),
            created_at: 0,
            provider_name: None,
            model_id: None,
            reasoning_level: None,
            pinned: false,
            unread_finished: false,
            finished_at: 0,
            messages: Vec::new(),
            context_summary: None,
            context_summary_covers: 0,
        }
    }

    #[test]
    fn thread_mut_targets_only_the_originating_project_and_thread() {
        let mut store = Store {
            projects: vec![
                Project {
                    id: "p1".into(),
                    name: "P1".into(),
                    path: ".".into(),
                    expanded: true,
                    pinned: false,
                    threads: vec![thread("t1"), thread("t2")],
                },
                Project {
                    id: "p2".into(),
                    name: "P2".into(),
                    path: ".".into(),
                    expanded: true,
                    pinned: false,
                    threads: vec![thread("t3")],
                },
            ],
            active_project_id: Some("p1".into()),
            active_thread_id: Some("t2".into()),
        };
        store
            .thread_mut("p1", "t1")
            .unwrap()
            .messages
            .push(StoredMessage {
                role: "assistant".into(),
                content: "only thread one".into(),
                reasoning: String::new(),
                attachments: Vec::new(),
                tool_events: Vec::new(),
            });
        assert_eq!(store.projects[0].threads[0].messages.len(), 1);
        assert!(store.projects[0].threads[1].messages.is_empty(), "active/other thread untouched");
        assert!(store.projects[1].threads[0].messages.is_empty(), "other project untouched");
        // A deleted/stale origin is a harmless no-op rather than a redirect to
        // whichever thread happens to be active now.
        assert!(store.thread_mut("p1", "deleted").is_none());
    }
}
