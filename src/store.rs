use crate::config::data_dir;
use serde::{Deserialize, Serialize};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

/// Virtual project id used to route independent chat threads (which do not
/// belong to any user project) through the same turn/streaming machinery.
pub const CHAT_PROJECT_ID: &str = "__blackwall_chats__";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum SidebarTab {
    #[default]
    Work,
    Chat,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Store {
    #[serde(default)]
    pub active_tab: SidebarTab,
    #[serde(default)]
    pub projects: Vec<Project>,
    #[serde(default)]
    pub active_project_id: Option<String>,
    #[serde(default)]
    pub active_thread_id: Option<String>,
    #[serde(default)]
    pub chats: Vec<Thread>,
    #[serde(default)]
    pub active_chat_id: Option<String>,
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
    /// Files or images the assistant explicitly shared into chat (or a user's
    /// displayed media). Kept separate from `attachments` so chat-shared output
    /// is never re-sent to the model as user input on later turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chat_attachments: Vec<ChatAttachment>,
}

/// A media/file card shown inline in a conversation message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatAttachment {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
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
    fn empty_thread(title: impl Into<String>) -> Thread {
        Thread {
            id: make_id("thr"),
            title: title.into(),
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
        }
    }

    /// Every project always has at least one thread, so opening or creating a
    /// project never lands on an empty project that needs a manual "+" click.
    fn ensure_project_has_thread(&mut self, project_id: &str) {
        let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id) else {
            return;
        };
        if !p.threads.is_empty() {
            return;
        }
        let thread = Self::empty_thread("New thread");
        let tid = thread.id.clone();
        p.threads.push(thread);
        if self.active_project_id.as_deref() == Some(project_id) && self.active_thread_id.is_none()
        {
            self.active_thread_id = Some(tid);
        }
    }

    /// Always keep at least one standalone chat ready so switching to the Chat
    /// tab never lands on an empty state that requires clicking "+".
    pub fn ensure_has_chat(&mut self) {
        if self.chats.is_empty() {
            let chat = Self::empty_thread("New chat");
            let cid = chat.id.clone();
            self.chats.push(chat);
            self.active_chat_id = Some(cid);
        } else if self
            .active_chat_id
            .as_deref()
            .is_none_or(|cid| !self.chats.iter().any(|c| c.id == cid))
        {
            self.active_chat_id = self.chats.first().map(|c| c.id.clone());
        }
    }

    pub fn load() -> Self {
        let p = data_dir().join("store.json");
        if let Ok(text) = fs::read_to_string(&p)
            && let Ok(mut s) = serde_json::from_str::<Store>(&text)
        {
            let empty_projects: Vec<String> = s
                .projects
                .iter()
                .filter(|p| p.threads.is_empty())
                .map(|p| p.id.clone())
                .collect();
            for pid in empty_projects {
                s.ensure_project_has_thread(&pid);
            }
            if s.active_project_id.is_some() && s.active_thread_id.is_none() {
                s.active_thread_id = s
                    .active_project_id
                    .as_deref()
                    .and_then(|pid| s.projects.iter().find(|p| p.id == pid))
                    .and_then(|p| p.threads.first().map(|t| t.id.clone()));
            }
            s.ensure_has_chat();
            return s;
        }
        let mut s = Store::default();
        s.ensure_has_chat();
        s
    }

    pub fn save(&self) -> Result<(), String> {
        let dir = data_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("create store dir: {e}"))?;
        let text =
            serde_json::to_string_pretty(self).map_err(|e| format!("serialize store: {e}"))?;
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
        self.create_thread(&id, "New thread".into());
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
            let next_pid = self.projects.first().map(|p| p.id.clone());
            self.active_project_id = next_pid.clone();
            if let Some(pid) = next_pid.as_deref() {
                self.ensure_project_has_thread(pid);
            }
            self.active_thread_id = self
                .active_project_id
                .as_deref()
                .and_then(|pid| self.projects.iter().find(|p| p.id == pid))
                .and_then(|p| p.threads.first().map(|t| t.id.clone()));
        }
    }

    pub fn create_chat(&mut self, title: String) -> String {
        // Reuse an existing empty "New chat" instead of stacking duplicates.
        if title == "New chat"
            && let Some(existing) = self
                .chats
                .iter()
                .find(|t| t.messages.is_empty() && t.title == "New chat")
        {
            let eid = existing.id.clone();
            self.active_chat_id = Some(eid.clone());
            return eid;
        }
        let cid = make_id("chat");
        let mut chat = Self::empty_thread(title);
        chat.id = cid.clone();
        self.chats.insert(0, chat);
        self.sort_chats();
        self.active_chat_id = Some(cid.clone());
        cid
    }

    pub fn sort_chats(&mut self) {
        self.chats.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| b.unread_finished.cmp(&a.unread_finished))
                .then_with(|| b.finished_at.cmp(&a.finished_at))
                .then_with(|| b.created_at.cmp(&a.created_at))
        });
    }

    pub fn toggle_pin_chat(&mut self, chat_id: &str) {
        if let Some(t) = self.chats.iter_mut().find(|t| t.id == chat_id) {
            t.pinned = !t.pinned;
        }
        self.sort_chats();
    }

    pub fn delete_chat(&mut self, chat_id: &str) {
        crate::media::delete_thread_storage(chat_id);
        // Chat-local memory banks and archived turns die with the chat; the
        // global "user" bank and agent notes survive for future conversations.
        crate::memory::delete_chat_memory(chat_id);
        self.chats.retain(|t| t.id != chat_id);
        self.ensure_has_chat();
    }

    pub fn is_chat_mode(&self) -> bool {
        self.active_tab == SidebarTab::Chat
    }

    /// Active scope id: `CHAT_PROJECT_ID` in Chat mode, or the selected work project id.
    pub fn active_scope_id(&self) -> Option<&str> {
        if self.is_chat_mode() {
            Some(CHAT_PROJECT_ID)
        } else {
            self.active_project_id.as_deref()
        }
    }

    /// Active thread/chat id for the currently selected sidebar tab.
    pub fn active_item_id(&self) -> Option<&str> {
        if self.is_chat_mode() {
            self.active_chat_id.as_deref()
        } else {
            self.active_thread_id.as_deref()
        }
    }

    pub fn toggle_pin_thread(&mut self, project_id: &str, thread_id: &str) {
        if project_id == CHAT_PROJECT_ID {
            self.toggle_pin_chat(thread_id);
            return;
        }
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id)
        {
            t.pinned = !t.pinned;
        }
        self.sort_threads_in(project_id);
    }

    pub fn delete_thread(&mut self, project_id: &str, thread_id: &str) {
        if project_id == CHAT_PROJECT_ID {
            self.delete_chat(thread_id);
            return;
        }
        crate::media::delete_thread_storage(thread_id);
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id) {
            p.threads.retain(|t| t.id != thread_id);
        }
        self.ensure_project_has_thread(project_id);
        if self.active_project_id.as_deref() == Some(project_id)
            && self.active_thread_id.as_deref().is_none_or(|tid| {
                !self
                    .projects
                    .iter()
                    .find(|p| p.id == project_id)
                    .is_some_and(|p| p.threads.iter().any(|t| t.id == tid))
            })
        {
            self.active_thread_id = self
                .projects
                .iter()
                .find(|p| p.id == project_id)
                .and_then(|p| p.threads.first().map(|t| t.id.clone()));
        }
    }

    pub fn mark_thread_finished(&mut self, project_id: &str, thread_id: &str, is_viewing: bool) {
        if project_id == CHAT_PROJECT_ID {
            if let Some(t) = self.chats.iter_mut().find(|t| t.id == thread_id) {
                t.finished_at = now_unix();
                if !is_viewing {
                    t.unread_finished = true;
                }
            }
            self.sort_chats();
            return;
        }
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id)
        {
            t.finished_at = now_unix();
            if !is_viewing {
                t.unread_finished = true;
            }
        }
        self.sort_threads_in(project_id);
    }

    pub fn clear_unread(&mut self, project_id: &str, thread_id: &str) -> bool {
        if project_id == CHAT_PROJECT_ID {
            if let Some(t) = self.chats.iter_mut().find(|t| t.id == thread_id)
                && t.unread_finished
            {
                t.unread_finished = false;
                return true;
            }
            return false;
        }
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == project_id)
            && let Some(t) = p.threads.iter_mut().find(|t| t.id == thread_id)
            && t.unread_finished
        {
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
        let Some(thread) = self.thread_mut(project_id, thread_id) else {
            return false;
        };
        thread.context_summary = Some(summary);
        thread.context_summary_covers = covers;
        true
    }

    pub fn active_thread_mut(&mut self) -> Option<&mut Thread> {
        if self.is_chat_mode() {
            let cid = self.active_chat_id.clone()?;
            return self.chats.iter_mut().find(|t| t.id == cid);
        }
        let pid = self.active_project_id.clone()?;
        let tid = self.active_thread_id.clone()?;
        self.thread_mut(&pid, &tid)
    }

    pub fn thread_mut(&mut self, project_id: &str, thread_id: &str) -> Option<&mut Thread> {
        if project_id == CHAT_PROJECT_ID {
            return self.chats.iter_mut().find(|t| t.id == thread_id);
        }
        let p = self.projects.iter_mut().find(|p| p.id == project_id)?;
        p.threads.iter_mut().find(|t| t.id == thread_id)
    }

    pub fn active_thread(&self) -> Option<&Thread> {
        if self.is_chat_mode() {
            let cid = self.active_chat_id.as_deref()?;
            return self.chats.iter().find(|t| t.id == cid);
        }
        let pid = self.active_project_id.as_deref()?;
        let tid = self.active_thread_id.as_deref()?;
        let p = self.projects.iter().find(|p| p.id == pid)?;
        p.threads.iter().find(|t| t.id == tid)
    }

    pub fn active_project_path(&self) -> String {
        if self.is_chat_mode() {
            // A visible, user-friendly Chat workspace (Documents\\Blackwall)
            // rather than an app-internal folder, so files the agent makes are
            // easy for non-technical users to find.
            let dir = crate::chat::workspace_dir();
            let _ = fs::create_dir_all(&dir);
            return dir.to_string_lossy().into_owned();
        }
        if let Some(pid) = self.active_project_id.as_deref()
            && let Some(p) = self.projects.iter().find(|p| p.id == pid)
        {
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
    fn new_project_automatically_gets_one_empty_new_thread() {
        let mut store = Store::default();
        let pid = store.create_project("P1".into(), ".".into());
        let project = store.projects.iter().find(|p| p.id == pid).unwrap();
        assert_eq!(project.threads.len(), 1);
        assert_eq!(project.threads[0].title, "New thread");
        assert!(project.threads[0].messages.is_empty());
        assert_eq!(store.active_project_id.as_deref(), Some(pid.as_str()));
        assert_eq!(
            store.active_thread_id.as_deref(),
            Some(project.threads[0].id.as_str())
        );
    }

    #[test]
    fn a_project_is_never_left_without_a_thread() {
        let mut store = Store::default();
        let pid = store.create_project("P1".into(), ".".into());
        let old_tid = store.active_thread_id.clone().unwrap();
        store.projects[0].threads.clear();
        store.active_thread_id = None;
        store.ensure_project_has_thread(&pid);
        let project = &store.projects[0];
        assert_eq!(project.threads.len(), 1);
        assert_ne!(project.threads[0].id, old_tid);
        assert_eq!(
            store.active_thread_id.as_deref(),
            Some(project.threads[0].id.as_str())
        );
    }

    #[test]
    fn thread_mut_targets_only_the_originating_project_and_thread() {
        let mut store = Store {
            active_tab: SidebarTab::Work,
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
            chats: Vec::new(),
            active_chat_id: None,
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
                chat_attachments: Vec::new(),
            });
        assert_eq!(store.projects[0].threads[0].messages.len(), 1);
        assert!(
            store.projects[0].threads[1].messages.is_empty(),
            "active/other thread untouched"
        );
        assert!(
            store.projects[1].threads[0].messages.is_empty(),
            "other project untouched"
        );
        // A deleted/stale origin is a harmless no-op rather than a redirect to
        // whichever thread happens to be active now.
        assert!(store.thread_mut("p1", "deleted").is_none());
    }

    #[test]
    fn chats_are_stored_independently_from_projects() {
        let mut store = Store::default();
        store.ensure_has_chat();
        assert_eq!(store.chats.len(), 1);
        assert_eq!(store.chats[0].title, "New chat");
        let cid = store.active_chat_id.clone().unwrap();

        // Calling create_chat("New chat") reuses the empty one.
        assert_eq!(store.create_chat("New chat".into()), cid);
        assert_eq!(store.chats.len(), 1);

        // Switching tabs preserves both work and chat selections.
        let pid = store.create_project("WorkProj".into(), ".".into());
        let tid = store.active_thread_id.clone().unwrap();
        store.active_tab = SidebarTab::Chat;
        assert_eq!(store.active_scope_id(), Some(CHAT_PROJECT_ID));
        assert_eq!(store.active_item_id(), Some(cid.as_str()));
        store.active_tab = SidebarTab::Work;
        assert_eq!(store.active_scope_id(), Some(pid.as_str()));
        assert_eq!(store.active_item_id(), Some(tid.as_str()));

        // Routing through CHAT_PROJECT_ID touches only the target chat.
        store
            .thread_mut(CHAT_PROJECT_ID, &cid)
            .unwrap()
            .messages
            .push(StoredMessage {
                role: "user".into(),
                content: "quick question".into(),
                reasoning: String::new(),
                attachments: Vec::new(),
                tool_events: Vec::new(),
                chat_attachments: Vec::new(),
            });
        assert!(store.projects[0].threads[0].messages.is_empty());
        assert_eq!(store.chats[0].messages.len(), 1);
        store.delete_chat(&cid);
        assert_eq!(store.chats.len(), 1);
        assert_ne!(store.chats[0].id, cid);
    }
}
