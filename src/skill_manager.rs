//! Agent-managed skills: persistent Markdown documents under Blackwall's own
//! `skills/` directory, managed live through the `manage_skills` tool.
//!
//! The filesystem is the source of truth. Every model step rediscovers skills
//! from the managed directory (plus built-ins, the project, and user-configured
//! directories), so additions, edits, removals, and external file changes are
//! picked up without restarting the app.

use crate::config::data_dir;
use crate::skills::{MANAGED_META_FILE, Skill, SkillOrigin, discover_skills, truncate_utf8};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_MANAGED_SKILL_BYTES: usize = 128 * 1024;
const MAX_FETCH_BYTES: u64 = (MAX_MANAGED_SKILL_BYTES + 1) as u64;
const MAX_GET_BYTES: usize = 48_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

fn default_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManagedMeta {
    #[serde(default = "default_enabled")]
    enabled: bool,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    added_at: Option<u64>,
    #[serde(default)]
    updated_at: Option<u64>,
}

impl Default for ManagedMeta {
    fn default() -> Self {
        Self {
            enabled: true,
            source: None,
            added_at: None,
            updated_at: None,
        }
    }
}

struct ManagedEntry {
    name: String,
    dir: PathBuf,
    content: String,
    meta: ManagedMeta,
}

#[derive(Clone)]
pub struct SkillsManager {
    root: PathBuf,
    skills_dirs: Vec<String>,
    project_dir: String,
}

impl SkillsManager {
    pub fn new(skills_dirs: Vec<String>, project_dir: String) -> Self {
        Self {
            root: data_dir().join("skills"),
            skills_dirs,
            project_dir,
        }
    }

    #[cfg(test)]
    pub fn with_root(root: PathBuf, skills_dirs: Vec<String>, project_dir: String) -> Self {
        Self {
            root,
            skills_dirs,
            project_dir,
        }
    }

    /// Active skills exactly as the harness sees them for the next model step.
    pub fn active(&self) -> Vec<Skill> {
        discover_skills(&self.skills_dirs, &self.project_dir, &self.root)
    }

    fn scan_managed(&self) -> Vec<ManagedEntry> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let Ok(content) = fs::read_to_string(dir.join("SKILL.md")) else {
                continue;
            };
            let Some(name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
                continue;
            };
            out.push(ManagedEntry {
                name,
                meta: read_meta(&dir),
                dir,
                content,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    fn managed_entry(&self, name: &str) -> Result<ManagedEntry, String> {
        let entry = self
            .scan_managed()
            .into_iter()
            .find(|e| e.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                format!(
                    "managed skill not found: `{name}` (only skills you own, with origin=managed, can be changed; built-in/project/configured skills are read-only)"
                )
            })?;
        Ok(entry)
    }

    fn list_value(&self, action: &str) -> Value {
        let active = self.active();
        let mut seen_paths: HashSet<String> = HashSet::new();
        let mut skills: Vec<Value> = Vec::new();
        for skill in &active {
            seen_paths.insert(skill.path.clone());
            let meta = if skill.origin == SkillOrigin::Managed {
                Path::new(&skill.path).parent().map(read_meta)
            } else {
                None
            };
            skills.push(active_json(skill, meta.as_ref()));
        }
        // Disabled managed skills are intentionally absent from the prompt but
        // still listed so the agent knows they exist and can re-enable them.
        for entry in self.scan_managed() {
            if entry.meta.enabled {
                continue;
            }
            let path = entry.dir.join("SKILL.md").to_string_lossy().into_owned();
            if seen_paths.contains(&path) {
                continue;
            }
            skills.push(managed_json(
                &entry.name,
                &entry.dir,
                &entry.content,
                &entry.meta,
            ));
        }
        json!({
            "ok": true,
            "action": action,
            "managed_dir": self.root.to_string_lossy(),
            "count": skills.len(),
            "skills": skills,
        })
    }

    fn action_response(&self, action: &str, name: &str) -> Result<String, String> {
        let entry = self.managed_entry(name)?;
        let skill = managed_json(&entry.name, &entry.dir, &entry.content, &entry.meta);
        let value = json!({ "ok": true, "action": action, "skill": skill });
        serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
    }

    /// Built-in agent-facing manager behind the `manage_skills` tool.
    pub fn manage(&self, input: &Value) -> Result<String, String> {
        let action = input
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list")
            .trim()
            .to_ascii_lowercase();
        match action.as_str() {
            "list" | "status" => {
                serde_json::to_string_pretty(&self.list_value(&action)).map_err(|e| e.to_string())
            }
            "reload" | "refresh" => {
                serde_json::to_string_pretty(&self.list_value("reload")).map_err(|e| e.to_string())
            }
            "get" | "read" | "show" => {
                let name = required_string(input, "name")?;
                let skill = self
                    .active()
                    .into_iter()
                    .find(|s| s.name.eq_ignore_ascii_case(&name))
                    .or_else(|| {
                        self.scan_managed()
                            .into_iter()
                            .find(|e| e.name.eq_ignore_ascii_case(&name))
                            .map(|e| Skill {
                                name: e.name,
                                path: e.dir.join("SKILL.md").to_string_lossy().into_owned(),
                                content: e.content,
                                origin: SkillOrigin::Managed,
                            })
                    })
                    .ok_or_else(|| format!("skill not found: `{name}`"))?;
                let content = truncate_utf8(&skill.content, MAX_GET_BYTES);
                let value = json!({
                    "ok": true,
                    "action": "get",
                    "skill": {
                        "name": skill.name,
                        "origin": skill.origin.as_str(),
                        "path": skill.path,
                        "managed": skill.origin == SkillOrigin::Managed,
                        "bytes": skill.content.len(),
                    },
                    "content": content,
                    "content_truncated": skill.content.len() > content.len(),
                    "hint": if skill.content.len() > content.len() {
                        Some("Content was capped for this reply; use read_file on `path` for the rest.")
                    } else {
                        None
                    },
                });
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
            }
            "add" | "install" => {
                let explicit_name = optional_string(input, "name")?;
                if let Some(n) = &explicit_name {
                    validate_name(n)?;
                }
                let (content, fetched_source) = content_from_input(input)?;
                let front = parse_frontmatter(&content);
                let name = match explicit_name {
                    Some(name) => name,
                    None => front
                        .name
                        .filter(|n| validate_name(n).is_ok())
                        .or_else(|| input.get("url").and_then(Value::as_str).and_then(name_from_url))
                        .ok_or("add needs a `name` (letters/digits/_/-/., 1-64 chars); it could not be derived from the content or URL")?,
                };
                validate_name(&name)?;
                if self.root.join(&name).exists() {
                    return Err(format!(
                        "managed skill `{name}` already exists; use action=update to change it"
                    ));
                }
                if let Some(clash) = self
                    .active()
                    .into_iter()
                    .find(|s| s.name.eq_ignore_ascii_case(&name))
                {
                    return Err(format!(
                        "skill name `{name}` is already used by {} ({}); choose another name",
                        clash.origin.as_str(),
                        clash.path
                    ));
                }
                let enabled = optional_enabled(input)?.unwrap_or(true);
                let source = optional_string(input, "source")?.or(fetched_source);
                let now = now_unix();
                let meta = ManagedMeta {
                    enabled,
                    source,
                    added_at: Some(now),
                    updated_at: Some(now),
                };
                let dir = self.root.join(&name);
                fs::create_dir_all(&dir).map_err(|e| format!("create skill directory: {e}"))?;
                if let Err(err) = atomic_write(&dir.join("SKILL.md"), &content)
                    .and_then(|_| write_meta(&dir, &meta))
                {
                    let _ = fs::remove_dir_all(&dir);
                    return Err(err);
                }
                self.action_response("add", &name)
            }
            "update" => {
                let name = required_string(input, "name")?;
                let entry = self.managed_entry(&name)?;
                let content_input = optional_string(input, "content")?;
                let url_input = optional_string(input, "url")?;
                if content_input.is_some() && url_input.is_some() {
                    return Err("provide either `content` or `url` (not both)".into());
                }
                let (new_content, fetched_source) = if let Some(content) = content_input {
                    (Some(normalize_content(&content)?), None)
                } else if let Some(url) = url_input {
                    let (content, source) = fetch_skill(&url)?;
                    (Some(content), Some(source))
                } else {
                    (None, None)
                };
                let explicit_source = optional_string(input, "source")?;
                let enabled = optional_enabled(input)?;
                let mut meta = entry.meta.clone();
                if let Some(content) = new_content {
                    atomic_write(&entry.dir.join("SKILL.md"), &content)?;
                }
                if let Some(source) = explicit_source.or(fetched_source) {
                    meta.source = Some(source);
                }
                if let Some(enabled) = enabled {
                    meta.enabled = enabled;
                }
                meta.updated_at = Some(now_unix());
                write_meta(&entry.dir, &meta)?;
                self.action_response("update", &entry.name)
            }
            "enable" | "disable" => {
                let name = required_string(input, "name")?;
                let entry = self.managed_entry(&name)?;
                let mut meta = entry.meta.clone();
                meta.enabled = action == "enable";
                meta.updated_at = Some(now_unix());
                write_meta(&entry.dir, &meta)?;
                self.action_response(&action, &entry.name)
            }
            "remove" | "uninstall" | "delete" => {
                let name = required_string(input, "name")?;
                let entry = self.managed_entry(&name)?;
                fs::remove_dir_all(&entry.dir)
                    .map_err(|e| format!("remove managed skill `{}`: {e}", entry.name))?;
                let value = json!({
                    "ok": true,
                    "action": "remove",
                    "removed": entry.name,
                    "remaining_managed": self.scan_managed().into_iter().map(|e| e.name).collect::<Vec<_>>(),
                });
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown manage_skills action `{other}`; use list, get, add, update, remove, enable, disable, or reload"
            )),
        }
    }
}

fn validate_name(name: &str) -> Result<(), String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || trimmed.starts_with('.')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(format!(
            "invalid skill name `{name}`: use 1-64 ASCII letters, digits, `_`, `-`, or `.` (must start with a letter or digit)"
        ));
    }
    Ok(())
}

fn required_string(input: &Value, key: &str) -> Result<String, String> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing required `{key}`"))
}

fn optional_string(input: &Value, key: &str) -> Result<Option<String>, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

fn optional_enabled(input: &Value) -> Result<Option<bool>, String> {
    match input.get("enabled") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err("`enabled` must be a boolean".into()),
    }
}

fn content_from_input(input: &Value) -> Result<(String, Option<String>), String> {
    let content = optional_string(input, "content")?;
    let url = optional_string(input, "url")?;
    match (content, url) {
        (Some(_), Some(_)) => Err("provide either `content` or `url` (not both)".into()),
        (Some(content), None) => Ok((normalize_content(&content)?, None)),
        (None, Some(url)) => fetch_skill(&url).map(|(content, source)| (content, Some(source))),
        (None, None) => {
            Err("add requires `content` (Markdown) or `url` (raw/GitHub SKILL.md)".into())
        }
    }
}

fn normalize_content(raw: &str) -> Result<String, String> {
    let text = raw
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    if text.trim().is_empty() {
        return Err("skill content is empty".into());
    }
    if text.contains('\0') {
        return Err("skill content contains NUL bytes; expected Markdown text".into());
    }
    if text.len() > MAX_MANAGED_SKILL_BYTES {
        return Err(format!(
            "skill content is {} bytes; the managed-skill limit is {MAX_MANAGED_SKILL_BYTES} bytes. Condense it or split reference material into separate files.",
            text.len()
        ));
    }
    Ok(if text.ends_with('\n') {
        text
    } else {
        format!("{text}\n")
    })
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_meta(dir: &Path) -> ManagedMeta {
    fs::read_to_string(dir.join(MANAGED_META_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<ManagedMeta>(&text).ok())
        .unwrap_or_default()
}

fn write_meta(dir: &Path, meta: &ManagedMeta) -> Result<(), String> {
    let text =
        serde_json::to_string_pretty(meta).map_err(|e| format!("serialize skill metadata: {e}"))?;
    atomic_write(&dir.join(MANAGED_META_FILE), &text)
}

fn atomic_write(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create directory: {e}"))?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, content).map_err(|e| format!("write {}: {e}", path.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("commit {}: {e}", path.display()))
}

#[derive(Debug, Default)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
}

/// Lightweight YAML frontmatter reader for the two fields skills use for
/// display. It intentionally does not try to be a full YAML parser.
fn parse_frontmatter(content: &str) -> Frontmatter {
    let mut out = Frontmatter::default();
    let content = content.trim_start_matches('\u{feff}');
    let mut lines = content.lines();
    if lines.next().map(str::trim) != Some("---") {
        return out;
    }
    for line in lines {
        let trimmed = line.trim();
        if trimmed == "---" || trimmed == "..." {
            break;
        }
        let Some((key, value)) = trimmed.split_once(':') else {
            continue;
        };
        let value = value.trim();
        let unquoted = if (value.starts_with('"') && value.ends_with('"') && value.len() >= 2)
            || (value.starts_with('\'') && value.ends_with('\'') && value.len() >= 2)
        {
            &value[1..value.len() - 1]
        } else {
            value
        };
        if unquoted.is_empty() || matches!(unquoted, ">" | "|" | ">-" | "|-") {
            continue;
        }
        match key.trim() {
            "name" => out.name = Some(unquoted.to_string()),
            "description" => out.description = Some(unquoted.to_string()),
            _ => {}
        }
    }
    out
}

fn active_json(skill: &Skill, meta: Option<&ManagedMeta>) -> Value {
    let front = parse_frontmatter(&skill.content);
    let managed = skill.origin == SkillOrigin::Managed;
    // Prompt injection is progressive: AGENTS.md is always active in full;
    // every other skill contributes only its catalog line (name + summary).
    // The body is loaded on demand through `action: "get"` instead of being
    // resent on every model step.
    let injected_bytes = if skill.name == "project/AGENTS.md" {
        skill.content.len().min(crate::skills::MAX_SKILL_BYTES)
    } else {
        skill.name.len() + crate::skills::skill_description(skill).len() + 24
    };
    json!({
        "name": skill.name,
        "origin": skill.origin.as_str(),
        "managed": managed,
        "read_only": !managed,
        "enabled": true,
        "loaded": true,
        "path": skill.path,
        "bytes": skill.content.len(),
        "injected_bytes": injected_bytes,
        "prompt_truncated": false,
        "description": front.description.or(front.name),
        "source": meta.and_then(|m| m.source.clone()),
    })
}

fn managed_json(name: &str, dir: &Path, content: &str, meta: &ManagedMeta) -> Value {
    let front = parse_frontmatter(content);
    let injected_bytes = if meta.enabled {
        name.len() + crate::skills::skill_description(&Skill {
            name: name.to_string(),
            path: dir.join("SKILL.md").to_string_lossy().into_owned(),
            content: content.to_string(),
            origin: SkillOrigin::Managed,
        }).len() + 24
    } else {
        0
    };
    json!({
        "name": name,
        "origin": "managed",
        "managed": true,
        "read_only": false,
        "enabled": meta.enabled,
        "loaded": meta.enabled,
        "path": dir.join("SKILL.md").to_string_lossy(),
        "bytes": content.len(),
        "injected_bytes": injected_bytes,
        // Bodies load on demand and are capped at MAX_GET_BYTES there; a long
        // body remains usable via get/file reads, so the prompt is not truncated.
        "prompt_truncated": false,
        "description": front.description.or(front.name),
        "source": meta.source,
        "added_at": meta.added_at,
        "updated_at": meta.updated_at,
    })
}

fn name_from_url(url: &str) -> Option<String> {
    let clean = url
        .split(['?', '#'])
        .next()
        .unwrap_or(url)
        .trim_end_matches('/');
    let last = clean.rsplit('/').next()?;
    let candidate = if last.eq_ignore_ascii_case("SKILL.md") {
        clean.rsplit('/').nth(1)?
    } else {
        last.strip_suffix(".md").unwrap_or(last)
    };
    let candidate = candidate.trim();
    validate_name(candidate).ok()?;
    Some(candidate.to_string())
}

/// Convert a GitHub web page URL for a file into its raw download URL.
pub fn normalize_github_url(url: &str) -> String {
    let trimmed = url.trim();
    let clean = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
    if let Some(rest) = clean.strip_prefix("https://github.com/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() >= 5 && matches!(parts[2], "blob" | "raw") {
            return format!(
                "https://raw.githubusercontent.com/{}/{}/{}/{}",
                parts[0],
                parts[1],
                parts[3],
                parts[4..].join("/")
            );
        }
    }
    trimmed.to_string()
}

fn fetch_skill(url: &str) -> Result<(String, String), String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("https://") && !trimmed.starts_with("http://") {
        return Err("`url` must be an http(s) URL to a SKILL.md file".into());
    }
    let raw_url = normalize_github_url(trimmed);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(REQUEST_TIMEOUT)
        .build();
    let resp = agent
        .get(&raw_url)
        .set("User-Agent", "Blackwall")
        .set("Accept", "text/plain, text/markdown, */*")
        .call()
        .map_err(|e| format!("fetch {raw_url}: {e}"))?;
    let mut bytes = Vec::new();
    resp.into_reader()
        .take(MAX_FETCH_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {raw_url}: {e}"))?;
    if bytes.len() as u64 >= MAX_FETCH_BYTES {
        return Err(format!(
            "{raw_url} is larger than the managed-skill limit of {MAX_MANAGED_SKILL_BYTES} bytes"
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("{raw_url} did not return UTF-8 Markdown text"))?;
    let probe = text.trim_start().to_ascii_lowercase();
    if probe.starts_with("<!doctype html") || probe.starts_with("<html") {
        return Err(format!(
            "{raw_url} returned an HTML page, not raw Markdown. Use the raw.githubusercontent.com URL or the GitHub blob URL for SKILL.md."
        ));
    }
    let content = normalize_content(&text)?;
    Ok((content, trimmed.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bw_skill_mgr_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn url_normalization_and_frontmatter() {
        assert_eq!(
            normalize_github_url("https://github.com/acme/skills/blob/main/rust/SKILL.md?plain=1"),
            "https://raw.githubusercontent.com/acme/skills/main/rust/SKILL.md"
        );
        assert_eq!(
            normalize_github_url(
                "https://raw.githubusercontent.com/acme/skills/main/rust/SKILL.md"
            ),
            "https://raw.githubusercontent.com/acme/skills/main/rust/SKILL.md"
        );
        assert_eq!(
            name_from_url("https://x/y/rust-review/SKILL.md").as_deref(),
            Some("rust-review")
        );
        assert_eq!(
            name_from_url("https://x/y/notes.md").as_deref(),
            Some("notes")
        );
        let front = parse_frontmatter(
            "---\nname: rust-review\ndescription: \"Review Rust safely\"\n---\n# Body",
        );
        assert_eq!(front.name.as_deref(), Some("rust-review"));
        assert_eq!(front.description.as_deref(), Some("Review Rust safely"));
        assert!(validate_name("rust-review").is_ok());
        assert!(validate_name("../escape").is_err());
        assert!(validate_name(".hidden").is_err());
        assert!(validate_name("has space").is_err());
    }

    #[test]
    fn managed_skills_crud_toggle_and_live_discovery() {
        let root = temp_dir("managed");
        let proj = temp_dir("proj");
        let manager = SkillsManager::with_root(
            root.clone(),
            Vec::new(),
            proj.to_string_lossy().into_owned(),
        );

        let content = "---\nname: rust-review\ndescription: Review Rust changes for correctness.\n---\n# Rust review\nInspect unsafe blocks.";
        let added = parsed(
            &manager
                .manage(&json!({
                    "action": "add",
                    "name": "rust-review",
                    "content": content,
                    "source": "https://github.com/example/skills/blob/main/rust/SKILL.md"
                }))
                .unwrap(),
        );
        assert_eq!(added["skill"]["origin"], "managed");
        assert_eq!(added["skill"]["loaded"], true);
        assert_eq!(added["skill"]["enabled"], true);
        assert_eq!(
            added["skill"]["description"],
            "Review Rust changes for correctness."
        );
        assert_eq!(added["skill"]["prompt_truncated"], false);
        assert!(
            added["skill"]["source"]
                .as_str()
                .unwrap()
                .contains("github.com/example")
        );

        // The harness sees it immediately after the write, with no restart.
        let found = manager.active();
        assert!(
            found
                .iter()
                .any(|s| s.name == "rust-review" && s.content.contains("unsafe blocks"))
        );
        let listed = parsed(&manager.manage(&json!({"action": "list"})).unwrap());
        assert!(
            listed["skills"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["name"] == "builtin/skill-manager")
        );
        assert!(
            listed["skills"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["name"] == "rust-review" && s["loaded"] == true)
        );
        // Duplicate names are rejected.
        assert!(
            manager
                .manage(&json!({"action":"add","name":"rust-review","content":"x"}))
                .is_err()
        );

        let got = parsed(
            &manager
                .manage(&json!({"action":"get","name":"rust-review"}))
                .unwrap(),
        );
        assert!(
            got["content"]
                .as_str()
                .unwrap()
                .contains("Inspect unsafe blocks")
        );

        let updated = parsed(
            &manager
                .manage(&json!({"action":"update","name":"rust-review","content":"---\nname: rust-review\ndescription: Updated.\n---\n# v2\nNew body."}))
                .unwrap(),
        );
        assert_eq!(updated["skill"]["description"], "Updated.");
        assert!(
            updated["skill"]["source"]
                .as_str()
                .unwrap()
                .contains("github.com/example")
        );
        assert!(
            manager
                .active()
                .iter()
                .any(|s| s.name == "rust-review" && s.content.contains("New body"))
        );

        let disabled = parsed(
            &manager
                .manage(&json!({"action":"disable","name":"rust-review"}))
                .unwrap(),
        );
        assert_eq!(disabled["skill"]["enabled"], false);
        assert_eq!(disabled["skill"]["loaded"], false);
        assert!(!manager.active().iter().any(|s| s.name == "rust-review"));
        let listed = parsed(&manager.manage(&json!({"action":"list"})).unwrap());
        assert!(
            listed["skills"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["name"] == "rust-review" && s["loaded"] == false)
        );

        let enabled = parsed(
            &manager
                .manage(&json!({"action":"enable","name":"rust-review"}))
                .unwrap(),
        );
        assert_eq!(enabled["skill"]["loaded"], true);
        assert!(manager.active().iter().any(|s| s.name == "rust-review"));

        // External edits on disk are picked up by the next discovery.
        fs::write(
            root.join("rust-review").join("SKILL.md"),
            "# Edited outside\nExternal change.",
        )
        .unwrap();
        assert!(
            manager
                .active()
                .iter()
                .any(|s| s.name == "rust-review" && s.content.contains("External change"))
        );
        assert_eq!(
            parsed(&manager.manage(&json!({"action":"reload"})).unwrap())["action"],
            "reload"
        );

        let removed = parsed(
            &manager
                .manage(&json!({"action":"remove","name":"rust-review"}))
                .unwrap(),
        );
        assert_eq!(removed["removed"], "rust-review");
        assert!(!root.join("rust-review").exists());
        assert!(!manager.active().iter().any(|s| s.name == "rust-review"));
        assert!(
            manager
                .manage(&json!({"action":"remove","name":"builtin/skill-manager"}))
                .is_err()
        );
        assert!(
            manager
                .manage(
                    &json!({"action":"update","name":"builtin/skill-manager","content":"hijack"})
                )
                .is_err()
        );
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&proj);
    }

    #[test]
    fn oversized_skill_is_stored_for_on_demand_loading() {
        let root = temp_dir("large");
        let manager = SkillsManager::with_root(
            root.clone(),
            Vec::new(),
            root.join("project").to_string_lossy().into_owned(),
        );
        let content = format!("# Large\n{}", "x".repeat(crate::skills::MAX_SKILL_BYTES));
        let added = parsed(
            &manager
                .manage(&json!({"action":"add","name":"large","content":content}))
                .unwrap(),
        );
        assert_eq!(added["skill"]["loaded"], true);
        // Only the catalog line enters the prompt; the body is fetched on
        // demand with action=get, so adding a long skill does not inflate
        // every subsequent request.
        assert_eq!(added["skill"]["prompt_truncated"], false);
        assert!(
            added["skill"]["injected_bytes"].as_u64().unwrap()
                < crate::skills::MAX_SKILL_BYTES as u64
        );
        let active = manager.active();
        let large = active.iter().find(|s| s.name == "large").unwrap();
        assert!(large.content.len() > crate::skills::MAX_SKILL_BYTES);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore]
    fn live_fetch_skill_from_github_raw() {
        let root = temp_dir("github");
        let manager = SkillsManager::with_root(
            root.clone(),
            Vec::new(),
            root.join("project").to_string_lossy().into_owned(),
        );
        let url = "https://raw.githubusercontent.com/barusoup/Blackwall/main/assets/skills/mcp-servers/SKILL.md";
        let added = parsed(&manager.manage(&json!({"action":"add","url":url})).unwrap());
        assert_eq!(added["skill"]["name"], "mcp-servers");
        assert_eq!(added["skill"]["loaded"], true);
        assert!(added["skill"]["bytes"].as_u64().unwrap() > 3000);
        assert_eq!(added["skill"]["source"], url);
        assert!(
            manager
                .active()
                .iter()
                .any(|s| s.name == "mcp-servers" && s.content.contains("manage_mcp"))
        );
        let _ = fs::remove_dir_all(&root);
    }
}
