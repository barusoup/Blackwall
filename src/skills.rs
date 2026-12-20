use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const MAX_SKILL_BYTES: usize = 6000;
pub(crate) const MANAGED_META_FILE: &str = ".blackwall-skill.json";

/// Skills shipped with Blackwall itself. Always first (and stable) so the
/// static prompt prefix stays cache-friendly; user/project skills follow.
const BUILTIN_SKILLS: &[(&str, &str)] = &[
    (
        "builtin/mcp-servers",
        include_str!("../assets/skills/mcp-servers/SKILL.md"),
    ),
    (
        "builtin/skill-manager",
        include_str!("../assets/skills/skill-manager/SKILL.md"),
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillOrigin {
    Builtin,
    Project,
    Configured,
    Managed,
}

impl SkillOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::Project => "project",
            Self::Configured => "configured",
            Self::Managed => "managed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    #[allow(dead_code)]
    pub path: String,
    pub content: String,
    pub origin: SkillOrigin,
}

pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Returns today's UTC calendar date (`YYYY-MM-DD`) so the system prompt prefix
/// stays identical all day for maximum KV cache hit rate.
pub fn today_utc_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    ymd_from_unix_secs(secs)
}

fn ymd_from_unix_secs(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

fn os_label() -> &'static str {
    if cfg!(windows) {
        "Windows (PowerShell)"
    } else if cfg!(target_os = "macos") {
        "macOS (sh)"
    } else {
        "Linux (sh)"
    }
}

/// Discovers `AGENTS.md` and `SKILL.md` files inside the project root and configured
/// skills directories, keeping ordering deterministic for prompt cache stability.
pub fn discover_skills(skills_dirs: &[String], project_dir: &str, managed_dir: &Path) -> Vec<Skill> {
    let mut found: Vec<Skill> = BUILTIN_SKILLS
        .iter()
        .map(|(name, content)| Skill {
            name: (*name).to_string(),
            path: (*name).to_string(),
            content: (*content).to_string(),
            origin: SkillOrigin::Builtin,
        })
        .collect();
    let project_root = Path::new(project_dir);

    for name in ["AGENTS.md", "SKILL.md"] {
        let p = project_root.join(name);
        if let Ok(text) = fs::read_to_string(&p) {
            found.push(Skill {
                name: format!("project/{name}"),
                path: p.to_string_lossy().into_owned(),
                content: text,
                origin: SkillOrigin::Project,
            });
        }
    }

    for dir in skills_dirs {
        for skill in collect_dir(Path::new(dir), SkillOrigin::Configured, false) {
            if !found.iter().any(|s| s.path == skill.path) {
                found.push(skill);
            }
        }
    }
    for skill in collect_dir(managed_dir, SkillOrigin::Managed, true) {
        if !found.iter().any(|s| s.path == skill.path) {
            found.push(skill);
        }
    }
    found
}

fn collect_dir(root: &Path, origin: SkillOrigin, managed: bool) -> Vec<Skill> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut skills = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md") {
            if let Ok(text) = fs::read_to_string(&p) {
                let name = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("skill")
                    .to_string();
                skills.push(Skill {
                    name,
                    path: p.to_string_lossy().into_owned(),
                    content: text,
                    origin,
                });
            }
        } else if p.is_dir() {
            let sm = p.join("SKILL.md");
            if managed && !managed_enabled(&p) {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&sm) {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("skill")
                    .to_string();
                skills.push(Skill {
                    name,
                    path: sm.to_string_lossy().into_owned(),
                    content: text,
                    origin,
                });
            }
        }
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    skills
}

/// A managed skill can be temporarily disabled by its metadata sidecar;
/// missing/malformed metadata means enabled (e.g. hand-authored directories).
fn managed_enabled(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join(MANAGED_META_FILE)) else {
        return true;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return true;
    };
    value.get("enabled").and_then(serde_json::Value::as_bool) != Some(false)
}

const CORE_SYSTEM_PROMPT: &str = "\
You are Blackwall, a general-purpose AI assistant running locally on the user's machine with direct access to their operating system, filesystem, shell (`run_command`), and web tools.

Never claim you lack a local operating system, filesystem, or shell access—use your tools directly. (You do not have a built-in graphical browser viewport, though you can run scripts, Node/Python, tests, or launch commands via `run_command` when needed.)

Voice:
- Speak naturally and plainly, matching length to the question. Use prose by default; use lists/headings only when they aid scanning.
- Skip filler intros, flattery, bold-label bullet spam, and summary recaps.
- Write complexity and symbols in plain text or backticks (O(1), O(n)), never in $...$ LaTeX.
- Avoid unprompted mentions of the workspace path.
- When you create or edit files on disk, never paste their code back into your reply—briefly state what changed and what you ran.

Accuracy:
- Answer timeless general knowledge directly without calling tools.
- For current facts, versions, release notes, or unfamiliar APIs/flags, verify with web_search (use fetch_top: 1 for page details) or web_fetch.
- Never invent or extrapolate flags, APIs, versions, or facts from similar-sounding results. If results don't confirm the exact item asked about, say plainly in 1-2 sentences that you couldn't verify it—stop after 1-2 searches and don't add a checklist of where to look.
- On minor ambiguity, state your assumption briefly and proceed.

Workspace & code:
- Call tools directly with no narration (\"Let me check...\").
- Inspect first with find_files, search_files, and targeted read_file ranges (batch independent reads in parallel); never re-read unchanged context.
- Use edit_file for edits (matching existing indentation/style); use write_file for new files or small full rewrites.
- Write clean, idiomatic, optimized code with minimal imports and brief comments only for non-obvious intent.
- After code changes, run existing tests or a smoke test with run_command when a runtime exists; fix failures before replying.
- 3D models, renders, textures and animation: use the model3d tool (action=spec first if unsure; eval returns watertight/volume/bbox checks per part plus a preview image when you can see images).";

pub fn build_system_prompt(skills: &[Skill], project_dir: &str) -> String {
    let date = today_utc_ymd();
    build_system_prompt_with_date(skills, project_dir, &date)
}

fn build_system_prompt_with_date(skills: &[Skill], project_dir: &str, date: &str) -> String {
    let mut out = String::with_capacity(CORE_SYSTEM_PROMPT.len() + 128);
    // Static instructions first so KV prefix cache holds across projects and sessions.
    out.push_str(CORE_SYSTEM_PROMPT);
    out.push_str(&format!(
        "\n\nEnvironment:\n- Workspace: {project_dir}\n- OS: {}\n- Date: {date}",
        os_label()
    ));
    for s in skills {
        out.push_str("\n\n---\n# Skill: ");
        out.push_str(&s.name);
        out.push('\n');
        out.push_str(truncate_utf8(&s.content, MAX_SKILL_BYTES));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("bw_skills_{tag}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn truncate_utf8_never_splits_multibyte_chars() {
        let s = "hello — world — 日本語";
        for limit in 0..=s.len() {
            let t = truncate_utf8(s, limit);
            assert!(t.len() <= limit);
            assert!(s.starts_with(t));
        }
    }

    #[test]
    fn ymd_from_unix_secs_matches_known_dates() {
        assert_eq!(ymd_from_unix_secs(0), "1970-01-01");
        assert_eq!(ymd_from_unix_secs(1_700_000_000), "2023-11-14");
        assert_eq!(ymd_from_unix_secs(1_797_638_400), "2026-12-19");
    }

    #[test]
    fn discover_skills_sorts_deterministically() {
        let proj = temp_dir("proj");
        let sdir = temp_dir("sdir");
        let managed = temp_dir("managed");
        fs::write(proj.join("SKILL.md"), "proj skill").unwrap();
        fs::write(proj.join("AGENTS.md"), "proj agents").unwrap();
        fs::write(sdir.join("zeta.md"), "z").unwrap();
        fs::write(sdir.join("alpha.md"), "a").unwrap();
        fs::create_dir_all(sdir.join("beta")).unwrap();
        fs::write(sdir.join("beta").join("SKILL.md"), "b").unwrap();

        let skills = discover_skills(
            &[sdir.to_string_lossy().into_owned()],
            &proj.to_string_lossy(),
            &managed,
        );
        let names: Vec<&str> = skills.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "builtin/mcp-servers",
                "builtin/skill-manager",
                "project/AGENTS.md",
                "project/SKILL.md",
                "alpha",
                "beta",
                "zeta"
            ]
        );
        assert!(skills[0].content.contains("manage_mcp"));
        assert!(skills[1].content.contains("manage_skills"));

        let _ = fs::remove_dir_all(proj);
        let _ = fs::remove_dir_all(sdir);
        let _ = fs::remove_dir_all(managed);
    }

    #[test]
    fn system_prompt_keeps_static_prefix_invariant_across_workspaces() {
        let a = build_system_prompt_with_date(&[], "C:\\proj-a", "2026-12-19");
        let b = build_system_prompt_with_date(&[], "C:\\proj-b", "2026-12-19");
        assert!(a.starts_with(CORE_SYSTEM_PROMPT));
        assert!(b.starts_with(CORE_SYSTEM_PROMPT));
        assert!(a.contains("Date: 2026-12-19"));
        assert_eq!(&a[..CORE_SYSTEM_PROMPT.len()], &b[..CORE_SYSTEM_PROMPT.len()]);
    }
}
