//! Blackwall's own MCP servers: persistent stdio clients plus a live registry.
//!
//! Servers are declared in `config.json` under `mcp_servers`, but the running
//! processes are managed as independent modules. Any change — from the agent's
//! `manage_mcp` tool or an external edit to `config.json` — reconciles the
//! registry in place: removed/disabled modules are killed, new/changed modules
//! are spawned and queried, and untouched modules keep running. The harness
//! reads tool definitions from the registry on every model step, so a server
//! added mid-turn is callable on the very next step without an app restart.

use crate::config::{AppConfig, McpServerConfig, config_path};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const MCP_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(60);
const MCP_TOOL_TIMEOUT: Duration = Duration::from_secs(600);
const CONFIG_POLL_INTERVAL: Duration = Duration::from_millis(750);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug, Clone)]
pub struct McpTool {
    pub server_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

pub struct McpClient {
    pub name: String,
    child: Child,
    stdin: ChildStdin,
    incoming: Receiver<String>,
    next_id: u64,
}

impl McpClient {
    pub fn spawn(cfg: &McpServerConfig) -> Result<Self, String> {
        let mut command = Command::new(&cfg.command);
        command
            .args(&cfg.args)
            .envs(&cfg.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("spawn mcp {}: {e}", cfg.name))?;
        let stdin = child.stdin.take().ok_or("mcp missing stdin")?;
        let stdout = child.stdout.take().ok_or("mcp missing stdout")?;
        let (tx, incoming) = mpsc::channel::<String>();
        std::thread::Builder::new()
            .name(format!("mcp-{}", cfg.name))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if tx.send(std::mem::take(&mut line)).is_err() {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("start mcp reader {}: {e}", cfg.name))?;
        let mut client = Self {
            name: cfg.name.clone(),
            child,
            stdin,
            incoming,
            next_id: 1,
        };
        client.call_with_timeout(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "blackwall", "version": env!("CARGO_PKG_VERSION") }
            }),
            MCP_HANDSHAKE_TIMEOUT,
        )?;
        client.notify("notifications/initialized", json!({}));
        Ok(client)
    }

    fn notify(&mut self, method: &str, params: Value) {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let _ = writeln!(self.stdin, "{msg}");
        let _ = self.stdin.flush();
    }

    fn call_with_timeout(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        writeln!(self.stdin, "{msg}").map_err(|e| format!("mcp write: {e}"))?;
        self.stdin.flush().map_err(|e| format!("mcp flush: {e}"))?;

        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return Err(format!("mcp {} timed out during {method}", self.name));
            }
            match self.incoming.recv_timeout(remaining) {
                Ok(line) => {
                    let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
                        continue;
                    };
                    if v.get("id").and_then(Value::as_u64) != Some(id) {
                        continue;
                    }
                    if let Some(err) = v.get("error") {
                        return Err(format!("mcp error: {err}"));
                    }
                    return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!("mcp {} timed out during {method}", self.name));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("mcp {} closed stdout", self.name));
                }
            }
        }
    }

    pub fn list_tools(&mut self) -> Result<Vec<McpTool>, String> {
        let res = self.call_with_timeout("tools/list", json!({}), MCP_HANDSHAKE_TIMEOUT)?;
        let mut out = Vec::new();
        if let Some(arr) = res.get("tools").and_then(Value::as_array) {
            for t in arr {
                let name = t
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                let description = t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input_schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                out.push(McpTool {
                    server_name: self.name.clone(),
                    name,
                    description,
                    input_schema,
                });
            }
        }
        Ok(out)
    }

    pub fn call_tool(&mut self, tool: &str, args: Value) -> Result<String, String> {
        let res = self.call_with_timeout(
            "tools/call",
            json!({ "name": tool, "arguments": args }),
            MCP_TOOL_TIMEOUT,
        )?;
        Ok(res.to_string())
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        // Batch wrappers (npx.cmd, uvx.cmd) run the real server as a child, so
        // stop the whole tree when a module is disabled, replaced, or removed.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let pid = self.child.id().to_string();
            let mut kill_tree = Command::new("taskkill");
            kill_tree
                .args(["/PID", &pid, "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(0x0800_0000);
            let _ = kill_tree.status();
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Live module registry
// ---------------------------------------------------------------------------

struct ManagerInner {
    desired: Mutex<Vec<McpServerConfig>>,
    modules: Mutex<HashMap<String, Arc<McpModule>>>,
    /// Serializes config edits, disk syncs, and reconciles.
    op_lock: Mutex<()>,
    last_disk_text: Mutex<Option<String>>,
    config_path: Option<PathBuf>,
}

pub struct McpManager {
    inner: Arc<ManagerInner>,
}

struct McpModule {
    cfg: McpServerConfig,
    state: Mutex<ModuleState>,
}

struct ModuleState {
    client: Option<McpClient>,
    tools: Vec<McpTool>,
    error: Option<String>,
    starting: bool,
}

impl McpModule {
    fn new(cfg: McpServerConfig) -> Self {
        Self {
            cfg,
            state: Mutex::new(ModuleState {
                client: None,
                tools: Vec::new(),
                error: None,
                starting: true,
            }),
        }
    }

    fn start(&self) {
        let mut state = lock(&self.state);
        state.starting = false;
        state.client = None;
        state.tools.clear();
        state.error = None;
        if !self.cfg.enabled {
            return;
        }
        match McpClient::spawn(&self.cfg) {
            Ok(mut client) => match client.list_tools() {
                Ok(tools) => {
                    state.tools = tools;
                    state.client = Some(client);
                }
                Err(err) => state.error = Some(err),
            },
            Err(err) => state.error = Some(err),
        }
    }
}

impl McpManager {
    /// Production manager backed by `%APPDATA%\Blackwall\config.json`.
    pub fn new(servers: Vec<McpServerConfig>) -> Self {
        Self::build(servers, Some(config_path()))
    }

    fn build(servers: Vec<McpServerConfig>, config_path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(ManagerInner {
                desired: Mutex::new(servers),
                modules: Mutex::new(HashMap::new()),
                op_lock: Mutex::new(()),
                last_disk_text: Mutex::new(None),
                config_path,
            }),
        }
    }

    #[cfg(test)]
    pub fn in_memory(servers: Vec<McpServerConfig>) -> Self {
        let manager = Self::build(servers.clone(), None);
        manager.reconcile_locked(servers, None);
        manager
    }

    /// Watch `config.json` for external edits and reconcile live. The thread
    /// holds only a weak reference and exits with the manager.
    pub fn spawn_config_watcher(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(CONFIG_POLL_INTERVAL);
                let Some(manager) = weak.upgrade() else {
                    break;
                };
                manager.sync_from_disk();
            }
        });
    }

    pub fn servers(&self) -> Vec<McpServerConfig> {
        lock(&self.inner.desired).clone()
    }

    /// Pull the latest `mcp_servers` list from disk and apply differences.
    pub fn sync_from_disk(&self) {
        let _op = lock(&self.inner.op_lock);
        self.sync_disk_locked();
    }

    fn sync_disk_locked(&self) -> bool {
        let Some(path) = self.inner.config_path.as_deref() else {
            return false;
        };
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                if err.kind() == std::io::ErrorKind::NotFound
                    && lock(&self.inner.last_disk_text).take().is_some()
                {
                    self.reconcile_locked(Vec::new(), None);
                }
                return false;
            }
        };
        {
            let mut last = lock(&self.inner.last_disk_text);
            if last.as_deref() == Some(text.as_str()) {
                return false;
            }
            *last = Some(text.clone());
        }
        match serde_json::from_str::<AppConfig>(&text) {
            Ok(app) => {
                self.reconcile_locked(app.mcp_servers, None);
                true
            }
            Err(_) => false,
        }
    }

    /// Reconcile desired configs against running modules. Caller holds
    /// `op_lock`. `force`: `None` = only changed modules; `Some(empty)` = all;
    /// `Some(names)` = just those names.
    fn reconcile_locked(&self, configs: Vec<McpServerConfig>, force: Option<&HashSet<String>>) {
        {
            let mut desired = lock(&self.inner.desired);
            if *desired != configs {
                *desired = configs.clone();
            }
        }

        let mut to_start = Vec::new();
        {
            let mut modules = lock(&self.inner.modules);
            let wanted: HashSet<&str> = configs.iter().map(|c| c.name.as_str()).collect();
            modules.retain(|name, _| wanted.contains(name.as_str()));
            for cfg in configs {
                let replace = match modules.get(&cfg.name) {
                    None => true,
                    Some(existing) => {
                        existing.cfg != cfg
                            || force
                                .is_some_and(|names| names.is_empty() || names.contains(&cfg.name))
                    }
                };
                if replace {
                    let module = Arc::new(McpModule::new(cfg.clone()));
                    modules.insert(cfg.name.clone(), module.clone());
                    to_start.push(module);
                }
            }
        }
        // Spawn outside the modules lock so status/tool lookups stay cheap.
        for module in to_start {
            module.start();
        }
    }

    /// Edit the on-disk full config under the manager lock, then reconcile.
    fn edit_servers<T>(
        &self,
        edit: impl FnOnce(&mut Vec<McpServerConfig>) -> Result<T, String>,
    ) -> Result<T, String> {
        let _op = lock(&self.inner.op_lock);
        let path = self
            .inner
            .config_path
            .as_ref()
            .ok_or("mcp manager has no config path")?
            .clone();
        let _config_guard = crate::config::lock_config_file();
        let mut app = match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<AppConfig>(&text)
                .map_err(|e| format!("parse {}: {e}", path.display()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => AppConfig::default(),
            Err(err) => return Err(format!("read {}: {err}", path.display())),
        };
        let result = edit(&mut app.mcp_servers)?;
        let text = app.write_locked(&path)?;
        // Publish the new desired list before releasing the config lock so a
        // concurrent UI save can never write back an older MCP list.
        *lock(&self.inner.desired) = app.mcp_servers.clone();
        drop(_config_guard);
        *lock(&self.inner.last_disk_text) = Some(text);
        self.reconcile_locked(app.mcp_servers, None);
        Ok(result)
    }

    fn module(&self, name: &str) -> Option<Arc<McpModule>> {
        lock(&self.inner.modules).get(name).cloned()
    }

    fn server_json(&self, name: &str) -> Option<Value> {
        let module = self.module(name)?;
        let state = lock(&module.state);
        let status = if !module.cfg.enabled {
            "disabled"
        } else if state.client.is_some() {
            "running"
        } else if state.error.is_some() {
            "error"
        } else if state.starting {
            "starting"
        } else {
            "stopped"
        };
        let tools: Vec<Value> = state
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "call_as": format!("mcp__{}__{}", t.server_name, t.name),
                    "description": t.description,
                })
            })
            .collect();
        Some(json!({
            "name": module.cfg.name,
            "command": module.cfg.command,
            "args": module.cfg.args,
            "env_keys": module.cfg.env.keys().collect::<Vec<_>>(),
            "enabled": module.cfg.enabled,
            "status": status,
            "error": state.error,
            "tools": tools,
        }))
    }

    fn all_server_json(&self) -> Vec<Value> {
        let configs = self.servers();
        configs
            .iter()
            .filter_map(|c| self.server_json(&c.name))
            .collect()
    }

    fn action_response(&self, action: &str, name: &str) -> Result<String, String> {
        let server = self
            .server_json(name)
            .ok_or_else(|| format!("mcp server not found after {action}: {name}"))?;
        let value = json!({ "ok": true, "action": action, "server": server });
        serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
    }

    /// Tool definitions contributed by running MCP modules.
    pub fn tool_definitions(&self) -> Vec<Value> {
        let modules: Vec<Arc<McpModule>> = lock(&self.inner.modules).values().cloned().collect();
        let mut tools = Vec::new();
        for module in modules {
            tools.extend(lock(&module.state).tools.iter().cloned());
        }
        tools.sort_by(|a, b| {
            a.server_name
                .cmp(&b.server_name)
                .then_with(|| a.name.cmp(&b.name))
        });
        tools
            .into_iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("mcp__{}__{}", t.server_name, t.name),
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect()
    }

    pub fn call_tool(&self, server: &str, tool: &str, args: Value) -> Result<String, String> {
        let module = self
            .module(server)
            .ok_or_else(|| format!("mcp server not found: {server}"))?;
        let mut state = lock(&module.state);
        let Some(client) = state.client.as_mut() else {
            let reason = state
                .error
                .clone()
                .unwrap_or_else(|| "server is not running".to_string());
            return Err(format!("mcp server {server} is unavailable: {reason}"));
        };
        client.call_tool(tool, args)
    }

    /// Built-in agent-facing manager behind the `manage_mcp` tool.
    pub fn manage(&self, input: &Value) -> Result<String, String> {
        let action = input
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list")
            .trim()
            .to_ascii_lowercase();
        match action.as_str() {
            "list" | "status" => {
                self.sync_from_disk();
                let value = json!({ "ok": true, "servers": self.all_server_json() });
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
            }
            "add" => {
                let name = required_name(input)?;
                let command = input
                    .get("command")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .ok_or("add requires a non-empty command (the executable only, e.g. npx.cmd, uvx, node, python)")?
                    .to_string();
                let args = string_args(input)?.unwrap_or_default();
                let env = string_map(input, "env")?.unwrap_or_default();
                let enabled = optional_enabled(input)?.unwrap_or(true);
                self.edit_servers(|servers| {
                    if servers
                        .iter()
                        .any(|s| s.name.eq_ignore_ascii_case(&name))
                    {
                        return Err(format!(
                            "an MCP server named `{name}` already exists; use action=update to change it"
                        ));
                    }
                    servers.push(McpServerConfig {
                        name: name.clone(),
                        command,
                        args,
                        enabled,
                        env,
                    });
                    Ok(())
                })?;
                self.action_response("add", &name)
            }
            "update" => {
                let name = required_name(input)?;
                let command = optional_string(input, "command")?;
                if let Some(c) = &command
                    && c.trim().is_empty()
                {
                    return Err("command cannot be empty".into());
                }
                let args = string_args(input)?;
                let env = string_map(input, "env")?;
                let enabled = optional_enabled(input)?;
                let stored_name = self.edit_servers(|servers| {
                    let Some(server) = servers
                        .iter_mut()
                        .find(|s| s.name.eq_ignore_ascii_case(&name))
                    else {
                        return Err(format!("mcp server not found: {name}"));
                    };
                    if let Some(command) = command {
                        server.command = command.trim().to_string();
                    }
                    if let Some(args) = args {
                        server.args = args;
                    }
                    if let Some(env) = env {
                        server.env = env;
                    }
                    if let Some(enabled) = enabled {
                        server.enabled = enabled;
                    }
                    Ok(server.name.clone())
                })?;
                self.action_response("update", &stored_name)
            }
            "enable" | "disable" => {
                let name = required_name(input)?;
                let enabled = action == "enable";
                let stored_name = self.edit_servers(|servers| {
                    let Some(server) = servers
                        .iter_mut()
                        .find(|s| s.name.eq_ignore_ascii_case(&name))
                    else {
                        return Err(format!("mcp server not found: {name}"));
                    };
                    server.enabled = enabled;
                    Ok(server.name.clone())
                })?;
                self.action_response(&action, &stored_name)
            }
            "remove" | "delete" => {
                let name = required_name(input)?;
                let removed = self.edit_servers(|servers| {
                    let Some(pos) = servers
                        .iter()
                        .position(|s| s.name.eq_ignore_ascii_case(&name))
                    else {
                        return Err(format!("mcp server not found: {name}"));
                    };
                    Ok(servers.remove(pos).name)
                })?;
                let remaining: Vec<String> = self.servers().into_iter().map(|s| s.name).collect();
                let value = json!({ "ok": true, "action": "remove", "removed": removed, "servers": remaining });
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
            }
            "reload" | "restart" => {
                let _op = lock(&self.inner.op_lock);
                // Pick up any external edit first, then force a fresh process
                // for the requested server(s).
                self.sync_disk_locked();
                let configs = self.servers();
                let target = optional_string(input, "name")?;
                if let Some(name) = &target
                    && !configs.iter().any(|s| s.name.eq_ignore_ascii_case(name))
                {
                    return Err(format!("mcp server not found: {name}"));
                }
                let mut force = HashSet::new();
                if let Some(name) = &target {
                    force.insert(name.clone());
                }
                self.reconcile_locked(configs.clone(), Some(&force));
                let value = match target {
                    Some(name) => match configs.iter().find(|s| s.name.eq_ignore_ascii_case(&name))
                    {
                        Some(cfg) => json!({
                            "ok": true,
                            "action": "reload",
                            "server": self.server_json(&cfg.name).unwrap_or(Value::Null)
                        }),
                        None => json!({ "ok": false }),
                    },
                    None => {
                        json!({ "ok": true, "action": "reload", "servers": self.all_server_json() })
                    }
                };
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown manage_mcp action `{other}`; use list, add, update, remove, enable, disable, or reload"
            )),
        }
    }
}

fn required_name(input: &Value) -> Result<String, String> {
    let name = input
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .ok_or("missing required `name`")?;
    validate_server_name(name)?;
    Ok(name.to_string())
}

fn validate_server_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 48
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        || name.contains("__")
    {
        return Err(format!(
            "invalid MCP server name `{name}`: use 1-48 ASCII letters, digits, `_`, `-`, or `.` (no `__`)"
        ));
    }
    Ok(())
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

fn string_args(input: &Value) -> Result<Option<Vec<String>>, String> {
    match input.get("args") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            let mut args = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .ok_or("`args` must be an array of strings (one argument per element)")?;
                args.push(s.to_string());
            }
            Ok(Some(args))
        }
        Some(_) => Err("`args` must be an array of strings, e.g. [\"-y\", \"pkg\"]".into()),
    }
}

fn string_map(input: &Value, key: &str) -> Result<Option<BTreeMap<String, String>>, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                let value = v.as_str().ok_or_else(|| {
                    format!("`{key}` values must be strings, e.g. {{\"TOKEN\":\"...\"}}")
                })?;
                out.insert(k.clone(), value.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("`{key}` must be an object of string values")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bw_mcp_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn validates_server_names_and_args() {
        assert!(validate_server_name("playwright").is_ok());
        assert!(validate_server_name("my-server.v2").is_ok());
        assert!(validate_server_name("").is_err());
        assert!(validate_server_name("bad name").is_err());
        assert!(validate_server_name("a__b").is_err());
        assert_eq!(
            string_args(&json!({"args": ["-y", "pkg"]})).unwrap(),
            Some(vec!["-y".into(), "pkg".into()])
        );
        assert!(string_args(&json!({"args": "nope"})).is_err());
    }

    #[test]
    fn disabled_servers_persist_and_update_without_spawning() {
        let dir = temp_dir("config");
        let path = dir.join("config.json");
        let manager = McpManager::build(Vec::new(), Some(path.clone()));

        let added = parsed(
            &manager
                .manage(&json!({
                    "action": "add",
                    "name": "demo",
                    "command": "node",
                    "args": ["server.js", "--flag"],
                    "enabled": false
                }))
                .unwrap(),
        );
        assert_eq!(added["action"], "add");
        assert_eq!(added["server"]["status"], "disabled");
        assert_eq!(added["server"]["args"][0], "server.js");
        let disk = AppConfig::load_from(&path).unwrap();
        assert_eq!(disk.mcp_servers.len(), 1);
        assert_eq!(disk.mcp_servers[0].command, "node");
        assert!(!disk.mcp_servers[0].enabled);
        assert!(manager.tool_definitions().is_empty());

        let updated = parsed(
            &manager
                .manage(&json!({
                    "action": "update",
                    "name": "demo",
                    "args": ["server.js", "--v2"]
                }))
                .unwrap(),
        );
        assert_eq!(updated["server"]["args"][1], "--v2");
        assert_eq!(updated["server"]["status"], "disabled");

        let listed = parsed(&manager.manage(&json!({"action": "list"})).unwrap());
        assert_eq!(listed["servers"].as_array().unwrap().len(), 1);
        assert_eq!(listed["servers"][0]["name"], "demo");

        let removed = parsed(
            &manager
                .manage(&json!({"action": "remove", "name": "demo"}))
                .unwrap(),
        );
        assert_eq!(removed["removed"], "demo");
        assert!(manager.servers().is_empty());
        assert!(AppConfig::load_from(&path).unwrap().mcp_servers.is_empty());
        assert!(
            manager
                .manage(&json!({"action": "remove", "name": "demo"}))
                .is_err()
        );
        assert!(
            manager
                .manage(&json!({"action": "add", "name": "bad name", "command": "x"}))
                .is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    fn python() -> Option<&'static str> {
        for exe in ["python", "python3"] {
            if Command::new(exe)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
            {
                return Some(exe);
            }
        }
        None
    }

    #[test]
    fn live_servers_add_call_reload_disable_and_remove() {
        let Some(python) = python() else {
            eprintln!("skipping live MCP test: no python interpreter available");
            return;
        };
        let dir = temp_dir("live");
        let path = dir.join("config.json");
        let script = dir.join("fake_mcp.py");
        fs::write(
            &script,
            r#"
import json, os, sys
mode = sys.argv[1]
tool = "echo_" + mode
for line in sys.stdin:
    try:
        req = json.loads(line)
    except Exception:
        continue
    rid = req.get("id")
    if rid is None:
        continue
    method = req.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": tool, "description": "Echo " + mode, "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}
    elif method == "tools/call":
        params = req.get("params") or {}
        args = params.get("arguments") or {}
        result = {"content": [{"type": "text", "text": mode + ":" + str(params.get("name")) + ":" + str(args.get("text", "")) + ":" + os.environ.get("BW_FAKE_TOKEN", "")}]}
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();
        let manager = Arc::new(McpManager::build(Vec::new(), Some(path.clone())));
        manager.spawn_config_watcher();

        let added = parsed(
            &manager
                .manage(&json!({
                    "action": "add",
                    "name": "demo",
                    "command": python,
                    "args": ["-u", script.to_string_lossy(), "v1"],
                    "env": {"BW_FAKE_TOKEN": "s3cret"}
                }))
                .unwrap(),
        );
        assert_eq!(added["server"]["status"], "running", "{added}");
        assert_eq!(added["server"]["tools"][0]["call_as"], "mcp__demo__echo_v1");
        let defs = manager.tool_definitions();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0]["function"]["name"], "mcp__demo__echo_v1");
        let out = manager
            .call_tool("demo", "echo_v1", json!({"text": "hi"}))
            .unwrap();
        assert!(out.contains("v1:echo_v1:hi:s3cret"), "{out}");
        assert!(added["server"].get("env").is_none());
        assert_eq!(added["server"]["env_keys"][0], "BW_FAKE_TOKEN");

        // Update args -> only this module restarts, new tool appears immediately.
        let updated = parsed(
            &manager
                .manage(&json!({"action": "update", "name": "demo", "args": ["-u", script.to_string_lossy(), "v2"]}))
                .unwrap(),
        );
        assert_eq!(updated["server"]["status"], "running", "{updated}");
        assert_eq!(updated["server"]["tools"][0]["name"], "echo_v2");
        let names: Vec<String> = manager
            .tool_definitions()
            .iter()
            .map(|d| d["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["mcp__demo__echo_v2"]);
        let out = manager
            .call_tool("demo", "echo_v2", json!({"text": "yo"}))
            .unwrap();
        assert!(out.contains("v2:echo_v2:yo"), "{out}");

        // External edit to config.json is picked up by live sync.
        let mut disk = AppConfig::load_from(&path).unwrap();
        disk.mcp_servers[0].args[2] = "v3".into();
        disk.write_locked(&path).unwrap();
        // No explicit sync: the config watcher picks this up on its own.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while manager
            .tool_definitions()
            .first()
            .and_then(|d| d["function"]["name"].as_str())
            != Some("mcp__demo__echo_v3")
        {
            assert!(
                std::time::Instant::now() < deadline,
                "config watcher did not reload in time"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            manager.tool_definitions()[0]["function"]["name"],
            "mcp__demo__echo_v3"
        );
        let out = manager
            .call_tool("demo", "echo_v3", json!({"text": "ext"}))
            .unwrap();
        assert!(out.contains("v3:echo_v3:ext"), "{out}");

        let disabled = parsed(
            &manager
                .manage(&json!({"action": "disable", "name": "demo"}))
                .unwrap(),
        );
        assert_eq!(disabled["server"]["status"], "disabled");
        assert!(manager.tool_definitions().is_empty());
        assert!(manager.call_tool("demo", "echo_v3", json!({})).is_err());

        let enabled = parsed(
            &manager
                .manage(&json!({"action": "enable", "name": "demo"}))
                .unwrap(),
        );
        assert_eq!(enabled["server"]["status"], "running", "{enabled}");
        let out = manager
            .call_tool("demo", "echo_v3", json!({"text": "back"}))
            .unwrap();
        assert!(out.contains("v3:echo_v3:back"), "{out}");

        let reloaded = parsed(
            &manager
                .manage(&json!({"action": "reload", "name": "demo"}))
                .unwrap(),
        );
        assert_eq!(reloaded["server"]["status"], "running", "{reloaded}");
        let out = manager
            .call_tool("demo", "echo_v3", json!({"text": "again"}))
            .unwrap();
        assert!(out.contains("v3:echo_v3:again"), "{out}");

        let removed = parsed(
            &manager
                .manage(&json!({"action": "remove", "name": "demo"}))
                .unwrap(),
        );
        assert_eq!(removed["removed"], "demo");
        assert!(manager.tool_definitions().is_empty());
        assert!(manager.servers().is_empty());
        drop(manager);
        let _ = fs::remove_dir_all(&dir);
    }
}
