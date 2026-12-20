use crate::config::McpServerConfig;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Debug, Clone)]
pub struct McpTool {
    pub server_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
}

pub struct McpClient {
    pub name: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpClient {
    pub fn spawn(cfg: &McpServerConfig) -> Result<Self, String> {
        let mut child = Command::new(&cfg.command)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn mcp {}: {e}", cfg.name))?;
        let stdin = child.stdin.take().ok_or("mcp missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("mcp missing stdout")?);
        let mut client = Self {
            name: cfg.name.clone(),
            child,
            stdin,
            stdout,
            next_id: 1,
        };
        let _ = client.call(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "blackwall", "version": "0.1.0" }
            }),
        )?;
        client.notify("notifications/initialized", serde_json::json!({}));
        Ok(client)
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) {
        let msg = serde_json::json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let _ = writeln!(self.stdin, "{msg}");
        let _ = self.stdin.flush();
    }

    fn call(&mut self, method: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        writeln!(self.stdin, "{msg}").map_err(|e| format!("mcp write: {e}"))?;
        self.stdin.flush().map_err(|e| format!("mcp flush: {e}"))?;

        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| format!("mcp read: {e}"))?;
            if n == 0 {
                return Err(format!("mcp {} closed stdout", self.name));
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim())
                && v.get("id").and_then(|x| x.as_u64()) == Some(id) {
                    if let Some(err) = v.get("error") {
                        return Err(format!("mcp error: {err}"));
                    }
                    return Ok(v.get("result").cloned().unwrap_or(serde_json::Value::Null));
                }
        }
    }

    pub fn list_tools(&mut self) -> Result<Vec<McpTool>, String> {
        let res = self.call("tools/list", serde_json::json!({}))?;
        let mut out = Vec::new();
        if let Some(arr) = res.get("tools").and_then(|v| v.as_array()) {
            for t in arr {
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if name.is_empty() {
                    continue;
                }
                let description = t.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let input_schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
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

    pub fn call_tool(&mut self, tool: &str, args: serde_json::Value) -> Result<String, String> {
        let res = self.call(
            "tools/call",
            serde_json::json!({ "name": tool, "arguments": args }),
        )?;
        Ok(res.to_string())
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
