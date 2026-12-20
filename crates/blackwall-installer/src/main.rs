#![cfg_attr(windows, windows_subsystem = "windows")]

//! Blackwall per-user installer (Windows, no admin rights needed).
//!
//! Installs the embedded `blackwall.exe` to
//! `%LOCALAPPDATA%\Programs\Blackwall`, adds Start Menu and Desktop
//! shortcuts, registers an Add/Remove Programs entry, and copies this
//! binary in as `uninstall.exe`. Run with `--uninstall` to remove
//! everything. `--quiet` suppresses dialogs and launch; `--dir <path>`
//! overrides the install directory (used by smoke tests).

#[cfg(not(windows))]
fn main() {
    eprintln!("The Blackwall installer supports Windows only.");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    std::process::exit(real_main());
}

#[cfg(windows)]
mod imp {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    pub const APP_BYTES: &[u8] = include_bytes!(env!("BLACKWALL_APP_EXE"));
    pub const VERSION: &str = env!("BLACKWALL_VERSION");
    const APP_EXE_NAME: &str = "blackwall.exe";
    const UNINSTALL_EXE_NAME: &str = "uninstall.exe";
    const REG_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Blackwall";

    #[derive(Debug, Default)]
    pub struct Args {
        pub uninstall: bool,
        pub quiet: bool,
        pub no_launch: bool,
        pub dir: Option<PathBuf>,
    }

    pub fn parse_args() -> Args {
        let mut args = Args::default();
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            let lower = a.to_ascii_lowercase();
            match lower.as_str() {
                "--uninstall" | "/uninstall" => args.uninstall = true,
                "--quiet" | "-q" | "/quiet" | "/s" | "/silent" => args.quiet = true,
                "--no-launch" | "/nolaunch" => args.no_launch = true,
                "--dir" => {
                    if let Some(v) = it.next() {
                        args.dir = Some(PathBuf::from(v));
                    }
                }
                _ => {
                    if lower.starts_with("--dir=") {
                        // Slice the original arg so the path keeps its case.
                        args.dir = Some(PathBuf::from(&a["--dir=".len()..]));
                    }
                }
            }
        }
        args
    }

    pub fn default_install_dir() -> PathBuf {
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.is_empty() {
                return PathBuf::from(local).join("Programs").join("Blackwall");
            }
        if let Ok(appdata) = std::env::var("APPDATA")
            && !appdata.is_empty() {
                return PathBuf::from(appdata).join("..").join("Local").join("Programs").join("Blackwall");
            }
        PathBuf::from("Blackwall")
    }

    /// Directory to remove on uninstall: explicit arg, else this exe's
    /// folder when running as `uninstall.exe`, else the default.
    pub fn uninstall_target_dir(explicit: &Option<PathBuf>) -> PathBuf {
        if let Some(d) = explicit {
            return d.clone();
        }
        if let Ok(exe) = std::env::current_exe() {
            let is_uninstall = exe
                .file_name()
                .map(|n| n.to_string_lossy().eq_ignore_ascii_case(UNINSTALL_EXE_NAME))
                .unwrap_or(false);
            if is_uninstall
                && let Some(parent) = exe.parent() {
                    return parent.to_path_buf();
                }
        }
        default_install_dir()
    }

    fn hidden(mut cmd: Command) -> Command {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
        cmd
    }

    fn run_hidden(mut cmd: Command) -> Result<(), String> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let status = hidden(cmd).status().map_err(|e| format!("run helper: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("helper exited with {:?}", status.code()))
        }
    }

    fn powershell(script: &str) -> Result<(), String> {
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", script]);
        run_hidden(cmd)
    }

    fn ps_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "''"))
    }

    fn shortcut_paths() -> (PathBuf, PathBuf) {
        let appdata = std::env::var("APPDATA").unwrap_or_default();
        let userprofile = std::env::var("USERPROFILE").unwrap_or_default();
        let start_menu = PathBuf::from(&appdata)
            .join("Microsoft").join("Windows").join("Start Menu").join("Programs");
        let desktop = PathBuf::from(&userprofile).join("Desktop");
        (start_menu.join("Blackwall.lnk"), desktop.join("Blackwall.lnk"))
    }

    fn create_shortcuts(dir: &Path) -> Result<(), String> {
        let exe = dir.join(APP_EXE_NAME);
        let (start_menu, desktop) = shortcut_paths();
        for lnk in [&start_menu, &desktop] {
            if let Some(p) = lnk.parent() {
                let _ = fs::create_dir_all(p);
            }
        }
        let script = format!(
            "$ws = New-Object -ComObject WScript.Shell\n\
             foreach ($lnk in @({start}, {desk})) {{\n\
               $s = $ws.CreateShortcut($lnk)\n\
               $s.TargetPath = {exe}\n\
               $s.WorkingDirectory = {work}\n\
               $s.IconLocation = {icon}\n\
               $s.Save()\n\
             }}\n",
            start = ps_quote(&start_menu.to_string_lossy()),
            desk = ps_quote(&desktop.to_string_lossy()),
            exe = ps_quote(&exe.to_string_lossy()),
            work = ps_quote(&dir.to_string_lossy()),
            icon = ps_quote(&format!("{},0", exe.display())),
        );
        powershell(&script)
    }

    fn remove_shortcuts() {
        let (start_menu, desktop) = shortcut_paths();
        let _ = fs::remove_file(start_menu);
        let _ = fs::remove_file(desktop);
    }

    fn reg_add_string(name: &str, value: &str) -> Result<(), String> {
        let mut cmd = Command::new("reg");
        cmd.args(["add", REG_KEY, "/v", name, "/t", "REG_SZ", "/d", value, "/f"]);
        run_hidden(cmd)
    }

    fn reg_add_dword(name: &str, value: u32) -> Result<(), String> {
        let mut cmd = Command::new("reg");
        cmd.args(["add", REG_KEY, "/v", name, "/t", "REG_DWORD", "/d", &value.to_string(), "/f"]);
        run_hidden(cmd)
    }

    fn register_uninstall(dir: &Path, size_kb: u64) -> Result<(), String> {
        let exe = dir.join(APP_EXE_NAME);
        let uninstall = dir.join(UNINSTALL_EXE_NAME);
        reg_add_string("DisplayName", "Blackwall")?;
        reg_add_string("DisplayVersion", VERSION)?;
        reg_add_string("Publisher", "barusoup")?;
        reg_add_string("InstallLocation", &dir.to_string_lossy())?;
        reg_add_string("DisplayIcon", &format!("\"{}\"", exe.display()))?;
        reg_add_string("UninstallString", &format!("\"{}\"", uninstall.display()))?;
        reg_add_string(
            "QuietUninstallString",
            &format!("\"{}\" --uninstall --quiet", uninstall.display()),
        )?;
        reg_add_dword("EstimatedSize", size_kb.min(u32::MAX as u64) as u32)?;
        reg_add_dword("NoModify", 1)?;
        reg_add_dword("NoRepair", 1)?;
        Ok(())
    }

    fn unregister() {
        let mut cmd = Command::new("reg");
        cmd.args(["delete", REG_KEY, "/f"]);
        let _ = run_hidden(cmd);
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(hwnd: isize, text: *const u16, caption: *const u16, utype: u32) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn message_box(text: &str, error: bool) {
        let caption = wide("Blackwall");
        let body = wide(text);
        let utype = if error { 0x10 } else { 0x40 } | 0x1_0000; // MB_ICON* | MB_SETFOREGROUND
        unsafe {
            MessageBoxW(0, body.as_ptr(), caption.as_ptr(), utype);
        }
    }

    fn fail(msg: &str, quiet: bool) -> i32 {
        eprintln!("{msg}");
        // A GUI-subsystem binary has no console to print to; keep a log so
        // install failures are diagnosable after the fact.
        let log = std::env::temp_dir().join("blackwall-setup.log");
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(log) {
            use std::io::Write;
            let _ = writeln!(f, "{msg}");
        }
        if !quiet {
            message_box(msg, true);
        }
        1
    }

    pub fn install(args: &Args) -> i32 {
        if APP_BYTES.len() < 100_000 {
            return fail(
                "This installer was built without the Blackwall app binary.\nBuild it with packaging/build-installer.ps1.",
                args.quiet,
            );
        }
        let dir = args.dir.clone().unwrap_or_else(default_install_dir);
        if let Err(e) = fs::create_dir_all(&dir) {
            return fail(&format!("Could not create {}: {e}", dir.display()), args.quiet);
        }
        // Write via a temp file in the same directory, then rename over, so
        // a running Blackwall is reported clearly instead of half-written.
        let exe = dir.join(APP_EXE_NAME);
        let tmp = dir.join("blackwall.exe.new");
        if let Err(e) = fs::write(&tmp, APP_BYTES) {
            return fail(&format!("Could not write the app file: {e}"), args.quiet);
        }
        if let Err(e) = fs::rename(&tmp, &exe) {
            let _ = fs::remove_file(&tmp);
            return fail(
                &format!("Could not install Blackwall (is it still running?): {e}"),
                args.quiet,
            );
        }
        // The uninstaller is this same binary, copied next to the app.
        let uninstall = dir.join(UNINSTALL_EXE_NAME);
        if let Ok(self_exe) = std::env::current_exe()
            && let Err(e) = fs::copy(&self_exe, &uninstall) {
                return fail(&format!("Could not install the uninstaller: {e}"), args.quiet);
            }
        if let Err(e) = create_shortcuts(&dir) {
            return fail(&format!("Could not create shortcuts: {e}"), args.quiet);
        }
        let size_kb = fs::metadata(&exe).map(|m| m.len()).unwrap_or(0) / 1024
            + fs::metadata(&uninstall).map(|m| m.len()).unwrap_or(0) / 1024;
        if let Err(e) = register_uninstall(&dir, size_kb) {
            return fail(&format!("Could not register the uninstall entry: {e}"), args.quiet);
        }
        if !args.quiet {
            message_box("Blackwall installed.", false);
        }
        if !args.quiet && !args.no_launch {
            let _ = Command::new(&exe)
                .current_dir(&dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
        0
    }

    pub fn uninstall(args: &Args) -> i32 {
        let dir = uninstall_target_dir(&args.dir);
        remove_shortcuts();
        unregister();
        // This process may be uninstall.exe living inside `dir`, so removal
        // happens from a detached helper after we exit.
        let script = format!(
            "Wait-Process -Id {pid} -Timeout 30 -ErrorAction SilentlyContinue\n\
             Start-Sleep -Milliseconds 300\n\
             Remove-Item -Recurse -Force -LiteralPath {dir}\n",
            pid = std::process::id(),
            dir = ps_quote(&dir.to_string_lossy()),
        );
        // Detached on purpose: the helper waits for this process to exit,
        // so it must not be waited on here.
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-Command", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Err(e) = hidden(cmd).spawn() {
            eprintln!("cleanup helper failed: {e}");
        }
        if !args.quiet {
            message_box("Blackwall uninstalled.", false);
        }
        0
    }
}

#[cfg(windows)]
fn real_main() -> i32 {
    let args = imp::parse_args();
    if args.uninstall {
        imp::uninstall(&args)
    } else {
        imp::install(&args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_flag_detects_unbuilt_installer() {
        // On this test build (no packaging env) the embedded payload is the
        // tiny stub text, which install() refuses.
        #[cfg(windows)]
        assert!(imp::APP_BYTES.len() < 100_000 || std::env::var("BLACKWALL_APP_EXE").is_ok());
    }
}
