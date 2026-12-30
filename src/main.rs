#![cfg_attr(windows, windows_subsystem = "windows")]

mod builtin;
mod chat;
mod compaction;
mod config;
mod desktop;
mod harness;
mod lifecycle;
mod mcp;
mod media;
mod memory;
mod shortcut;
mod skill_manager;
mod skills;
mod store;
mod tools;
mod transcript;
mod ui;
mod updater;

use dream::ui::Color;
use dream::ui::app::{AppIcon, AppOptions, RunError, ThemeMode, run};
use dream::ui::theme::Theme;

fn blackwall_theme() -> Theme {
    let mut t = Theme::dark_theme();
    // Pure neutral monochrome black & grey (R == G == B) — zero blue/purple tint.
    t.bg = Color::rgba(10, 10, 10, 255);
    t.fg = Color::rgba(237, 237, 237, 255);
    t.muted = Color::rgba(150, 150, 150, 255);
    t.faint = Color::rgba(96, 96, 96, 255);
    t.border = Color::rgba(38, 38, 38, 255);
    t.g1 = Color::rgba(17, 17, 17, 255);
    t.g2 = Color::rgba(23, 23, 23, 255);
    t.accent = Color::rgba(242, 242, 242, 255);
    t.metrics.border = 0.0;
    t
}

fn main() -> Result<(), RunError> {
    // Lightweight diagnostic entry point that exits before touching user data,
    // shortcuts, or the updater. Useful for installers and support checks.
    if std::env::args().any(|arg| arg == "--version") {
        return Ok(());
    }
    #[cfg(windows)]
    if let Some(code) = updater::run_apply_helper_if_requested() {
        std::process::exit(code);
    }
    // Installed layouts get their Start Menu shortcut back if it went
    // missing (portable updates and the old setup could leave none).
    shortcut::ensure_installed_shortcut();
    let app = ui::BlackwallApp::new();
    let mut opts = AppOptions::new("Blackwall (Alpha)")
        .size(1240.0, 800.0)
        .theme(ThemeMode::Custom(blackwall_theme()))
        .decorations(false)
        // UI-only desktop app: prefer the low-power adapter on hybrid systems
        // and let Dream return cold driver/renderer pages to the OS while idle.
        .idle_trim(true)
        .low_power_gpu(true);
    if let Ok(icon) = AppIcon::from_bytes(include_bytes!("../assets/app/blackwall-icon-256.png")) {
        opts = opts.icon(icon);
    }
    opts.present_mode = dream::gfx::PresentMode::Mailbox;
    run(opts, app)
}
