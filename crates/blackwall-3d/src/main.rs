//! bw3d CLI: eval / spec / inspect / texture / batch for scripts and scenes.

use blackwall_3d::dsl::{eval_script, EvalOpts, Value};
use blackwall_3d::export;
use blackwall_3d::render::{render_scene, RenderOpts};
use blackwall_3d::{check_report, inspect_file, spec};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::exit;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: bw3d <eval|spec|inspect|texture> [options]");
        exit(2);
    }
    match args[0].as_str() {
        "spec" => {
            let topic = args.get(1).map(|s| s.as_str());
            println!("{}", spec::spec_text(topic));
        }
        "eval" => {
            if let Err(e) = cmd_eval(&args[1..]) {
                eprintln!("error: {e}");
                exit(1);
            }
        }
        "inspect" => {
            let Some(f) = args.get(1) else {
                eprintln!("usage: bw3d inspect <file.obj|file.stl|file.glb>");
                exit(2);
            };
            match inspect_file(Path::new(f)) {
                Ok(r) => println!("{r}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    exit(1);
                }
            }
        }
        "texture" => {
            if let Err(e) = cmd_texture(&args[1..]) {
                eprintln!("error: {e}");
                exit(1);
            }
        }
        other => {
            eprintln!("unknown command '{other}' (eval|spec|inspect|texture)");
            exit(2);
        }
    }
}

fn get_flag<'a>(args: &'a [String], name: &str) -> Option<&'a String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
}
fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_vars(args: &[String]) -> HashMap<String, Value> {
    let mut out = HashMap::new();
    for (i, a) in args.iter().enumerate() {
        if (a == "--set" || a == "--variant") {
            if let Some(spec) = args.get(i + 1) {
                for pair in spec.split(';') {
                    if let Some((k, v)) = pair.split_once('=') {
                        let val = if let Ok(n) = v.trim().parse::<f64>() {
                            Value::Num(n)
                        } else {
                            Value::Str(v.trim().trim_matches('"').to_string())
                        };
                        out.insert(k.trim().to_string(), val);
                    }
                }
            }
        }
    }
    out
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let json_out = has_flag(args, "--json");
    let preview = has_flag(args, "--preview");
    let scene_glb = has_flag(args, "--scene");
    let out_path = get_flag(args, "--out").cloned();
    let render_path = get_flag(args, "--render").cloned();
    let vars = parse_vars(args);
    // positional: script file (not preceded by flag value) — take args not starting with -- and not values of known flags
    let mut scripts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a.starts_with("--") {
            if matches!(a.as_str(), "--out" | "--render" | "--set" | "--variant" | "--out-dir" | "--frames" | "--fps") {
                i += 1;
            }
            i += 1;
            continue;
        }
        scripts.push(a.clone());
        i += 1;
    }
    if scripts.is_empty() {
        return Err("eval needs a script file".into());
    }
    let script = &scripts[0];
    let source = std::fs::read_to_string(script)
        .map_err(|e| format!("read {script}: {e}"))?;
    let base_dir = Path::new(script)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let mut opts = EvalOpts {
        base_dir,
        ..Default::default()
    };
    opts.vars = vars.clone();
    let result = eval_script(&source, opts).map_err(|e| e.to_string())?;
    let scene = result.scene;
    let report = check_report(&scene);
    if json_out {
        let parts: Vec<String> = report.lines().map(|l| l.to_string()).collect();
        println!(
            "{{\"script\":{:?},\"parts\":{:?}}}",
            script,
            parts.join("\n").replace('\\', "\\\\").replace('"', "\\\"")
        );
    } else {
        println!("{report}");
    }
    if let Some(out) = &out_path {
        let mut sc = scene.clone();
        if !scene_glb {
            // --out writes last part only (bob semantics); --scene writes all
            if let Some(last) = sc.parts.last() {
                let last = last.clone();
                sc.parts = vec![last];
            }
        }
        let ext = Path::new(out)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("glb")
            .to_ascii_lowercase();
        let n = match ext.as_str() {
            "stl" => export::export_stl(&sc, Path::new(out))?,
            "obj" => export::export_obj(&sc, Path::new(out))?,
            _ => export::export_glb(&sc, Path::new(out))?,
        };
        eprintln!("wrote {out} ({n} bytes)");
    }
    let frames_flag: usize = get_flag(args, "--frames")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let fps_flag: f64 = get_flag(args, "--fps")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let frames_eff = if frames_flag > 0 {
        frames_flag
    } else {
        result.render_frames.max(1) as usize
    };
    let fps_eff = if fps_flag > 0.0 { fps_flag } else { result.render_fps };
    if let Some(rp) = &render_path {
        let is_gif = rp.to_ascii_lowercase().ends_with(".gif");
        if frames_eff > 1 || is_gif {
            let (w, h, spp) = if preview {
                (480, 360, 8)
            } else {
                (scene.render_size.0.min(960), scene.render_size.1.min(720), 16)
            };
            let base = Path::new(script).parent().unwrap_or(Path::new("."));
            let mut frames: Vec<blackwall_3d::pngio::Image> = Vec::new();
            for f in 0..frames_eff {
                let mut fopts = EvalOpts {
                    vars: vars.clone(),
                    t: f as f64 / fps_eff.max(1.0),
                    frame: f as i64,
                    frames: frames_eff as i64,
                    fps: fps_eff,
                    base_dir: base.to_path_buf(),
                };
                fopts.vars = vars.clone();
                let fr = eval_script(&source, fopts).map_err(|e| e.to_string())?;
                let img = render_scene(
                    &fr.scene,
                    &RenderOpts {
                        width: w,
                        height: h,
                        spp,
                        denoise: preview,
                        ..Default::default()
                    },
                    base,
                );
                if !is_gif {
                    let fp = base.join(format!("frame_{f:03}.png"));
                    blackwall_3d::pngio::write_png(&img, &fp)?;
                }
                frames.push(img);
            }
            if is_gif {
                let n = blackwall_3d::gif::write_gif(&frames, fps_eff as u32, Path::new(rp))?;
                eprintln!("wrote {rp} ({n} bytes, {frames_eff} frames @ {fps_eff}fps)");
            } else {
                eprintln!("wrote {frames_eff} PNG frames ({w}x{h} spp={spp})");
            }
        } else {
            let (w, h, spp) = if preview {
                (480, 360, 8)
            } else {
                (scene.render_size.0, scene.render_size.1, scene.render_spp)
            };
            let img = render_scene(
                &scene,
                &RenderOpts {
                    width: w,
                    height: h,
                    spp,
                    denoise: preview,
                    ..Default::default()
                },
                Path::new(script).parent().unwrap_or(Path::new(".")),
            );
            let n = blackwall_3d::pngio::write_png(&img, Path::new(rp))?;
            eprintln!("rendered {rp} ({n} bytes, {w}x{h} spp={spp})");
        }
    }
    Ok(())
}

fn cmd_texture(args: &[String]) -> Result<(), String> {
    // bw3d texture <kind> <out_dir> [size] [prefix] [seed]
    let kind = args.get(0).cloned().unwrap_or_else(|| "wood".into());
    let out_dir = args.get(1).cloned().unwrap_or_else(|| ".".into());
    let size: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let prefix = args.get(3).cloned().unwrap_or_else(|| kind.clone());
    let seed: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let set = blackwall_3d::texture::bake_texture(
        &kind,
        Path::new(&out_dir),
        &prefix,
        size,
        [0.6, 0.45, 0.3],
        seed,
    )?;
    println!(
        "baked {}: color={} normal={} rough={}",
        kind,
        set.color.display(),
        set.normal.display(),
        set.roughness.display()
    );
    Ok(())
}
