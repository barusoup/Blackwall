//! Blackwall 3D: native agent-first modeling, materials, animation and
//! path-traced rendering. Original implementation inspired by the pipe-style
//! DSL popularised by bob (Bndrwe/bob, MIT); no code is copied from it.

pub mod csg;
pub mod dsl;
pub mod export;
pub mod gif;
pub mod material;
pub mod math3;
pub mod mesh;
pub mod ops;
pub mod pngio;
pub mod render;
pub mod scene;
pub mod spec;
pub mod texture;

use std::path::Path;

/// Compact per-part quality report (one line per part), the feedback an
/// agent uses to self-correct: `name V= F= WT=ok vol=0.167 bbox=[..]..[..]`
pub fn check_report(scene: &scene::Scene) -> String {
    let mut lines: Vec<String> = Vec::new();
    let baked: Vec<(String, mesh::Mesh)> = scene
        .parts
        .iter()
        .map(|p| (p.name.clone(), p.baked()))
        .collect();
    for (name, m) in &baked {
        let c = m.check();
        let defects = c.nonmanifold + c.boundary;
        let wt = if c.watertight {
            "ok"
        } else if defects <= (c.faces / 500).max(8) {
            "near"
        } else {
            "LEAK"
        };
        let mut line = format!(
            "- {}: V={} F={} WT={} NM={} B={} g={} vol={:.4} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
            name,
            c.verts,
            c.faces,
            wt,
            c.nonmanifold,
            c.boundary,
            c.genus,
            c.volume,
            c.bbox_min[0],
            c.bbox_min[1],
            c.bbox_min[2],
            c.bbox_max[0],
            c.bbox_max[1],
            c.bbox_max[2]
        );
        if c.components > 1 {
            line.push_str(&format!(" pieces={}", c.components));
        }
        lines.push(line);
        if c.boundary > 0 {
            lines.push("  hint: holes (B) usually mean a cut tool ends inside the part (extend it past the faces), a joined (non-boolean) part was booleaned later, or parts only touch without overlapping - overlap volumes or use add() instead of join()".into());
        }
        if c.nonmanifold > 0 {
            lines.push("  hint: non-manifold edges (NM) usually mean overlapping/duplicate surfaces - check for parts left in the scene that a later part already contains (prefix helpers with _), or join() used where add() was needed".into());
        }
        if c.components > 1 {
            lines.push("  hint: multiple pieces: a cut may have split the part in two, or a cavity is sealed inside (cut tool must reach past the top face)".into());
        }
    }
    // near-touch warnings (parts almost touching but not joined)
    for i in 0..baked.len() {
        for j in i + 1..baked.len() {
            // If bounding boxes penetrate on every axis, surfaces almost
            // certainly cross between vertices; vertex distance is misleading.
            let (amn, amx) = baked[i].1.bbox();
            let (bmn, bmx) = baked[j].1.bbox();
            let penetrate = (0..3)
                .map(|a| (amx[a].min(bmx[a]) - amn[a].max(bmn[a])).min(amx[a] - amn[a]).min(bmx[a] - bmn[a]))
                .all(|o| o > 0.002);
            if penetrate {
                continue;
            }
            let d = mesh::min_vertex_distance(&baked[i].1, &baked[j].1);
            if d.is_finite() && d > 1e-9 && d < 0.02 {
                lines.push(format!(
                    "warning: parts \"{}\" and \"{}\" almost touch (gap {:.4}); join with add() or move one",
                    baked[i].0, baked[j].0, d
                ));
            }
        }
    }
    for w in &scene.warnings {
        lines.push(format!("warning: {w}"));
    }
    lines.join("\n")
}

/// Inspect an OBJ/STL/GLB file and return a compact report.
pub fn inspect_file(path: &Path) -> Result<String, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "glb" => inspect_glb(path),
        "obj" | "stl" => {
            let m = ops::load_mesh_file(path)?;
            let c = m.check();
            Ok(format!(
                "{}: V={} F={} WT={} NM={} B={} g={} vol={:.4} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
                path.file_name().unwrap_or_default().to_string_lossy(),
                c.verts,
                c.faces,
                if c.watertight {
                    "ok".to_string()
                } else if c.nonmanifold + c.boundary <= (c.faces / 500).max(8) {
                    "near".to_string()
                } else {
                    "LEAK".to_string()
                },
                c.nonmanifold,
                c.boundary,
                c.genus,
                c.volume,
                c.bbox_min[0],
                c.bbox_min[1],
                c.bbox_min[2],
                c.bbox_max[0],
                c.bbox_max[1],
                c.bbox_max[2]
            ))
        }
        _ => Err(format!(
            "inspect: unsupported extension '.{ext}' (use .obj, .stl or .glb)"
        )),
    }
}

fn inspect_glb(path: &Path) -> Result<String, String> {
    let data = std::fs::read(path).map_err(|e| format!("inspect {}: {e}", path.display()))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err(format!("inspect {}: not a GLB file", path.display()));
    }
    let json_len = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    if 20 + json_len > data.len() {
        return Err("inspect: truncated GLB".into());
    }
    let js: serde_json::Value =
        serde_json::from_slice(&data[20..20 + json_len]).map_err(|e| e.to_string())?;
    let meshes = js.get("meshes").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
    let nodes = js.get("nodes").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
    let materials = js
        .get("materials")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let accessors = js
        .get("accessors")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut tris = 0usize;
    let mut verts = 0usize;
    for a in &accessors {
        let ty = a.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let n = a.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if ty == "SCALAR" {
            tris += n / 3;
        } else if ty == "VEC3" {
            verts = verts.max(n);
        }
    }
    // per-mesh names
    let names: Vec<String> = js
        .get("meshes")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let label = if names.is_empty() {
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    } else {
        names.join(",")
    };
    Ok(format!(
        "{}: GLB meshes={} nodes={} materials={} tris~{} verts~{} bytes={} [{}]",
        path.file_name().unwrap_or_default().to_string_lossy(),
        meshes,
        nodes,
        materials,
        tris,
        verts,
        data.len(),
        label
    ))
}
