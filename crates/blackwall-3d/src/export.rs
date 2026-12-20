//! GLB (binary glTF 2.0), OBJ and binary STL export.

use crate::math3::*;
use crate::pngio;
use crate::scene::{LightKind, Scene};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

fn srgb_lin(c: V3) -> [f32; 3] {
    [
        srgb_to_linear(c[0]) as f32,
        srgb_to_linear(c[1]) as f32,
        srgb_to_linear(c[2]) as f32,
    ]
}

pub fn export_glb(scene: &Scene, path: &Path) -> Result<u64, String> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes_json: Vec<Value> = Vec::new();
    let mut materials_json: Vec<Value> = Vec::new();
    let mut images_json: Vec<Value> = Vec::new();
    let mut textures_json: Vec<Value> = Vec::new();
    let mut nodes_json: Vec<Value> = Vec::new();
    let mut mat_index: HashMap<String, usize> = HashMap::new();
    let mut tex_index: HashMap<String, usize> = HashMap::new();

    let mut add_buffer = |data: &[u8], target: Option<u32>| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let mut bv = json!({"buffer": 0, "byteOffset": off, "byteLength": data.len()});
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        buffer_views.push(bv);
        buffer_views.len() - 1
    };
    let mut add_accessor = |bv: usize, count: usize, ty: &str, minmax: Option<(Vec<f64>, Vec<f64>)>, ct: u32| -> usize {
        let mut a = json!({
            "bufferView": bv,
            "componentType": ct,
            "count": count,
            "type": ty,
        });
        if let Some((mn, mx)) = minmax {
            a["min"] = json!(mn);
            a["max"] = json!(mx);
        }
        accessors.push(a);
        accessors.len() - 1
    };

    // base directory for texture embedding
    let base_dir: &Path = path.parent().unwrap_or_else(|| Path::new("."));

    for part in &scene.parts {
        let mesh = part.baked();
        if mesh.is_empty() {
            continue;
        }
        let smooth_iters = 0usize;
        let _ = smooth_iters;
        let crease = if part.smooth_iterations > 0 {
            180.0
        } else {
            part.crease_deg as f64
        };
        let (pos0, normals0, tris) = mesh.split_normals(crease);
        // glTF is Y-up: (x,y,z)_zup -> (x,z,-y)
        let pos: Vec<V3> = pos0.iter().map(|q| [q[0], q[2], -q[1]]).collect();
        let normals: Vec<V3> = normals0.iter().map(|n| [n[0], n[2], -n[1]]).collect();
        // UVs: planar world projection by dominant normal axis (per vertex)
        let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(pos.len());
        for (i, p) in pos.iter().enumerate() {
            let n = normals[i];
            let (u, v) = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
                (p[1], p[2])
            } else if n[1].abs() >= n[2].abs() {
                (p[0], p[2])
            } else {
                (p[0], p[1])
            };
            let s = part.material.texture_scale.max(0.01);
            uvs.push([(u * s) as f32, (v * s) as f32]);
        }
        let mut pos_bytes = Vec::with_capacity(pos.len() * 12);
        let mut mn = [f64::INFINITY; 3];
        let mut mxn = [f64::NEG_INFINITY; 3];
        for p in &pos {
            for i in 0..3 {
                mn[i] = mn[i].min(p[i]);
                mxn[i] = mxn[i].max(p[i]);
            }
            for c in p {
                pos_bytes.extend_from_slice(&(*c as f32).to_le_bytes());
            }
        }
        let mut n_bytes = Vec::with_capacity(normals.len() * 12);
        for n in &normals {
            for c in n {
                n_bytes.extend_from_slice(&(*c as f32).to_le_bytes());
            }
        }
        let mut uv_bytes = Vec::with_capacity(uvs.len() * 8);
        for uv in &uvs {
            for c in uv {
                uv_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut idx_bytes = Vec::with_capacity(tris.len() * 6);
        for t in &tris {
            for &i in t {
                idx_bytes.extend_from_slice(&(i as u32).to_le_bytes());
            }
        }
        let bv_pos = add_buffer(&pos_bytes, Some(34962));
        let acc_pos = add_accessor(
            bv_pos,
            pos.len(),
            "VEC3",
            Some((
                mn.iter().map(|v| v.floor() * 1.0).collect::<Vec<_>>().into_iter().map(|v| v).collect::<Vec<f64>>().iter().map(|v| *v).collect::<Vec<f64>>().iter().map(|v| *v).collect(),
                mxn.to_vec(),
            )), 5126,
        );
        let bv_n = add_buffer(&n_bytes, Some(34962));
        let acc_n = add_accessor(bv_n, normals.len(), "VEC3", None, 5126);
        let bv_uv = add_buffer(&uv_bytes, Some(34962));
        let acc_uv = add_accessor(bv_uv, uvs.len(), "VEC2", None, 5126);
        let bv_i = add_buffer(&idx_bytes, Some(34963));
        let acc_i = add_accessor(bv_i, tris.len() * 3, "SCALAR", None, 5125);

        // material
        let mat = &part.material;
        let key = format!(
            "{}|{:?}|{}|{}|{}|{:?}",
            mat.name, mat.color, mat.metallic, mat.roughness, mat.shader, mat.texture
        );
        let mi = if let Some(&i) = mat_index.get(&key) {
            i
        } else {
            let mut m = json!({
                "name": mat.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [srgb_lin(mat.color)[0], srgb_lin(mat.color)[1], srgb_lin(mat.color)[2], mat.alpha as f32],
                    "metallicFactor": mat.metallic,
                    "roughnessFactor": mat.roughness,
                },
                "extras": mat.extras_json(),
            });
            if mat.alpha < 0.999 {
                m["alphaMode"] = json!("BLEND");
            }
            if mat.emission > 0.0 {
                let ec = srgb_lin(mat.emission_color);
                m["emissiveFactor"] = json!([
                    ec[0] * mat.emission as f32,
                    ec[1] * mat.emission as f32,
                    ec[2] * mat.emission as f32
                ]);
            }
            // texture
            if let Some(tex_path) = &mat.texture {
                let full = if Path::new(tex_path).is_absolute() {
                    std::path::PathBuf::from(tex_path)
                } else {
                    base_dir.join(tex_path)
                };
                if let Ok(img) = pngio::decode_image(&full) {
                    let png = pngio::encode_png(&img);
                    let bv = add_buffer(&png, None);
                    let img_idx = images_json.len();
                    images_json.push(json!({"bufferView": bv, "mimeType": "image/png", "name": mat.name}));
                    let tex_idx = textures_json.len();
                    textures_json.push(json!({"source": img_idx, "sampler": 0}));
                    if let Some(ti) = tex_index.get(tex_path) {
                        let _ = ti;
                    }
                    m["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index": tex_idx});
                    tex_index.insert(tex_path.clone(), tex_idx);
                }
            }
            materials_json.push(m);
            let i = materials_json.len() - 1;
            mat_index.insert(key, i);
            i
        };

        meshes_json.push(json!({
            "name": part.name,
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_n, "TEXCOORD_0": acc_uv},
                "indices": acc_i,
                "material": mi,
            }]
        }));
        let mesh_idx = meshes_json.len() - 1;
        let mut node = json!({"name": part.name, "mesh": mesh_idx});
        if let Some(t) = part.transform {
            let _ = t;
            // baked geometry already includes transform; node stays identity.
        }
        nodes_json.push(node);
    }

    // lights (KHR_lights_punctual)
    let mut light_defs: Vec<Value> = Vec::new();
    for l in &scene.lights {
        let (ty, extra) = match l.kind {
            LightKind::Point => ("point", json!({})),
            LightKind::Area => ("point", json!({})),
            LightKind::Spot => ("spot", json!({"spot": {"innerConeAngle": 0.2, "outerConeAngle": l.angle_deg.to_radians()}})),
            LightKind::Sun => ("directional", json!({})),
        };
        let mut def = json!({
            "type": ty,
            "name": l.name,
            "color": [srgb_lin(l.color)[0], srgb_lin(l.color)[1], srgb_lin(l.color)[2]],
            "intensity": l.power,
        });
        if let Some(obj) = extra.as_object() {
            for (k, v) in obj {
                def[k] = v.clone();
            }
        }
        light_defs.push(def);
    }
    let light_start = nodes_json.len();
    for (i, l) in scene.lights.iter().enumerate() {
        let dir0 = norm(sub(l.look, l.at));
        let dir = [dir0[0], dir0[2], -dir0[1]];
        let mut node = json!({
            "name": if l.name.is_empty() { format!("light_{i}") } else { l.name.clone() },
            "extensions": {"KHR_lights_punctual": {"light": i}},
        });
        if l.kind == LightKind::Sun {
            node["rotation"] = json!(quat_from_dir(dir));
        } else {
            node["translation"] = json!([l.at[0], l.at[2], -l.at[1]]);
            if l.kind == LightKind::Spot {
                node["rotation"] = json!(quat_from_dir(dir));
            }
        }
        nodes_json.push(node);
    }

    // camera node
    let mut cam_node_idx = None;
    if let Some(cam) = &scene.camera {
        let dir0 = norm(sub(cam.look, cam.at));
        let dir = [dir0[0], dir0[2], -dir0[1]];
        let idx = nodes_json.len();
        nodes_json.push(json!({
            "name": "camera",
            "translation": [cam.at[0], cam.at[2], -cam.at[1]],
            "rotation": quat_from_dir(dir),
            "camera": 0,
        }));
        cam_node_idx = Some(idx);
        let _ = light_start;
    }

    // groups: append group nodes referencing child part nodes by name
    let name_to_node: HashMap<String, usize> = nodes_json
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.get("name").and_then(|v| v.as_str()).map(|s| (s.to_string(), i)))
        .collect();
    let mut root_nodes: Vec<usize> = (0..scene.parts.len())
        .take(nodes_json.len().min(scene.parts.len()))
        .collect();
    // part nodes are the first N nodes (in order), lights/camera after.
    // Rebuild roots: all part nodes not consumed by a group.
    let mut consumed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut group_node_extra: Vec<Value> = Vec::new();
    for g in &scene.groups {
        let mut child_idxs: Vec<usize> = Vec::new();
        for c in &g.children {
            if let Some(&ni) = name_to_node.get(c) {
                child_idxs.push(ni);
                consumed.insert(ni);
            } else {
                // inst copies name_0.. : match prefix
                for (nm, &ni) in &name_to_node {
                    if nm.starts_with(&format!("{c}_")) || nm == c {
                        child_idxs.push(ni);
                        consumed.insert(ni);
                    }
                }
            }
        }
        if child_idxs.is_empty() {
            continue;
        }
        let idx = nodes_json.len() + group_node_extra.len();
        let mut node = json!({"name": g.name, "children": child_idxs});
        if g.pivot != [0.0, 0.0, 0.0] {
            node["translation"] = json!([g.pivot[0], g.pivot[2], -g.pivot[1]]);
        }
        group_node_extra.push(node);
        let _ = idx;
    }
    let group_count = group_node_extra.len();
    nodes_json.extend(group_node_extra);
    let part_node_count = scene.parts.len();
    root_nodes = (0..part_node_count).filter(|i| !consumed.contains(i)).collect();
    let group_root_start = part_node_count + scene.lights.len() + if cam_node_idx.is_some() { 1 } else { 0 };
    for gi in 0..group_count {
        root_nodes.push(group_root_start + gi);
    }
    if let Some(ci) = cam_node_idx {
        root_nodes.push(ci);
    }
    // light nodes as roots too
    for li in 0..scene.lights.len() {
        root_nodes.push(part_node_count + li);
    }

    let mut gltf = json!({
        "asset": {"version": "2.0", "generator": "Blackwall 3D"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": bin.len()}],
    });
    if !images_json.is_empty() {
        gltf["images"] = json!(images_json);
        gltf["textures"] = json!(textures_json);
        gltf["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]);
    }
    if !light_defs.is_empty() {
        gltf["extensionsUsed"] = json!(["KHR_lights_punctual"]);
        gltf["extensions"] = json!({"KHR_lights_punctual": {"lights": light_defs}});
    }
    if let Some(cam) = &scene.camera {
        gltf["cameras"] = json!([{
            "type": "perspective",
            "perspective": {
                "aspectRatio": scene.render_size.0 as f64 / scene.render_size.1.max(1) as f64,
                "yfov": cam.fov_deg.to_radians(),
                "znear": 0.05,
                "zfar": 500.0,
            }
        }]);
    }

    let json_str = serde_json::to_string(&gltf).map_err(|e| e.to_string())?;
    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.clone();
    while bin_padded.len() % 4 != 0 {
        bin_padded.push(0);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin_padded);
    std::fs::write(path, &out).map_err(|e| e.to_string())?;
    Ok(out.len() as u64)
}

pub fn quat_from_dir(dir: V3) -> [f64; 4] {
    // glTF convention: -Z forward, Y up. Build quaternion rotating -Z to dir.
    let forward = norm(dir);
    let zaxis = neg(forward);
    let up_hint = if forward[2].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let xaxis = norm(cross(up_hint, zaxis));
    let yaxis = cross(zaxis, xaxis);
    // rotation matrix columns xaxis, yaxis, zaxis -> quat
    let m00 = xaxis[0];
    let m01 = yaxis[0];
    let m02 = zaxis[0];
    let m10 = xaxis[1];
    let m11 = yaxis[1];
    let m12 = zaxis[1];
    let m20 = xaxis[2];
    let m21 = yaxis[2];
    let m22 = zaxis[2];
    let tr = m00 + m11 + m22;
    let (x, y, z, w) = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let l = (x * x + y * y + z * z + w * w).sqrt().max(1e-12);
    [x / l, y / l, z / l, w / l]
}

pub fn export_obj(scene: &Scene, path: &Path) -> Result<u64, String> {
    let mut s = String::new();
    s.push_str("# Blackwall 3D OBJ (Z-up metres)\n");
    let mut voff = 0usize;
    for part in &scene.parts {
        let mesh = part.baked();
        if mesh.is_empty() {
            continue;
        }
        s.push_str(&format!("o {}\n", part.name.replace(' ', "_")));
        for p in &mesh.pos {
            s.push_str(&format!("v {:.6} {:.6} {:.6}\n", p[0], p[1], p[2]));
        }
        for t in &mesh.tris {
            s.push_str(&format!(
                "f {} {} {}\n",
                t[0] as usize + voff + 1,
                t[1] as usize + voff + 1,
                t[2] as usize + voff + 1
            ));
        }
        voff += mesh.pos.len();
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, &s).map_err(|e| e.to_string())?;
    Ok(s.len() as u64)
}

pub fn export_stl(scene: &Scene, path: &Path) -> Result<u64, String> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"Blackwall3D");
    out.resize(80, 0);
    let mut tris: Vec<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> = Vec::new();
    for part in &scene.parts {
        let mesh = part.baked();
        for t in &mesh.tris {
            let a = mesh.pos[t[0] as usize];
            let b = mesh.pos[t[1] as usize];
            let c = mesh.pos[t[2] as usize];
            let n = norm(cross(sub(b, a), sub(c, a)));
            tris.push((n, a, b, c));
        }
    }
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in &tris {
        for v in [n[0], n[1], n[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]] {
            out.extend_from_slice(&(v as f32).to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, &out).map_err(|e| e.to_string())?;
    Ok(out.len() as u64)
}
