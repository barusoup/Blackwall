//! PBR material description + procedural shader evaluation shared by the
//! renderer and the texture baker.

use crate::math3::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    /// sRGB base colour 0..1
    pub color: V3,
    pub metallic: f64,
    pub roughness: f64,
    pub emission: f64,
    pub emission_color: V3,
    pub alpha: f64,
    pub clearcoat: f64,
    /// procedural shader kind: "", "wood", "marble", "brick", "checker",
    /// "stripes", "noise", "voronoi", "plaster", "ripple", "dirt", "grass"
    pub shader: String,
    pub shader_scale: f64,
    pub bump: f64,
    pub rough_var: f64,
    pub texture: Option<String>,
    pub rough_texture: Option<String>,
    pub bump_texture: Option<String>,
    pub texture_scale: f64,
    pub ior: f64,
    pub transmission: f64,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: "default".into(),
            color: [0.7, 0.7, 0.7],
            metallic: 0.0,
            roughness: 0.85,
            emission: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            clearcoat: 0.0,
            shader: String::new(),
            shader_scale: 1.0,
            bump: 0.0,
            rough_var: 0.0,
            texture: None,
            rough_texture: None,
            bump_texture: None,
            texture_scale: 1.0,
            ior: 1.5,
            transmission: 0.0,
        }
    }
}

impl Material {
    pub fn named(name: &str) -> Material {
        let mut m = Material::default();
        m.name = name.to_string();
        match name.to_ascii_lowercase().as_str() {
            "steel" => {
                m.color = [0.62, 0.63, 0.65];
                m.metallic = 1.0;
                m.roughness = 0.32;
            }
            "chrome" => {
                m.color = [0.9, 0.9, 0.92];
                m.metallic = 1.0;
                m.roughness = 0.08;
            }
            "gold" => {
                m.color = [0.95, 0.75, 0.35];
                m.metallic = 1.0;
                m.roughness = 0.28;
            }
            "copper" => {
                m.color = [0.85, 0.5, 0.35];
                m.metallic = 1.0;
                m.roughness = 0.35;
            }
            "plastic" => {
                m.roughness = 0.45;
                m.clearcoat = 0.4;
            }
            "ceramic" => {
                m.color = [0.92, 0.9, 0.86];
                m.roughness = 0.25;
                m.clearcoat = 0.6;
            }
            "porcelain" => {
                m.color = [0.95, 0.94, 0.92];
                m.roughness = 0.18;
                m.clearcoat = 0.8;
            }
            "wood" => {
                m.color = [0.55, 0.38, 0.22];
                m.roughness = 0.75;
                m.shader = "wood".into();
            }
            "marble" => {
                m.color = [0.9, 0.9, 0.88];
                m.roughness = 0.3;
                m.shader = "marble".into();
            }
            "glass" => {
                m.color = [0.9, 0.97, 1.0];
                m.roughness = 0.05;
                m.alpha = 0.25;
                m.transmission = 0.9;
                m.ior = 1.5;
            }
            "water" => {
                m.color = [0.15, 0.35, 0.45];
                m.roughness = 0.08;
                m.alpha = 0.55;
                m.transmission = 0.6;
                m.shader = "ripple".into();
                m.shader_scale = 3.0;
                m.bump = 6.0;
            }
            "mirror" => {
                m.color = [0.95, 0.95, 0.95];
                m.metallic = 1.0;
                m.roughness = 0.03;
            }
            "rubber" => {
                m.color = [0.08, 0.08, 0.09];
                m.roughness = 0.95;
            }
            "neon" => {
                m.emission = 4.0;
                m.emission_color = [1.0, 0.8, 0.4];
            }
            "leaf" | "leaves" | "foliage" => {
                m.color = [0.25, 0.5, 0.2];
                m.roughness = 0.9;
                m.shader = "noise".into();
            }
            "bark" | "trunk" => {
                m.color = [0.35, 0.25, 0.16];
                m.roughness = 1.0;
                m.shader = "wood".into();
                m.bump = 8.0;
            }
            "stone" => {
                m.color = [0.55, 0.53, 0.48];
                m.roughness = 0.95;
                m.shader = "noise".into();
            }
            "skin" => {
                m.color = [0.85, 0.62, 0.48];
                m.roughness = 0.65;
            }
            "fabric" | "cloth" => {
                m.color = [0.5, 0.5, 0.55];
                m.roughness = 1.0;
            }
            "" => {}
            _ => {}
        }
        m
    }

    pub fn known_preset(name: &str) -> bool {
        matches!(
            name.to_ascii_lowercase().as_str(),
            "steel"
                | "chrome"
                | "gold"
                | "copper"
                | "plastic"
                | "ceramic"
                | "porcelain"
                | "wood"
                | "marble"
                | "glass"
                | "water"
                | "mirror"
                | "rubber"
                | "neon"
                | "leaf"
                | "leaves"
                | "foliage"
                | "bark"
                | "trunk"
                | "stone"
                | "skin"
                | "fabric"
                | "cloth"
                | "default"
                | "matte"
                | "metal"
                | "paint"
        )
    }

    pub fn linear_color(&self) -> V3 {
        [
            srgb_to_linear(self.color[0]),
            srgb_to_linear(self.color[1]),
            srgb_to_linear(self.color[2]),
        ]
    }

    pub fn extras_json(&self) -> serde_json::Value {
        let mut map = HashMap::new();
        if !self.shader.is_empty() {
            map.insert("shader".to_string(), serde_json::json!(self.shader));
            map.insert("shader_scale".to_string(), serde_json::json!(self.shader_scale));
            map.insert("bump".to_string(), serde_json::json!(self.bump));
        }
        serde_json::json!(map)
    }
}

// ---------- value noise / fbm / voronoi (deterministic) ----------

fn hash3(x: i32, y: i32, z: i32) -> f64 {
    let mut h = (x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ (z as u32).wrapping_mul(2147483647u32.wrapping_mul(1274126177));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f64) / u32::MAX as f64
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

pub fn value_noise(p: V3) -> f64 {
    let (x, y, z) = (p[0].floor(), p[1].floor(), p[2].floor());
    let (fx, fy, fz) = (p[0] - x, p[1] - y, p[2] - z);
    let (x0, y0, z0) = (x as i32, y as i32, z as i32);
    let mut acc = 0.0;
    let mut corners: Vec<(f64, V3)> = Vec::new();
    for dx in 0..=1 {
        for dy in 0..=1 {
            for dz in 0..=1 {
                let w = (if dx == 0 { 1.0 - fx } else { fx })
                    * (if dy == 0 { 1.0 - fy } else { fy })
                    * (if dz == 0 { 1.0 - fz } else { fz });
                let _ = w;
                let interp_w =
                    smoothstep(if dx == 0 { fx } else { 1.0 - fx });
                let _ = interp_w;
                corners.push((
                    hash3(x0 + dx, y0 + dy, z0 + dz),
                    [dx as f64, dy as f64, dz as f64],
                ));
            }
        }
    }
    // trilinear with smoothstep weights
    let sx = smoothstep(fx);
    let sy = smoothstep(fy);
    let sz = smoothstep(fz);
    let at = |dx: usize, dy: usize, dz: usize| corners[dx * 4 + dy * 2 + dz].0;
    let _ = &mut acc;
    let c000 = at(0, 0, 0);
    let c100 = at(1, 0, 0);
    let c010 = at(0, 1, 0);
    let c110 = at(1, 1, 0);
    let c001 = at(0, 0, 1);
    let c101 = at(1, 0, 1);
    let c011 = at(0, 1, 1);
    let c111 = at(1, 1, 1);
    let x00 = c000 * (1.0 - sx) + c100 * sx;
    let x10 = c010 * (1.0 - sx) + c110 * sx;
    let x01 = c001 * (1.0 - sx) + c101 * sx;
    let x11 = c011 * (1.0 - sx) + c111 * sx;
    let y0 = x00 * (1.0 - sy) + x10 * sy;
    let y1 = x01 * (1.0 - sy) + x11 * sy;
    y0 * (1.0 - sz) + y1 * sz
}

pub fn fbm(p: V3, octaves: usize) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut pp = p;
    let mut norm_sum = 0.0;
    for _ in 0..octaves.max(1) {
        sum += amp * value_noise(pp);
        norm_sum += amp;
        pp = scale(pp, 2.03);
        pp = add(pp, [11.3, 7.7, 5.1]);
        amp *= 0.5;
    }
    sum / norm_sum.max(1e-9)
}

pub fn voronoi(p: V3) -> (f64, f64) {
    // returns (F1, F2-F1)
    let (x, y, z) = (p[0].floor(), p[1].floor(), p[2].floor());
    let (x0, y0, z0) = (x as i32, y as i32, z as i32);
    let mut f1 = f64::INFINITY;
    let mut f2 = f64::INFINITY;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                let cx = x0 + dx;
                let cy = y0 + dy;
                let cz = z0 + dz;
                let fp = [
                    cx as f64
                        + hash3(cx, cy, cz)
                    ,
                    cy as f64 + hash3(cy, cz, cx + 91),
                    cz as f64 + hash3(cz, cx, cy + 57),
                ];
                let d = dist(p, fp);
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f1, f2 - f1)
}

/// Height field (0..~1) for a procedural shader at object-space position `p`.
pub fn shader_height(kind: &str, p: V3, sc: f64) -> f64 {
    let s = sc.max(0.001);
    let q = crate::math3::scale(p, s);
    match kind {
        "wood" => {
            let warp = fbm(crate::math3::scale(q, 1.4), 4);
            let rings = q[0] * 2.0 + q[1] * 0.7 + warp * 5.0;
            let v = 0.5 + 0.5 * (rings * std::f64::consts::PI).sin();
            0.22 + 0.56 * v + 0.22 * fbm(crate::math3::scale(q, 2.5), 3)
        }
        "marble" => {
            let v = (q[0] * 1.7 + q[1] * 1.3 + q[2] * 0.9 + fbm(crate::math3::scale(q, 1.6), 4) * 5.0).sin();
            0.5 + 0.5 * v
        }
        "brick" => {
            // bricks in the (x,z) plane, extruded along y; also (y,z) faces differ — acceptable planar pattern
            let (u, vv) = (q[0] * 2.0, q[2] * 2.0);
            let row = vv.floor();
            let off = if (row as i32) % 2 == 0 { 0.0 } else { 0.5 };
            let fu = (u + off).fract();
            let fv = vv.fract();
            let mortar = fu < 0.09 || fv < 0.12;
            let tone = 0.75 + 0.35 * hash3(u.floor() as i32 + off as i32 * 7, row as i32, 3);
            if mortar {
                0.25
            } else {
                tone
            }
        }
        "checker" => {
            let c = (q[0].floor() + q[1].floor() + q[2].floor()) as i32;
            if c.rem_euclid(2) == 0 {
                1.0
            } else {
                0.15
            }
        }
        "stripes" => {
            if (q[0] * 2.0).fract() < 0.5 {
                1.0
            } else {
                0.3
            }
        }
        "voronoi" | "cells" => {
            let (f1, edge) = voronoi(crate::math3::scale(q, 1.5));
            let _ = f1;
            (edge * 2.5).clamp(0.0, 1.0)
        }
        "ripple" | "water" => {
            let w = (q[0] * 3.1).sin() * 0.4
                + (q[1] * 2.7).sin() * 0.35
                + ((q[0] + q[1]) * 4.3).sin() * 0.25;
            0.5 + 0.5 * w
        }
        "dirt" | "wear" => fbm(crate::math3::scale(q, 2.0), 4),
        "grass" => fbm(crate::math3::scale(q, 6.0), 3) * 0.6 + 0.4 * value_noise(crate::math3::scale(q, 18.0)),
        "plaster" => fbm(q, 4),
        "noise" => fbm(q, 4),
        _ => fbm(q, 3),
    }
}

/// Albedo multiplier (linear-space-ish tint) for shader kinds: returns RGB
/// multiplier applied to the material colour.
pub fn shader_tint(kind: &str, h: f64, base: V3) -> V3 {
    match kind {
        "wood" => {
            let dark = scale(base, 0.62);
            lerp(dark, base, 0.45 + 0.55 * h)
        }
        "marble" => {
            // white stone with grey veins
            let vein = (h - 0.5).abs();
            let grey = 1.0 - (0.55 * (1.0 - (vein * 6.0).clamp(0.0, 1.0)));
            scale(base, grey)
        }
        "brick" => scale(base, 0.35 + 0.75 * h),
        "checker" => {
            if h > 0.5 {
                [1.0, 1.0, 1.0]
            } else {
                scale(base, 0.25)
            }
        }
        "stripes" => {
            if h > 0.5 {
                [1.0, 1.0, 1.0]
            } else {
                scale(base, 0.3)
            }
        }
        "dirt" | "wear" => lerp(scale(base, 0.45), base, h),
        "ripple" | "water" => scale(base, 0.8 + 0.35 * h),
        "grass" => lerp([0.12, 0.25, 0.05], [0.35, 0.55, 0.15], h),
        _ => scale(base, 0.55 + 0.7 * h),
    }
}
