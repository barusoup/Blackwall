//! Procedural PBR texture baking: writes colour + normal + roughness PNGs
//! for a shader kind. Deterministic per seed (offset into noise space).

use crate::material::{fbm, shader_height, shader_tint};
use crate::math3::*;
use crate::pngio::{self, Image};
use std::path::{Path, PathBuf};

pub struct BakedSet {
    pub color: PathBuf,
    pub normal: PathBuf,
    pub roughness: PathBuf,
}

/// Bake a tileable-ish texture set. `kind` matches material shader names
/// (wood, marble, brick, noise, plaster, grass, dirt, voronoi, checker...).
pub fn bake_texture(
    kind: &str,
    out_dir: &Path,
    prefix: &str,
    size: u32,
    base_color: V3,
    seed: f64,
) -> Result<BakedSet, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let size = size.clamp(64, 2048);
    let mut color_img = Image::new(size, size);
    let mut normal_img = Image::new(size, size);
    let mut rough_img = Image::new(size, size);
    let off = [seed * 13.7, seed * 7.9, seed * 3.1];
    let scale = 3.0; // tiles per metre-ish in baked space
    let height_at = |x: f64, y: f64| -> f64 {
        // sample in xz-plane-ish space (u,v,0.37) so textures read as surface maps
        shader_height(kind, [x * scale + off[0], y * scale + off[1], off[2]], 1.0)
    };
    for y in 0..size {
        for x in 0..size {
            let (u, v) = (x as f64 / size as f64, y as f64 / size as f64);
            let h = height_at(u, v);
            let tint = shader_tint(kind, h, base_color);
            color_img.set(
                x,
                y,
                [
                    (tint[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (tint[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (tint[2].clamp(0.0, 1.0) * 255.0) as u8,
                    255,
                ],
            );
            // normal from height gradient
            let e = 1.5 / size as f64;
            let hx = height_at(u + e, v) - height_at(u - e, v);
            let hy = height_at(u, v + e) - height_at(u, v - e);
            let strength = 2.2;
            let n = norm([-hx * strength, -hy * strength, 1.0]);
            normal_img.set(
                x,
                y,
                [
                    ((n[0] * 0.5 + 0.5) * 255.0) as u8,
                    ((n[1] * 0.5 + 0.5) * 255.0) as u8,
                    ((n[2] * 0.5 + 0.5) * 255.0) as u8,
                    255,
                ],
            );
            let r = (0.55 + 0.45 * fbm([u * 9.0 + off[0], v * 9.0 + off[1], off[2]], 3)).clamp(0.05, 1.0);
            let rb = (r * 255.0) as u8;
            rough_img.set(x, y, [rb, rb, rb, 255]);
        }
    }
    let color = out_dir.join(format!("{prefix}_color.png"));
    let normal = out_dir.join(format!("{prefix}_normal.png"));
    let roughness = out_dir.join(format!("{prefix}_rough.png"));
    pngio::write_png(&color_img, &color)?;
    pngio::write_png(&normal_img, &normal)?;
    pngio::write_png(&rough_img, &roughness)?;
    Ok(BakedSet {
        color,
        normal,
        roughness,
    })
}
