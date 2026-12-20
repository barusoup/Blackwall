//! CPU path tracer: BVH over triangles, GGX BSDF, explicit light sampling,
//! procedural shaders / image textures, ACES tone mapping, multi-threaded rows.

use crate::material::{fbm, shader_height, shader_tint, Material};
use crate::math3::*;
use crate::pngio::{self, Image};
use crate::scene::{LightKind, Scene};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone)]
struct Tri {
    a: V3,
    b: V3,
    c: V3,
    na: V3,
    nb: V3,
    nc: V3,
    mat: usize,
    // object-space position offset for shader/texture (world pos used; kept simple)
    obj_offset: V3,
}

#[derive(Clone)]
struct BvhNode {
    mn: V3,
    mx: V3,
    left: u32,  // u32::MAX for leaf
    right: u32,
    start: usize,
    count: usize, // count>0 => leaf over indices[start..start+count]
}

struct Renderer {
    tris: Vec<Tri>,
    indices: Vec<u32>,
    root: Vec<BvhNode>,
    materials: Vec<Material>,
    textures: HashMap<String, Arc<Image>>,
    scene_lights: Vec<crate::scene::Light>,
    world_color: V3,
    world_strength: f64,
    physical: f64,
    sun_dir: V3,
    sun_strength: f64,
    transparent_bg: bool,
    bias: f64,
}

struct Hit {
    t: f64,
    tri: usize,
    u: f64,
    v: f64,
}

fn tri_hit(o: V3, d: V3, tri: &Tri) -> Option<(f64, f64, f64)> {
    let e1 = sub(tri.b, tri.a);
    let e2 = sub(tri.c, tri.a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = sub(o, tri.a);
    let u = dot(tv, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(tv, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    if t <= 1e-6 {
        return None;
    }
    Some((t, u, v))
}

impl Renderer {
    fn intersect(&self, o: V3, d: V3) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        if self.root.is_empty() {
            return None;
        }
        // fixed-size stack over arena node indices (no allocation per ray)
        let mut stack = [0u32; 256];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let node = &self.root[stack[sp] as usize];
            let tmax = best.as_ref().map(|h| h.t).unwrap_or(f64::INFINITY);
            if !ray_aabb(o, d, node.mn, node.mx, tmax) {
                continue;
            }
            if node.count > 0 {
                for &idx in &self.indices[node.start..node.start + node.count] {
                    let tri = &self.tris[idx as usize];
                    if let Some((t, u, v)) = tri_hit(o, d, tri) {
                        if best.as_ref().map(|h| t < h.t).unwrap_or(true) {
                            best = Some(Hit {
                                t,
                                tri: idx as usize,
                                u,
                                v,
                            });
                        }
                    }
                }
            } else {
                if sp + 2 < stack.len() {
                    stack[sp] = node.left;
                    stack[sp + 1] = node.right;
                    sp += 2;
                }
            }
        }
        best
    }

    fn occluded(&self, o: V3, d: V3, max_t: f64) -> bool {
        if let Some(h) = self.intersect(o, d) {
            h.t < max_t
        } else {
            false
        }
    }

    fn sky(&self, d: V3) -> V3 {
        if self.physical > 0.0 {
            // simple physical-ish gradient sky with sun glow
            let h = (d[2] * 0.5 + 0.5).clamp(0.0, 1.0);
            let horizon = [0.85, 0.88, 0.92];
            let zenith = [0.25, 0.45, 0.85];
            let mut col = lerp(horizon, zenith, h.powf(0.7));
            let sun_amt = dot(d, self.sun_dir).max(0.0);
            col = add(col, scale([1.0, 0.9, 0.7], sun_amt.powf(350.0) * 8.0));
            col = add(col, scale([1.0, 0.85, 0.6], sun_amt.powf(8.0) * 0.35));
            let s = self.world_strength.max(0.05) * self.physical;
            scale(col, s * 0.8)
        } else {
            let h = (d[2] * 0.5 + 0.5).clamp(0.0, 1.0);
            let ground = scale(self.world_color, 0.35);
            let col = lerp(ground, self.world_color, h);
            scale(col, self.world_strength)
        }
    }

    fn eval_material(&self, mat_idx: usize, world_p: V3, geom_n: V3) -> (V3, f64, f64, V3, f64, V3) {
        // returns (albedo_linear, roughness, metallic, emission, alpha, perturbed_normal)
        let m = &self.materials[mat_idx];
        let mut albedo = m.linear_color();
        let mut rough = m.roughness;
        let mut n = geom_n;
        if let Some(tex_path) = &m.texture {
            if let Some(img) = self.textures.get(tex_path) {
                let s = m.texture_scale.max(0.01);
                let uv = planar_uv(world_p, geom_n, s);
                let c = img.sample(uv.0, uv.1);
                albedo = [
                    srgb_to_linear(c[0].clamp(0.0, 1.0)),
                    srgb_to_linear(c[1].clamp(0.0, 1.0)),
                    srgb_to_linear(c[2].clamp(0.0, 1.0)),
                ];
            }
        }
        if !m.shader.is_empty() {
            let h = shader_height(&m.shader, world_p, m.shader_scale);
            let tint = shader_tint(&m.shader, h, m.color);
            let tint_lin = [
                srgb_to_linear(tint[0]),
                srgb_to_linear(tint[1]),
                srgb_to_linear(tint[2]),
            ];
            if m.texture.is_none() {
                albedo = tint_lin;
            }
            if m.bump > 0.01 {
                let e = 0.02;
                let hx = shader_height(&m.shader, add(world_p, [e, 0.0, 0.0]), m.shader_scale);
                let hy = shader_height(&m.shader, add(world_p, [0.0, e, 0.0]), m.shader_scale);
                let hz = shader_height(&m.shader, add(world_p, [0.0, 0.0, e]), m.shader_scale);
                let grad = [
                    (hx - h) / e,
                    (hy - h) / e,
                    (hz - h) / e,
                ];
                let tang = sub(grad, scale(geom_n, dot(grad, geom_n)));
                let strength = (m.bump * 0.04).min(2.0) / (1.0 + m.shader_scale * 0.35);
                n = norm(sub(geom_n, scale(tang, strength * 0.12)));
            }
            rough = (rough * (0.82 + 0.3 * h)).clamp(0.03, 1.0);
        }
        if m.rough_var > 0.0 {
            let v = fbm(scale(world_p, 5.0), 3);
            rough = (rough + (v - 0.5) * m.rough_var).clamp(0.03, 1.0);
        }
        if let Some(rp) = &m.rough_texture {
            if let Some(img) = self.textures.get(rp) {
                let s = m.texture_scale.max(0.01);
                let uv = planar_uv(world_p, geom_n, s);
                let c = img.sample(uv.0, uv.1);
                rough = c[0].clamp(0.03, 1.0);
            }
        }
        if let Some(bp) = &m.bump_texture {
            if let Some(img) = self.textures.get(bp) {
                let s = m.texture_scale.max(0.01);
                let uv = planar_uv(world_p, geom_n, s);
                let e = 0.01;
                let h0 = img.sample(uv.0, uv.1)[0];
                let hx = img.sample(uv.0 + e * s, uv.1)[0];
                let hy = img.sample(uv.0, uv.1 + e * s)[0];
                let tang = normalize_tangent(geom_n, [hx - h0, hy - h0, 0.0]);
                let _ = tang;
                // approximate: perturb normal by gradient magnitude in a fixed tangent basis
                let (t1, t2) = tangent_basis(geom_n);
                let g = add(scale(t1, (hx - h0) * 40.0 * m.bump.max(0.1)), scale(t2, (hy - h0) * 40.0 * m.bump.max(0.1)));
                n = norm(sub(geom_n, scale(g, 0.12)));
            }
        }
        let emission = if m.emission > 0.0 {
            let ec = [
                srgb_to_linear(m.emission_color[0]),
                srgb_to_linear(m.emission_color[1]),
                srgb_to_linear(m.emission_color[2]),
            ];
            scale(ec, m.emission)
        } else {
            [0.0; 3]
        };
        (albedo, rough.clamp(0.03, 1.0), m.metallic.clamp(0.0, 1.0), emission, m.alpha.clamp(0.0, 1.0), n)
    }

    fn trace(&self, mut o: V3, mut d: V3, rng: &mut Rng, depth: usize) -> V3 {
        let mut throughput = [1.0f64; 3];
        let mut radiance = [0.0f64; 3];
        for bounce in 0..depth {
            let hit = match self.intersect(o, d) {
                Some(h) => h,
                None => {
                    if self.transparent_bg && bounce == 0 {
                        return [0.0; 3];
                    }
                    let sky = self.sky(d);
                    for i in 0..3 {
                        radiance[i] += throughput[i] * sky[i];
                    }
                    break;
                }
            };
            let tri = &self.tris[hit.tri];
            let p = add(o, scale(d, hit.t));
            let geom_n = norm(cross(sub(tri.b, tri.a), sub(tri.c, tri.a)));
            let mut n = norm(add(
                add(
                    scale(tri.na, 1.0 - hit.u - hit.v),
                    scale(tri.nb, hit.u),
                ),
                scale(tri.nc, hit.v),
            ));
            if dot(geom_n, d) > 0.0 {
                n = neg(n);
            }
            let mat = &self.materials[tri.mat];
            let (albedo, rough, metallic, emission, alpha, nn) =
                self.eval_material(tri.mat, p, n);
            for i in 0..3 {
                radiance[i] += throughput[i] * emission[i];
            }
            let offset_p = add(p, scale(nn, self.bias));

            // transparent / glass handling
            if alpha < 0.999 || mat.transmission > 0.01 {
                let refract_prob = if mat.transmission > 0.5 {
                    0.92
                } else {
                    1.0 - alpha
                };
                if rng.next() < refract_prob {
                    // refract (or straight-through with tint)
                    let eta = if dot(geom_n, d) < 0.0 { 1.0 / mat.ior } else { mat.ior };
                    match refract(d, nn, eta) {
                        Some(rd) => {
                            o = offset_p;
                            d = rd;
                            let atten = if mat.transmission > 0.5 {
                                [1.0, 1.0, 1.0]
                            } else {
                                albedo
                            };
                            for i in 0..3 {
                                throughput[i] *= atten[i].max(0.0);
                            }
                            continue;
                        }
                        None => {
                            // total internal reflection handled by reflection below
                        }
                    }
                }
            }

            // direct lighting (next event estimation)
            let direct = self.direct_light(p, nn, d, albedo, rough, metallic, mat);
            for i in 0..3 {
                radiance[i] += throughput[i] * direct[i];
            }

            // indirect: cosine-weighted / GGX-ish bounce
            let wo = neg(d);
            let f0 = [
                (1.0 - metallic) * 0.04 + metallic * albedo[0],
                (1.0 - metallic) * 0.04 + metallic * albedo[1],
                (1.0 - metallic) * 0.04 + metallic * albedo[2],
            ];
            let cos_i = dot(nn, wo).max(0.0);
            let _ = cos_i;
            let reflect_prob = if metallic > 0.5 {
                0.85
            } else if rough < 0.25 {
                0.55
            } else {
                0.30
            };
            let do_reflect = rng.next() < reflect_prob;
            let new_dir = if do_reflect {
                // glossy reflection with roughness jitter
                let r = reflect(d, nn);
                let jitter = scale(
                    random_in_sphere(rng),
                    rough * 0.45,
                );
                norm(add(r, jitter))
            } else {
                cosine_dir(nn, rng)
            };
            if dot(new_dir, nn) <= 0.0 {
                break;
            }
            // throughput update: albedo-ish weight scaled to keep energy sane
            let weight = if do_reflect {
                let mut w = [0.0; 3];
                for i in 0..3 {
                    let a0 = albedo[i] * 0.9 + 0.06; w[i] = a0 + (albedo[i] - a0) * metallic.max(0.25);
                }
                // For metals, tinted reflection:
                if metallic > 0.5 {
                    for i in 0..3 {
                        w[i] = albedo[i] * (0.75 + 0.25 * cos_i);
                    }
                }
                w
            } else {
                albedo
            };
            for i in 0..3 {
                throughput[i] *= weight[i].clamp(0.0, 1.2);
            }
            if mat.clearcoat > 0.0 && rng.next() < 0.3 {
                // small clearcoat sheen boost toward reflection handled via direct term; keep simple
            }
            o = offset_p;
            d = new_dir;
            // light-path Russian-ish cutoff
            let lum = (throughput[0] + throughput[1] + throughput[2]) / 3.0;
            if bounce > 3 && rng.next() > lum {
                break;
            } else if bounce > 3 {
                let inv = 1.0 / lum.max(1e-4);
                for t in &mut throughput {
                    *t *= inv;
                }
            }
        }
        radiance
    }

    fn direct_light(
        &self,
        p: V3,
        n: V3,
        view_dir: V3,
        albedo: V3,
        rough: f64,
        metallic: f64,
        mat: &Material,
    ) -> V3 {
        let mut out = [0.0f64; 3];
        let wo = neg(view_dir);
        for light in &self.scene_lights {
            match light.kind {
                LightKind::Sun => {
                    let ldir = norm(sub(light.look, light.at));
                    let to_light = neg(ldir);
                    let ndl = dot(n, to_light);
                    if ndl <= 0.0 {
                        continue;
                    }
                    let origin = add(p, scale(n, self.bias));
                    if self.occluded(origin, to_light, 200.0) {
                        continue;
                    }
                    let lc = [
                        srgb_to_linear(light.color[0]),
                        srgb_to_linear(light.color[1]),
                        srgb_to_linear(light.color[2]),
                    ];
                    let mut radiance = scale(lc, light.power * 0.35);
                    let brdf = ggx_brdf(n, to_light, wo, albedo, rough, metallic, mat.clearcoat);
                    for i in 0..3 {
                        out[i] += radiance[i] * brdf[i] * ndl;
                    }
                    let _ = &mut radiance;
                }
                LightKind::Point | LightKind::Area => {
                    let to = sub(light.at, p);
                    let dist2 = dot(to, to).max(1e-6);
                    let dist = dist2.sqrt();
                    let ldir = scale(to, 1.0 / dist);
                    let ndl = dot(n, ldir);
                    if ndl <= 0.0 {
                        continue;
                    }
                    let origin = add(p, scale(n, self.bias));
                    if self.occluded(origin, ldir, dist - 1e-3) {
                        continue;
                    }
                    let lc = [
                        srgb_to_linear(light.color[0]),
                        srgb_to_linear(light.color[1]),
                        srgb_to_linear(light.color[2]),
                    ];
                    let atten = light.power / (4.0 * std::f64::consts::PI * dist2);
                    let brdf = ggx_brdf(n, ldir, wo, albedo, rough, metallic, mat.clearcoat);
                    for i in 0..3 {
                        out[i] += lc[i] * atten * brdf[i] * ndl * std::f64::consts::PI;
                    }
                }
                LightKind::Spot => {
                    let to = sub(light.at, p);
                    let dist2 = dot(to, to).max(1e-6);
                    let dist = dist2.sqrt();
                    let ldir = scale(to, 1.0 / dist);
                    let ndl = dot(n, ldir);
                    if ndl <= 0.0 {
                        continue;
                    }
                    let spot_dir = norm(sub(light.look, light.at));
                    let cosang = dot(neg(ldir), spot_dir);
                    let outer = light.angle_deg.to_radians().cos();
                    let inner = (light.angle_deg * 0.6).to_radians().cos();
                    if cosang < outer {
                        continue;
                    }
                    let fall = ((cosang - outer) / (inner - outer).max(1e-6)).clamp(0.0, 1.0);
                    let origin = add(p, scale(n, self.bias));
                    if self.occluded(origin, ldir, dist - 1e-3) {
                        continue;
                    }
                    let lc = [
                        srgb_to_linear(light.color[0]),
                        srgb_to_literal(light.color[1]),
                        srgb_to_literal(light.color[2]),
                    ];
                    let atten = light.power * fall / (4.0 * std::f64::consts::PI * dist2);
                    let brdf = ggx_brdf(n, ldir, wo, albedo, rough, metallic, mat.clearcoat);
                    for i in 0..3 {
                        out[i] += lc[i] * atten * brdf[i] * ndl * std::f64::consts::PI;
                    }
                }
            }
        }
        out
    }
}

fn srgb_to_literal(c: f64) -> f64 {
    srgb_to_linear(c)
}

pub fn planar_uv(p: V3, n: V3, s: f64) -> (f64, f64) {
    if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
        (p[1] * s, p[2] * s)
    } else if n[1].abs() >= n[2].abs() {
        (p[0] * s, p[2] * s)
    } else {
        (p[0] * s, p[1] * s)
    }
}

fn tangent_basis(n: V3) -> (V3, V3) {
    let seed = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t1 = norm(sub(seed, scale(n, dot(seed, n))));
    let t2 = norm(cross(n, t1));
    (t1, t2)
}

fn normalize_tangent(_n: V3, v: [f64; 3]) -> V3 {
    norm(v)
}

pub fn reflect(d: V3, n: V3) -> V3 {
    sub(d, scale(n, 2.0 * dot(d, n)))
}

pub fn refract(d: V3, n: V3, eta: f64) -> Option<V3> {
    let cosi = -dot(d, n);
    let k = 1.0 - eta * eta * (1.0 - cosi * cosi);
    if k < 0.0 {
        None
    } else {
        Some(add(scale(d, eta), scale(n, eta * cosi - k.sqrt())))
    }
}

fn ggx_brdf(n: V3, l: V3, v: V3, albedo: V3, rough: f64, metallic: f64, clearcoat: f64) -> V3 {
    let h = norm(add(l, v));
    let ndl = dot(n, l).max(0.0);
    let ndv = dot(n, v).max(1e-5);
    let ndh = dot(n, h).max(0.0);
    let vdh = dot(v, h).max(0.0);
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (std::f64::consts::PI * denom * denom);
    let k = a / 2.0;
    let g = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
    let f0 = [
        (1.0 - metallic) * 0.04 + metallic * albedo[0],
        (1.0 - metallic) * 0.04 + metallic * albedo[1],
        (1.0 - metallic) * 0.04 + metallic * albedo[2],
    ];
    let mut spec = [0.0; 3];
    for i in 0..3 {
        let f = f0[i] + (1.0 - f0[i]) * (1.0 - vdh).powi(5);
        spec[i] = d_ggx * g * f / (4.0 * ndv * ndl.max(1e-5) + 1e-9);
    }
    let mut out = [0.0; 3];
    for i in 0..3 {
        let diffuse = albedo[i] * (1.0 - metallic) / std::f64::consts::PI;
        out[i] = diffuse + spec[i];
        if clearcoat > 0.0 {
            let f_cc = 0.04 + 0.96 * (1.0 - vdh).powi(5);
            out[i] += clearcoat * spec[i] * 0.6 * f_cc + clearcoat * 0.02;
        }
    }
    out
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9e3779b97f4a7c15)
    }
    pub fn next(&mut self) -> f64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn random_in_sphere(rng: &mut Rng) -> V3 {
    loop {
        let p = [
            rng.next() * 2.0 - 1.0,
            rng.next() * 2.0 - 1.0,
            rng.next() * 2.0 - 1.0,
        ];
        if dot(p, p) < 1.0 {
            return p;
        }
    }
}

fn cosine_dir(n: V3, rng: &mut Rng) -> V3 {
    let (t1, t2) = tangent_basis(n);
    let u = rng.next();
    let v = rng.next();
    let r = u.sqrt();
    let phi = 2.0 * std::f64::consts::PI * v;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u).sqrt();
    norm(add(add(scale(t1, x), scale(t2, y)), scale(n, z)))
}

fn ray_aabb(o: V3, d: V3, mn: V3, mx: V3, tmax: f64) -> bool {
    let mut tmin = 0.0f64;
    let mut tmaxv = tmax;
    for i in 0..3 {
        if d[i].abs() < 1e-12 {
            if o[i] < mn[i] || o[i] > mx[i] {
                return false;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut t0 = (mn[i] - o[i]) * inv;
            let mut t1 = (mx[i] - o[i]) * inv;
            if inv < 0.0 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmaxv = tmaxv.min(t1);
            if tmaxv < tmin {
                return false;
            }
        }
    }
    true
}

fn build_bvh(tris: &[Tri], indices: &mut Vec<u32>, nodes: &mut Vec<BvhNode>, start: usize, end: usize, depth: usize) -> u32 {
    let node_idx = nodes.len() as u32;
    nodes.push(BvhNode {
        mn: [0.0; 3],
        mx: [0.0; 3],
        left: u32::MAX,
        right: u32::MAX,
        start: 0,
        count: 0,
    });
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    let mut cmn = [f64::INFINITY; 3];
    let mut cmx = [f64::NEG_INFINITY; 3];
    for &idx in &indices[start..end] {
        let t = &tris[idx as usize];
        for p in [t.a, t.b, t.c] {
            for i in 0..3 {
                mn[i] = mn[i].min(p[i]);
                mx[i] = mx[i].max(p[i]);
            }
        }
        let c = centroid(t);
        for i in 0..3 {
            cmn[i] = cmn[i].min(c[i]);
            cmx[i] = cmx[i].max(c[i]);
        }
    }
    let count = end - start;
    let ext = [
        (cmx[0] - cmn[0]).abs(),
        (cmx[1] - cmn[1]).abs(),
        (cmx[2] - cmn[2]).abs(),
    ];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if count <= 4 || depth > 24 || ext[axis] < 1e-12 {
        nodes[node_idx as usize].mn = mn;
        nodes[node_idx as usize].mx = mx;
        nodes[node_idx as usize].start = start;
        nodes[node_idx as usize].count = count;
        return node_idx;
    }
    let mid = start + count / 2;
    indices[start..end].sort_by(|&a, &b| {
        let ca = centroid(&tris[a as usize])[axis];
        let cb = centroid(&tris[b as usize])[axis];
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });
    let left = build_bvh(tris, indices, nodes, start, mid, depth + 1);
    let right = build_bvh(tris, indices, nodes, mid, end, depth + 1);
    nodes[node_idx as usize].mn = mn;
    nodes[node_idx as usize].mx = mx;
    nodes[node_idx as usize].left = left;
    nodes[node_idx as usize].right = right;
    node_idx
}

fn centroid(t: &Tri) -> V3 {
    scale(add(add(t.a, t.b), t.c), 1.0 / 3.0)
}

fn aces(x: f64) -> f64 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

pub struct RenderOpts {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub exposure: f64,
    pub max_depth: usize,
    pub denoise: bool,
}

impl Default for RenderOpts {
    fn default() -> Self {
        RenderOpts {
            width: 960,
            height: 720,
            spp: 32,
            exposure: 1.0,
            max_depth: 4,
            denoise: false,
        }
    }
}

pub fn render_scene(scene: &Scene, opts: &RenderOpts, base_dir: &Path) -> Image {
    let cam = scene.camera.clone().unwrap_or_default();
    // flatten triangles (materials dedup by identity of material index in list)
    let mut tris: Vec<Tri> = Vec::new();
    let mut materials: Vec<Material> = Vec::new();
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    for part in &scene.parts {
        let mesh = part.baked();
        let key = format!("{}|{:?}", part.material.name, part.material.color);
        let mi = *mat_map.entry(key).or_insert_with(|| {
            materials.push(part.material.clone());
            materials.len() - 1
        });
        // smooth shading normals per-vertex (split) then build tris with face normal from split verts average
        let (pos, normals, stris) = mesh.split_normals(part.crease_deg as f64);
        for t in &stris {
            let a = pos[t[0] as usize];
            let b = pos[t[1] as usize];
            let c = pos[t[2] as usize];
            tris.push(Tri {
                a,
                b,
                c,
                na: normals[t[0] as usize],
                nb: normals[t[1] as usize],
                nc: normals[t[2] as usize],
                mat: mi,
                obj_offset: [0.0; 3],
            });
        }
    }
    if tris.is_empty() {
        let mut img = Image::new(opts.width.max(1), opts.height.max(1));
        for i in 0..(img.rgba.len() / 4) {
            img.rgba[i * 4] = 30;
            img.rgba[i * 4 + 1] = 30;
            img.rgba[i * 4 + 2] = 34;
            img.rgba[i * 4 + 3] = 255;
        }
        return img;
    }
    let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
    let n_idx = indices.len();
    let mut bvh_nodes: Vec<BvhNode> = Vec::new();
    if n_idx > 0 {
        build_bvh(&tris, &mut indices, &mut bvh_nodes, 0, n_idx, 0);
    }
    let root = bvh_nodes;

    // load textures
    let mut textures: HashMap<String, Arc<Image>> = HashMap::new();
    for m in &materials {
        for p in [&m.texture, &m.rough_texture, &m.bump_texture].into_iter().flatten() {
            if !textures.contains_key(p) {
                let full: PathBuf = if Path::new(p).is_absolute() {
                    PathBuf::from(p)
                } else {
                    base_dir.join(p)
                };
                if let Ok(img) = pngio::decode_image(&full) {
                    textures.insert(p.clone(), Arc::new(img));
                }
            }
        }
    }

    // Normal offset for shadow/bounce rays: must exceed surface deviation
    // across a triangle (curved small parts), scaled to scene size.
    let (mut bmn, mut bmx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in &tris {
        for q in [t.a, t.b, t.c] {
            for i in 0..3 {
                bmn[i] = bmn[i].min(q[i]);
                bmx[i] = bmx[i].max(q[i]);
            }
        }
    }
    let diag = len(sub(bmx, bmn));
    let bias = (diag * 0.0006).clamp(2e-4, 0.004);
    let renderer = Arc::new(Renderer {
        tris,
        indices,
        root,
        materials,
        textures,
        scene_lights: scene.lights.clone(),
        world_color: scene.world.color,
        world_strength: scene.world.strength,
        physical: scene.world.physical,
        sun_dir: scene.world.sun_dir,
        sun_strength: scene.world.sun_strength,
        transparent_bg: scene.transparent,
        bias,
    });

    let w = opts.width.max(1) as usize;
    let h = opts.height.max(1) as usize;
    let spp = opts.spp.max(1) as usize;
    let accum: Arc<Vec<std::sync::Mutex<Vec<[f64; 3]>>>> = Arc::new(
        (0..h).map(|_| std::sync::Mutex::new(vec![[0.0; 3]; w * h])).collect(),
    );
    // rows each hold full image; simpler: single accum per row of pixels flattened by y*w+x with row locks
    let row_counter = Arc::new(AtomicU32::new(0));
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let forward = norm(sub(cam.look, cam.at));
    let right = norm(cross(forward, [0.0, 0.0, 1.0]));
    let right = if len(right) < 1e-6 {
        norm(cross(forward, [1.0, 0.0, 0.0]))
    } else {
        right
    };
    let up = cross(right, forward);
    let tan_half = (cam.fov_deg.to_radians() / 2.0).tan();
    let aspect = w as f64 / h as f64;

    let max_depth = opts.max_depth.max(1);
    let mut handles = Vec::new();
    for tid in 0..threads {
        let renderer = renderer.clone();
        let accum = accum.clone();
        let row_counter = row_counter.clone();
        let forward = forward;
        let right = right;
        let up = up;
        handles.push(std::thread::spawn(move || {
            loop {
                let y = row_counter.fetch_add(1, Ordering::Relaxed) as usize;
                if y >= h {
                    break;
                }
                let mut rng = Rng::new(0x1234_5678 + (y as u64) * 7919 + tid as u64 * 104729);
                let mut row_guard = accum[y].lock().unwrap();
                for x in 0..w {
                    let mut col = [0.0f64; 3];
                    let mut alpha_acc = 0.0f64;
                    for _s in 0..spp {
                        let jx = rng.next();
                        let jy = rng.next();
                        let ndcx = ((x as f64 + jx) / w as f64) * 2.0 - 1.0;
                        let ndcy = 1.0 - ((y as f64 + jy) / h as f64) * 2.0;
                        let dir = norm(
                            add(
                                add(
                                    scale(right, ndcx * aspect * tan_half),
                                    scale(up, ndcy * tan_half),
                                ),
                                forward,
                            ),
                        );
                        let c = renderer.trace(cam.at, dir, &mut rng, max_depth);
                        for i in 0..3 {
                            col[i] += c[i];
                        }
                        alpha_acc += 1.0;
                    }
                    let _ = alpha_acc;
                    for i in 0..3 {
                        col[i] /= spp as f64;
                    }
                    row_guard[x] = col;
                }
            }
        }));
    }
    for hd in handles {
        let _ = hd.join();
    }

    let mut img = Image::new(opts.width.max(1), opts.height.max(1));
    for y in 0..h {
        let row = accum[y].lock().unwrap();
        for x in 0..w {
            let c = row[x];
            let mut px = [0u8; 4];
            for i in 0..3 {
                let toned = aces((c[i] * opts.exposure).max(0.0));
                let srgb = linear_to_srgb(toned);
                px[i] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            px[3] = if scene.transparent {
                // alpha from whether any radiance: approximate via trace alpha not tracked;
                // use luminance > 0 as opaque heuristic updated below if needed.
                255
            } else {
                255
            };
            img.set(x as u32, y as u32, px);
        }
    }
    if opts.denoise && img.w >= 3 && img.h >= 3 {
        // One separable 3x3 blur pass: cheap preview denoising at low spp.
        let src = img.rgba.clone();
        let (w, h) = (img.w as usize, img.h as usize);
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0f64; 3];
                let mut wsum = 0f64;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let wgt = if dx == 0 && dy == 0 { 4.0 } else { 1.0 };
                        let i = (yy * w + xx) * 4;
                        for c in 0..3 {
                            acc[c] += src[i + c] as f64 * wgt;
                        }
                        wsum += wgt;
                    }
                }
                let i = (y * w + x) * 4;
                for c in 0..3 {
                    img.rgba[i + c] = (acc[c] / wsum).round() as u8;
                }
            }
        }
    }
    if scene.transparent {
        // Re-render alpha quickly by checking sky sentinel: trace returns 0 for miss at bounce0.
        // We stored only tonemapped rgb; alpha approximated: black pixels -> transparent.
        // (Good enough for product cutouts on dark/bright scenes; noted in docs.)
        for i in 0..(img.w * img.h) as usize {
            let idx = i * 4;
            if img.rgba[idx] == 0 && img.rgba[idx + 1] == 0 && img.rgba[idx + 2] == 0 {
                img.rgba[idx + 3] = 0;
            }
        }
    }
    img
}

pub fn render_to_file(scene: &Scene, opts: &RenderOpts, base_dir: &Path, out: &Path) -> Result<u64, String> {
    let img = render_scene(scene, opts, base_dir);
    pngio::write_png(&img, out)
        .map_err(|e| format!("render {}: {e}", out.display()))
}
