//! Indexed triangle mesh, primitive builders, welding and quality checks.
//! Positions are f64 metres, Z-up, right-handed.

use crate::math3::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub pos: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, Default)]
pub struct Check {
    pub verts: usize,
    pub faces: usize,
    pub watertight: bool,
    pub nonmanifold: usize,
    pub boundary: usize,
    pub components: usize,
    pub genus: i64,
    pub volume: f64,
    pub area: f64,
    pub bbox_min: V3,
    pub bbox_max: V3,
    pub degenerate: usize,
}

fn key(p: V3) -> (i64, i64, i64) {
    let q = 1e6;
    (
        (p[0] * q).round() as i64,
        (p[1] * q).round() as i64,
        (p[2] * q).round() as i64,
    )
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn push_vert(&mut self, p: V3) -> u32 {
        self.pos.push(p);
        (self.pos.len() - 1) as u32
    }

    pub fn tri(&mut self, a: V3, b: V3, c: V3) {
        let (ia, ib, ic) = (self.push_vert(a), self.push_vert(b), self.push_vert(c));
        self.tris.push([ia, ib, ic]);
    }

    pub fn quad(&mut self, a: V3, b: V3, c: V3, d: V3) {
        // a-b-c-d around the loop
        self.tri(a, b, c);
        self.tri(a, c, d);
    }

    /// Weld vertices that coincide within 1e-4 (CSG split points computed via
    /// different plane paths differ by ~1e-7, so exact quantization is too strict).
    pub fn weld(&mut self) {
        let tol = 1e-4;
        let cell = tol;
        let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        let mut pos: Vec<V3> = Vec::with_capacity(self.pos.len());
        let mut remap: Vec<u32> = Vec::with_capacity(self.pos.len());
        let cell_of = |p: V3| -> (i64, i64, i64) {
            (
                (p[0] / cell).floor() as i64,
                (p[1] / cell).floor() as i64,
                (p[2] / cell).floor() as i64,
            )
        };
        for &p in &self.pos {
            let c = cell_of(p);
            let mut found: Option<u32> = None;
            'outer: for dx in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dz in -1i64..=1 {
                        if let Some(list) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                            for &idx in list {
                                if dist(pos[idx as usize], p) <= tol {
                                    found = Some(idx);
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
            match found {
                Some(i) => remap.push(i),
                None => {
                    let i = pos.len() as u32;
                    pos.push(p);
                    grid.entry(c).or_default().push(i);
                    remap.push(i);
                }
            }
        }
        let mut tris = Vec::with_capacity(self.tris.len());
        let mut seen_tris: HashSet<[u32; 3]> = HashSet::new();
        for t in &self.tris {
            let a = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
            if a[0] != a[1] && a[1] != a[2] && a[2] != a[0] {
                let (pa, pb, pc) = (pos[a[0] as usize], pos[a[1] as usize], pos[a[2] as usize]);
                if len(cross(sub(pb, pa), sub(pc, pa))) > 1e-12 {
                    // Drop exact duplicate triangles (same 3 verts, either winding):
                    // BSP booleans can emit a surface twice with opposite winding;
                    // a closed solid needs it once.
                    let mut key = a;
                    key.sort();
                    if seen_tris.insert(key) {
                        tris.push(a);
                    }
                }
            }
        }
        self.pos = pos;
        self.tris = tris;
    }

    pub fn face_normal(&self, t: [u32; 3]) -> V3 {
        let a = self.pos[t[0] as usize];
        let b = self.pos[t[1] as usize];
        let c = self.pos[t[2] as usize];
        norm(cross(sub(b, a), sub(c, a)))
    }

    pub fn face_area(&self, t: [u32; 3]) -> f64 {
        let a = self.pos[t[0] as usize];
        let b = self.pos[t[1] as usize];
        let c = self.pos[t[2] as usize];
        0.5 * len(cross(sub(b, a), sub(c, a)))
    }

    /// Smooth (angle-averaged) per-vertex normals, one per vertex.
    pub fn smooth_normals(&self) -> Vec<V3> {
        let mut n = vec![[0.0; 3]; self.pos.len()];
        for t in &self.tris {
            let fn_ = self.face_normal(*t);
            let area = self.face_area(*t);
            for &idx in t {
                n[idx as usize] = add(n[idx as usize], scale(fn_, area));
            }
        }
        n.iter().map(|&x| norm(x)).collect()
    }

    /// Per-corner normals with crease splitting: corners of faces whose dihedral
    /// angle at a vertex exceeds `crease_deg` get their own normal. Returns
    /// (positions, normals, corner-index tris) suitable for smooth rendering/export.
    pub fn split_normals(
        &self,
        crease_deg: f64,
    ) -> (Vec<V3>, Vec<V3>, Vec<[u32; 3]>) {
        let fnorms: Vec<V3> = self.tris.iter().map(|&t| self.face_normal(t)).collect();
        // Map (vertex, face) corner to a normal-cluster slot per vertex.
        let mut corner_slot: Vec<[u32; 3]> = vec![[0; 3]; self.tris.len()];
        // Gather incident faces per vertex.
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); self.pos.len()];
        for (fi, t) in self.tris.iter().enumerate() {
            for &vi in t {
                incident[vi as usize].push(fi);
            }
        }
        // cluster normals per vertex
        let mut vslot_start: Vec<u32> = Vec::with_capacity(self.pos.len());
        let mut normals: Vec<V3> = Vec::new();
        let cos_crease = crease_deg.to_radians().cos();
        for v in 0..self.pos.len() {
            // assignment face -> slot index within this vertex
            let mut slot_of_face: HashMap<usize, usize> = HashMap::new();
            let mut clusters: Vec<V3> = Vec::new();
            for &fi in &incident[v] {
                let n = fnorms[fi];
                let mut found = None;
                for (si, &cn) in clusters.iter().enumerate() {
                    // compare against first face normal of cluster (stored)
                    if dot(cn, n) >= cos_crease {
                        found = Some(si);
                        break;
                    }
                }
                let si = match found {
                    Some(si) => si,
                    None => {
                        clusters.push(n);
                        clusters.len() - 1
                    }
                };
                slot_of_face.insert(fi, si);
            }
            vslot_start.push(normals.len() as u32);
            normals.extend_from_slice(&clusters);
            // fill corner_slot for faces touching v (done below in second pass via this map;
            // store temporarily in a side table keyed by (fi, corner))
            for &fi in &incident[v] {
                let si = slot_of_face[&fi] as u32;
                let t = self.tris[fi];
                for (ci, &vi) in t.iter().enumerate() {
                    if vi as usize == v {
                        corner_slot[fi][ci] = si;
                    }
                }
            }
        }
        // Average normals within each cluster for smoothness.
        // Recompute per-vertex cluster sums.
        let total_slots = normals.len();
        let mut sums = vec![[0.0; 3]; total_slots];
        for (fi, t) in self.tris.iter().enumerate() {
            for ci in 0..3 {
                let v = t[ci] as usize;
                let slot = (vslot_start[v] + corner_slot[fi][ci]) as usize;
                let w = self.face_area(*t);
                sums[slot] = add(sums[slot], scale(fnorms[fi], w));
            }
        }
        let normals: Vec<V3> = sums.iter().map(|&x| norm(x)).collect();
        // Build output vertices: one per slot, position = original vertex.
        let mut out_pos: Vec<V3> = Vec::with_capacity(total_slots);
        for v in 0..self.pos.len() {
            let start = vslot_start[v] as usize;
            let count = if v + 1 < self.pos.len() {
                (vslot_start[v + 1] as usize) - start
            } else {
                total_slots - start
            };
            for _ in 0..count {
                out_pos.push(self.pos[v]);
            }
        }
        if self.pos.is_empty() {
            out_pos.clear();
        }
        let mut out_tris = Vec::with_capacity(self.tris.len());
        for (fi, t) in self.tris.iter().enumerate() {
            let mut nt = [0u32; 3];
            for ci in 0..3 {
                let v = t[ci] as usize;
                nt[ci] = vslot_start[v] + corner_slot[fi][ci];
            }
            out_tris.push(nt);
        }
        (out_pos, normals, out_tris)
    }

    pub fn bbox(&self) -> (V3, V3) {
        if self.pos.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for p in &self.pos {
            for i in 0..3 {
                mn[i] = mn[i].min(p[i]);
                mx[i] = mx[i].max(p[i]);
            }
        }
        (mn, mx)
    }

    pub fn centroid(&self) -> V3 {
        if self.pos.is_empty() {
            return [0.0; 3];
        }
        let mut s = [0.0; 3];
        for p in &self.pos {
            s = add(s, *p);
        }
        scale(s, 1.0 / self.pos.len() as f64)
    }

    pub fn signed_volume(&self) -> f64 {
        let mut vol = 0.0;
        for t in &self.tris {
            let a = self.pos[t[0] as usize];
            let b = self.pos[t[1] as usize];
            let c = self.pos[t[2] as usize];
            vol += dot(a, cross(b, c)) / 6.0;
        }
        vol
    }

    pub fn area(&self) -> f64 {
        self.tris.iter().map(|&t| self.face_area(t)).sum()
    }

    /// Edges as sorted vertex pairs with use counts.
    pub fn edge_counts(&self) -> HashMap<(u32, u32), usize> {
        let mut m: HashMap<(u32, u32), usize> = HashMap::new();
        for t in &self.tris {
            for e in 0..3 {
                let a = t[e];
                let b = t[(e + 1) % 3];
                let k = if a < b { (a, b) } else { (b, a) };
                *m.entry(k).or_insert(0) += 1;
            }
        }
        m
    }

    pub fn check(&self) -> Check {
        let edges = self.edge_counts();
        let boundary = edges.values().filter(|&&c| c == 1).count();
        let nonmanifold = edges.values().filter(|&&c| c > 2).count();
        let watertight = !self.tris.is_empty() && boundary == 0 && nonmanifold == 0;
        // components via shared vertices (union-find over faces joined at edges)
        let components = face_components(self);
        // genus from Euler characteristic summed over components (closed assumption)
        let v = self.pos.len() as i64;
        let e = edges.len() as i64;
        let f = self.tris.len() as i64;
        let genus = if watertight {
            let chi = v - e + f;
            let g = (2 * components as i64 - chi) / 2;
            g.max(0)
        } else {
            0
        };
        let degenerate = self
            .tris
            .iter()
            .filter(|&&t| self.face_area(t) < 1e-14)
            .count();
        let (mn, mx) = self.bbox();
        Check {
            verts: self.pos.len(),
            faces: self.tris.len(),
            watertight,
            nonmanifold,
            boundary,
            components,
            genus,
            volume: self.signed_volume(),
            area: self.area(),
            bbox_min: mn,
            bbox_max: mx,
            degenerate,
        }
    }

    pub fn transform(&mut self, m: Mat4) {
        for p in &mut self.pos {
            *p = mat_point(m, *p);
        }
    }

    pub fn translate(&mut self, d: V3) {
        for p in &mut self.pos {
            *p = add(*p, d);
        }
    }

    pub fn merge(&mut self, other: &Mesh) {
        let base = self.pos.len() as u32;
        self.pos.extend_from_slice(&other.pos);
        for t in &other.tris {
            self.tris.push([t[0] + base, t[1] + base, t[2] + base]);
        }
    }

    /// Merge without welding (join semantics): keep both meshes as-is.
    pub fn joined(other: &[Mesh]) -> Mesh {
        let mut m = Mesh::new();
        for o in other {
            m.merge(o);
        }
        m
    }

    /// Split triangles at vertices lying on their edges (T-junctions left by
    /// BSP booleans / bevel inset points), so edge pairing becomes watertight.
    /// Grid-accelerated; only splits unpaired edges, plus paired edges whose
    /// two faces are not coplanar (splitting coplanar diagonals would create
    /// duplicate spokes).
    pub fn repair_t_junctions(&mut self) {
        for _round in 0..3 {
            let pos = self.pos.clone();
            if pos.is_empty() || self.tris.is_empty() {
                break;
            }
            // edges, use counts, incident faces
            let mut edges: Vec<(u32, u32)> = Vec::new();
            let mut edge_index: HashMap<(u32, u32), usize> = HashMap::new();
            let mut use_count: Vec<usize> = Vec::new();
            let mut edge_faces: Vec<Vec<usize>> = Vec::new();
            for (fi, t) in self.tris.iter().enumerate() {
                for e in 0..3 {
                    let a = t[e];
                    let b = t[(e + 1) % 3];
                    let k = if a < b { (a, b) } else { (b, a) };
                    let idx = *edge_index.entry(k).or_insert_with(|| {
                        edges.push(k);
                        use_count.push(0);
                        edge_faces.push(Vec::new());
                        edges.len() - 1
                    });
                    use_count[idx] += 1;
                    edge_faces[idx].push(fi);
                }
            }
            let fnormals: Vec<V3> = self.tris.iter().map(|&t| self.face_normal(t)).collect();
            // cell size from average sampled edge length
            let mut avg = 0.0f64;
            let sample_n = edges.len().min(2000).max(1);
            for &(a, b) in edges.iter().take(sample_n) {
                avg += dist(pos[a as usize], pos[b as usize]);
            }
            avg /= sample_n as f64;
            let cell = (avg * 1.5).clamp(1e-4, 1.0);
            let cell_of = |q: V3| -> (i64, i64, i64) {
                (
                    (q[0] / cell).floor() as i64,
                    (q[1] / cell).floor() as i64,
                    (q[2] / cell).floor() as i64,
                )
            };
            // insert edges into grid cells along their segments
            let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
            let mut eligible = vec![false; edges.len()];
            for (ei, &(a, b)) in edges.iter().enumerate() {
                let cnt = use_count[ei];
                eligible[ei] = if cnt == 1 {
                    true
                } else if cnt == 2 {
                    let f = &edge_faces[ei];
                    dot(fnormals[f[0]], fnormals[f[1]]) < 0.999
                } else {
                    false
                };
                if !eligible[ei] {
                    continue;
                }
                let pa = pos[a as usize];
                let pb = pos[b as usize];
                let elen = dist(pa, pb);
                let steps = ((elen / (cell * 0.5)).ceil() as usize).clamp(1, 512);
                let mut prev_cell: Option<(i64, i64, i64)> = None;
                for k in 0..=steps {
                    let q = lerp(pa, pb, k as f64 / steps as f64);
                    let c = cell_of(q);
                    if prev_cell != Some(c) {
                        grid.entry(c).or_default().push(ei);
                        prev_cell = Some(c);
                    }
                }
            }
            // for each vertex, test candidate edges
            let mut edge_splits: HashMap<(u32, u32), Vec<(f64, u32)>> = HashMap::new();
            let mut seen_stamp = vec![0u32; edges.len()];
            let mut stamp = 1u32;
            for (vi, &pv) in pos.iter().enumerate() {
                stamp += 1;
                let c = cell_of(pv);
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        for dz in -1i64..=1 {
                            let Some(list) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) else {
                                continue;
                            };
                            for &ei in list {
                                if seen_stamp[ei] == stamp {
                                    continue;
                                }
                                seen_stamp[ei] = stamp;
                                let (a, b) = edges[ei];
                                if vi as u32 == a || vi as u32 == b {
                                    continue;
                                }
                                let pa = pos[a as usize];
                                let pb = pos[b as usize];
                                let e = sub(pb, pa);
                                let elen2 = dot(e, e);
                                if elen2 < 1e-18 {
                                    continue;
                                }
                                let t = dot(sub(pv, pa), e) / elen2;
                                if t <= 1e-7 || t >= 1.0 - 1e-7 {
                                    continue;
                                }
                                let proj = lerp(pa, pb, t);
                                let elen = elen2.sqrt();
                                if dist(pv, proj) < 1e-6 * elen.max(1.0) + 1e-7 {
                                    edge_splits
                                        .entry((a, b))
                                        .or_default()
                                        .push((t, vi as u32));
                                }
                            }
                        }
                    }
                }
            }
            if edge_splits.is_empty() {
                break;
            }
            let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(self.tris.len() * 2);
            let mut extra_pos: Vec<V3> = Vec::new();
            for tri in &self.tris {
                let mut poly: Vec<u32> = Vec::new();
                for e in 0..3 {
                    let a = tri[e];
                    let b = tri[(e + 1) % 3];
                    poly.push(a);
                    let k = if a < b { (a, b) } else { (b, a) };
                    if let Some(cands) = edge_splits.get(&k) {
                        let mut ordered: Vec<(f64, u32)> = cands.clone();
                        ordered.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
                        ordered.dedup_by(|x, y| x.1 == y.1);
                        if a == k.0 {
                            for &(_, vi) in &ordered {
                                if !poly.contains(&vi) {
                                    poly.push(vi);
                                }
                            }
                        } else {
                            for &(_, vi) in ordered.iter().rev() {
                                if !poly.contains(&vi) {
                                    poly.push(vi);
                                }
                            }
                        }
                    }
                }
                if poly.len() == 3 {
                    new_tris.push([poly[0], poly[1], poly[2]]);
                } else if poly.len() > 3 {
                    let mut cen = [0.0; 3];
                    for &vi in &poly {
                        cen = add(cen, pos[vi as usize]);
                    }
                    cen = scale(cen, 1.0 / poly.len() as f64);
                    let cen_idx = (pos.len() + extra_pos.len()) as u32;
                    extra_pos.push(cen);
                    for i in 0..poly.len() {
                        let j = (i + 1) % poly.len();
                        new_tris.push([cen_idx, poly[i], poly[j]]);
                    }
                }
            }
            self.pos.extend(extra_pos);
            self.tris = new_tris;
            self.weld();
            if self.tris.len() > 400_000 {
                break;
            }
        }
    }

    /// Remove triangles that lie fully inside a coplanar neighbour sharing an
    /// edge (BSP booleans can emit the same surface region twice with
    /// different triangulations, creating non-manifold edges).
    pub fn remove_coplanar_duplicates(&mut self) {
        if self.tris.len() < 4 {
            return;
        }
        let normals: Vec<V3> = self.tris.iter().map(|&t| self.face_normal(t)).collect();
        let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (fi, t) in self.tris.iter().enumerate() {
            for e in 0..3 {
                let a = t[e];
                let b = t[(e + 1) % 3];
                let k = if a < b { (a, b) } else { (b, a) };
                edge_tris.entry(k).or_default().push(fi);
            }
        }
        let in_tri = |pt: V3, a: V3, b: V3, c: V3| -> bool {
            let v0 = sub(b, a);
            let v1 = sub(c, a);
            let v2 = sub(pt, a);
            let d00 = dot(v0, v0);
            let d01 = dot(v0, v1);
            let d11 = dot(v1, v1);
            let d20 = dot(v2, v0);
            let d21 = dot(v2, v1);
            let den = d00 * d11 - d01 * d01;
            if den.abs() < 1e-18 {
                return false;
            }
            let v = (d11 * d20 - d01 * d21) / den;
            let w = (d00 * d21 - d01 * d20) / den;
            let u = 1.0 - v - w;
            u > -1e-6 && v > -1e-6 && w > -1e-6
        };
        let mut remove: HashSet<usize> = HashSet::new();
        for (fi, t) in self.tris.iter().enumerate() {
            let cen = scale(
                add(
                    add(self.pos[t[0] as usize], self.pos[t[1] as usize]),
                    self.pos[t[2] as usize],
                ),
                1.0 / 3.0,
            );
            for e in 0..3 {
                let a = t[e];
                let b = t[(e + 1) % 3];
                let k = if a < b { (a, b) } else { (b, a) };
                let Some(sharing) = edge_tris.get(&k) else {
                    continue;
                };
                if sharing.len() < 3 {
                    continue;
                }
                for &fj in sharing {
                    if fj == fi || remove.contains(&fj) {
                        continue;
                    }
                    if dot(normals[fi], normals[fj]) < 0.999 {
                        continue;
                    }
                    let tj = self.tris[fj];
                    let (pa, pb, pc) = (
                        self.pos[tj[0] as usize],
                        self.pos[tj[1] as usize],
                        self.pos[tj[2] as usize],
                    );
                    // same plane?
                    if dot(normals[fj], sub(cen, pa)).abs() > 1e-5 {
                        continue;
                    }
                    if in_tri(cen, pa, pb, pc) {
                        remove.insert(fi);
                        break;
                    }
                }
                if remove.contains(&fi) {
                    break;
                }
            }
        }
        if !remove.is_empty() {
            let mut tris = Vec::with_capacity(self.tris.len() - remove.len());
            for (fi, t) in self.tris.iter().enumerate() {
                if !remove.contains(&fi) {
                    tris.push(*t);
                }
            }
            self.tris = tris;
            self.weld();
        }
    }

    pub fn reversed(&self) -> Mesh {
        let mut m = self.clone();
        for t in &mut m.tris {
            t.swap(1, 2);
        }
        m
    }
}

pub fn face_components(mesh: &Mesh) -> usize {
    if mesh.tris.is_empty() {
        return 0;
    }
    // union-find over faces sharing an edge (directed pairs)
    let n = mesh.tris.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut edge_face: HashMap<(u32, u32), usize> = HashMap::new();
    for (fi, t) in mesh.tris.iter().enumerate() {
        for e in 0..3 {
            let a = t[e];
            let b = t[(e + 1) % 3];
            let k = if a < b { (a, b) } else { (b, a) };
            if let Some(&fj) = edge_face.get(&k) {
                let (ra, rb) = (find(&mut parent, fi), find(&mut parent, fj));
                if ra != rb {
                    parent[ra] = rb;
                }
            } else {
                edge_face.insert(k, fi);
            }
        }
    }
    let roots: HashSet<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
    roots.len()
}

/// Minimum distance between two meshes' vertices (sampled if huge). Used for
/// near-touch warnings; returns f64::INFINITY when bboxes are far apart.
pub fn min_vertex_distance(a: &Mesh, b: &Mesh) -> f64 {
    let (amn, amx) = a.bbox();
    let (bmn, bmx) = b.bbox();
    let mut gap2 = 0.0f64;
    for i in 0..3 {
        let d = if amx[i] < bmn[i] {
            bmn[i] - amx[i]
        } else if bmx[i] < amn[i] {
            amn[i] - bmx[i]
        } else {
            0.0
        };
        gap2 += d * d;
    }
    if gap2 > 0.04 {
        return f64::INFINITY;
    }
    let step = |n: usize| -> usize {
        if n <= 400 {
            1
        } else {
            (n as f64 / 400.0).ceil() as usize
        }
    };
    let (sa, sb) = (step(a.pos.len()), step(b.pos.len()));
    let mut best = f64::INFINITY;
    let mut i = 0;
    while i < a.pos.len() {
        let mut j = 0;
        while j < b.pos.len() {
            let d = dist(a.pos[i], b.pos[j]);
            if d < best {
                best = d;
            }
            j += sb;
        }
        i += sa;
    }
    best
}

// ---------- primitives (not welded; call weld() via builders) ----------

fn ring_point(center_radius: f64, z: f64, angle: f64) -> V3 {
    [
        center_radius * angle.cos(),
        center_radius * angle.sin(),
        z,
    ]
}

pub fn prim_box(w: f64, d: f64, h: f64) -> Mesh {
    let (x, y, z) = (w / 2.0, d / 2.0, h / 2.0);
    let c = [
        [-x, -y, -z],
        [x, -y, -z],
        [x, y, -z],
        [-x, y, -z],
        [-x, -y, z],
        [x, -y, z],
        [x, y, z],
        [-x, y, z],
    ];
    let mut m = Mesh::new();
    let faces: [[usize; 4]; 6] = [
        [0, 3, 2, 1], // bottom (-z)
        [4, 5, 6, 7], // top
        [0, 1, 5, 4], // front (-y)
        [1, 2, 6, 5], // right (+x)
        [2, 3, 7, 6], // back (+y)
        [3, 0, 4, 7], // left (-x)
    ];
    for f in faces {
        m.quad(c[f[0]], c[f[1]], c[f[2]], c[f[3]]);
    }
    m.weld();
    m
}

pub fn prim_cyl(r: f64, h: f64, segs: usize, axis: u8) -> Mesh {
    // axis: 0=z, 1=x, 2=y. Length h centred at origin along axis.
    let mut m = Mesh::new();
    let map = |p: V3| -> V3 {
        match axis {
            1 => [p[2], p[0], p[1]],
            2 => [p[1], p[2], p[0]],
            _ => p,
        }
    };
    let seg = segs.max(3);
    let top: Vec<V3> = (0..seg)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
            map(ring_point(r, h / 2.0, a))
        })
        .collect();
    let bot: Vec<V3> = (0..seg)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
            map(ring_point(r, -h / 2.0, a))
        })
        .collect();
    for i in 0..seg {
        let j = (i + 1) % seg;
        m.quad(bot[i], bot[j], top[j], top[i]);
        m.tri(map([0.0, 0.0, h / 2.0]), top[i], top[j]);
        m.tri(map([0.0, 0.0, -h / 2.0]), bot[j], bot[i]);
    }
    m.weld();
    m
}

pub fn prim_cone(r1: f64, r2: f64, h: f64, segs: usize) -> Mesh {
    let mut m = Mesh::new();
    let seg = segs.max(3);
    let ring = |r: f64, z: f64, i: usize| -> V3 {
        let a = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
        ring_point(r, z, a)
    };
    for i in 0..seg {
        let j = (i + 1) % seg;
        m.quad(ring(r1, -h / 2.0, i), ring(r1, -h / 2.0, j), ring(r2, h / 2.0, j), ring(r2, h / 2.0, i));
        if r2 > 1e-9 {
            m.tri([0.0, 0.0, h / 2.0], ring(r2, h / 2.0, i), ring(r2, h / 2.0, j));
        }
        if r1 > 1e-9 {
            m.tri([0.0, 0.0, -h / 2.0], ring(r1, -h / 2.0, j), ring(r1, -h / 2.0, i));
        }
    }
    m.weld();
    m
}

pub fn prim_sphere(r: f64, segs: usize, rings: usize) -> Mesh {
    let mut m = Mesh::new();
    let seg = segs.max(3);
    let rings = rings.max(2);
    let pt = |i: usize, j: usize| -> V3 {
        // j: 0..rings (top pole .. bottom pole)
        let phi = std::f64::consts::PI * j as f64 / rings as f64;
        let theta = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
        [
            r * phi.sin() * theta.cos(),
            r * phi.sin() * theta.sin(),
            r * phi.cos(),
        ]
    };
    for j in 0..rings {
        for i in 0..seg {
            let i2 = (i + 1) % seg;
            let a = pt(i, j);
            let b = pt(i2, j);
            let c = pt(i2, j + 1);
            let d = pt(i, j + 1);
            if j == 0 {
                m.tri(a, c, d);
            } else if j == rings - 1 {
                m.tri(a, b, c);
            } else {
                m.quad(a, b, c, d);
            }
        }
    }
    m.weld();
    if m.signed_volume() < 0.0 {
        m = m.reversed();
    }
    m
}

pub fn prim_icosphere(r: f64, detail: usize) -> Mesh {
    let t = (1.0 + 5.0f64.sqrt()) / 2.0;
    let verts: [[f64; 3]; 12] = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut m = Mesh::new();
    for f in faces {
        let a = norm(verts[f[0]]);
        let b = norm(verts[f[1]]);
        let c = norm(verts[f[2]]);
        m.tri(scale(a, r), scale(b, r), scale(c, r));
    }
    m.weld();
    for _ in 0..detail.min(4) {
        m = subdivide(&m);
        // project to sphere
        for p in &mut m.pos {
            *p = scale(norm(*p), r);
        }
        m.weld();
    }
    m
}

pub fn prim_torus(big_r: f64, tube_r: f64, segs: usize, rings: usize) -> Mesh {
    let mut m = Mesh::new();
    let seg = segs.max(3);
    let ring = rings.max(3);
    let pt = |i: usize, j: usize| -> V3 {
        let u = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
        let v = 2.0 * std::f64::consts::PI * j as f64 / ring as f64;
        let cx = big_r * u.cos();
        let cy = big_r * u.sin();
        [
            cx + tube_r * v.cos() * u.cos(),
            cy + tube_r * v.cos() * u.sin(),
            tube_r * v.sin(),
        ]
    };
    for i in 0..seg {
        for j in 0..ring {
            let a = pt(i, j);
            let b = pt((i + 1) % seg, j);
            let c = pt((i + 1) % seg, (j + 1) % ring);
            let d = pt(i, (j + 1) % ring);
            m.quad(a, b, c, d);
        }
    }
    m.weld();
    if m.signed_volume() < 0.0 {
        m = m.reversed();
    }
    m
}

/// Grid sheet from rows of points (rows may vary in y), optionally thickened downward.
pub fn sheet_from_rows(rows: &[Vec<V3>], thickness: f64) -> Result<Mesh, String> {
    if rows.len() < 2 || rows.iter().any(|r| r.len() < 2) {
        return Err("sheet: need at least 2 rows of at least 2 points".into());
    }
    let cols = rows[0].len();
    if rows.iter().any(|r| r.len() != cols) {
        return Err("sheet: all rows must have the same number of points".into());
    }
    let mut m = Mesh::new();
    for (ri, row) in rows.iter().enumerate() {
        if ri + 1 >= rows.len() {
            break;
        }
        let next = &rows[ri + 1];
        for ci in 0..cols - 1 {
            m.quad(row[ci], row[ci + 1], next[ci + 1], next[ci]);
        }
    }
    if thickness > 1e-9 {
        let base = m.pos.len();
        let idx: Vec<Vec<u32>> = rows
            .iter()
            .map(|row| row.iter().map(|&p| m.push_vert([p[0], p[1], p[2] - thickness])).collect())
            .collect();
        let top_base = base - rows.iter().map(|r| r.len()).sum::<usize>();
        // bottom faces reversed
        for (ri, row) in idx.iter().enumerate() {
            if ri + 1 >= idx.len() {
                break;
            }
            let next = &idx[ri + 1];
            for ci in 0..cols - 1 {
                let a = row[ci] + top_base as u32;
                // top surface vertices were pushed in order; reconstruct via top_base offset mapping:
                // top vertex (ri,ci) index = top_base + ri*cols+ci (since pushed row-major before)
                let _ = a;
                let t00 = (top_base + ri * cols + ci) as u32;
                let t10 = (top_base + ri * cols + ci + 1) as u32;
                let t01 = (top_base + (ri + 1) * cols + ci) as u32;
                let t11 = (top_base + (ri + 1) * cols + ci + 1) as u32;
                let b00 = row[ci];
                let b10 = row[ci + 1];
                let b01 = next[ci];
                let b11 = next[ci + 1];
                let _ = (t00, t10, t01, t11);
                m.tri(
                    m.pos[b00 as usize],
                    m.pos[b10 as usize],
                    m.pos[b11 as usize],
                );
                m.tri(
                    m.pos[b00 as usize],
                    m.pos[b11 as usize],
                    m.pos[b01 as usize],
                );
                // sides at borders
                if ci == 0 {
                    m.quad(
                        m.pos[t00 as usize],
                        m.pos[b00 as usize],
                        m.pos[b01 as usize],
                        m.pos[t01 as usize],
                    );
                }
                if ci == cols - 2 {
                    m.quad(
                        m.pos[t10 as usize],
                        m.pos[t11 as usize],
                        m.pos[b11 as usize],
                        m.pos[b10 as usize],
                    );
                }
                if ri == 0 {
                    m.quad(
                        m.pos[t00 as usize],
                        m.pos[t10 as usize],
                        m.pos[b10 as usize],
                        m.pos[b00 as usize],
                    );
                }
                if ri == rows.len() - 2 {
                    m.quad(
                        m.pos[t01 as usize],
                        m.pos[b01 as usize],
                        m.pos[b11 as usize],
                        m.pos[t11 as usize],
                    );
                }
            }
        }
    }
    m.weld();
    Ok(m)
}

/// Revolve an (r, z) profile about Z. Ends with r>0 are capped to the axis.
pub fn revolve_profile(profile: &[(f64, f64)], segs: usize) -> Result<Mesh, String> {
    if profile.len() < 2 {
        return Err("revolve: profile needs at least 2 points".into());
    }
    if profile.iter().any(|p| p.0 < -1e-9) {
        return Err("revolve: profile radius must be >= 0".into());
    }
    let seg = segs.max(3);
    let mut pts: Vec<(f64, f64)> = profile.to_vec();
    // remove consecutive duplicates
    pts.dedup_by(|a, b| (*a).0 == b.0 && (*a).1 == b.1);
    // closed-ring detection: first == last
    let closed_ring = pts.len() > 2
        && (pts[0].0 - pts[pts.len() - 1].0).abs() < 1e-9
        && (pts[0].1 - pts[pts.len() - 1].1).abs() < 1e-9;
    if closed_ring {
        pts.pop();
    }
    let mut m = Mesh::new();
    let ring_pt = |prof: &(f64, f64), i: usize| -> V3 {
        let a = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
        [prof.0 * a.cos(), prof.0 * a.sin(), prof.1]
    };
    let n = pts.len();
    for k in 0..n - 1 {
        for i in 0..seg {
            let j = (i + 1) % seg;
            m.quad(
                ring_pt(&pts[k], i),
                ring_pt(&pts[k], j),
                ring_pt(&pts[k + 1], j),
                ring_pt(&pts[k + 1], i),
            );
        }
    }
    if closed_ring {
        // connect last back to first
        let k = n - 1;
        for i in 0..seg {
            let j = (i + 1) % seg;
            m.quad(
                ring_pt(&pts[k], i),
                ring_pt(&pts[k], j),
                ring_pt(&pts[0], j),
                ring_pt(&pts[0], i),
            );
        }
    } else {
        // cap ends whose radius > 0 with a fan to the axis point at that z
        if pts[0].0 > 1e-9 {
            let c = [0.0, 0.0, pts[0].1];
            for i in 0..seg {
                let j = (i + 1) % seg;
                m.tri(c, ring_pt(&pts[0], j), ring_pt(&pts[0], i));
            }
        }
        if pts[n - 1].0 > 1e-9 {
            let c = [0.0, 0.0, pts[n - 1].1];
            for i in 0..seg {
                let j = (i + 1) % seg;
                m.tri(c, ring_pt(&pts[n - 1], i), ring_pt(&pts[n - 1], j));
            }
        }
    }
    m.weld();
    Ok(m)
}

/// Extrude a simple 2D polygon (CCW or CW) between z0 and z1.
pub fn extrude_poly(pts: &[[f64; 2]], z0: f64, z1: f64) -> Result<Mesh, String> {
    if pts.len() < 3 {
        return Err("extrude2d: polygon needs at least 3 points".into());
    }
    // signed area to fix winding (make CCW seen from +z)
    let mut area = 0.0;
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        area += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    let ccw = area >= 0.0;
    let order: Vec<usize> = if ccw {
        (0..pts.len()).collect()
    } else {
        (0..pts.len()).rev().collect()
    };
    let p2 = |i: usize, z: f64| -> V3 {
        let q = pts[order[i]];
        [q[0], q[1], z]
    };
    let mut m = Mesh::new();
    let n = pts.len();
    for i in 0..n {
        let j = (i + 1) % n;
        m.quad(p2(i, z0), p2(j, z0), p2(j, z1), p2(i, z1));
    }
    // caps: fan from centroid (works for star-shaped polygons; ear-clipping would
    // be needed for concave — centroid fan with correct winding renders fine for
    // mildly concave shapes but may be wrong for deep concavity; use ear clipping)
    let top: Vec<[f64; 2]> = order.iter().map(|&i| pts[i]).collect();
    let top_tris = triangulate_polygon(&top);
    for t in &top_tris {
        m.tri(p2(t[0], z1), p2(t[1], z1), p2(t[2], z1));
        m.tri(p2(t[0], z0), p2(t[2], z0), p2(t[1], z0));
    }
    m.weld();
    Ok(m)
}

/// Ear-clipping triangulation of a simple polygon given CCW.
pub fn triangulate_polygon(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let d1 = cross2(a, b, p);
        let d2 = cross2(b, c, p);
        let d3 = cross2(c, a, p);
        d1 > 1e-12 && d2 > 1e-12 && d3 > 1e-12
    };
    let mut guard = 0usize;
    while idx.len() > 3 && guard < 100000 {
        guard += 1;
        let mut clipped = false;
        'outer: for k in 0..idx.len() {
            let i0 = idx[k];
            let i1 = idx[(k + 1) % idx.len()];
            let i2 = idx[(k + 2) % idx.len()];
            let (a, b, c) = (pts[i0], pts[i1], pts[i2]);
            if cross2(a, b, c) <= 1e-12 {
                continue;
            }
            for &cand in &idx {
                if cand == i0 || cand == i1 || cand == i2 {
                    continue;
                }
                if in_tri(pts[cand], a, b, c) {
                    continue 'outer;
                }
            }
            out.push([i0, i1, i2]);
            idx.remove((k + 1) % idx.len());
            clipped = true;
            break;
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    } else if idx.len() > 3 {
        // fallback fan
        for k in 1..idx.len() - 1 {
            out.push([idx[0], idx[k], idx[k + 1]]);
        }
    }
    out
}

/// Parallel-transport frames along a 3D path. Returns (tangents, normals, binormals).
pub fn path_frames(path: &[V3]) -> Vec<(V3, V3, V3)> {
    let n = path.len();
    let mut tangents = vec![[0.0, 1.0, 0.0]; n];
    for i in 0..n {
        let a = path[i.saturating_sub(1)];
        let b = path[(i + 1).min(n - 1)];
        tangents[i] = norm(sub(b, a));
    }
    let mut normal = {
        let t = tangents[0];
        let seed = if t[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        norm(sub(seed, scale(t, dot(seed, t))))
    };
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let t = tangents[i];
        // project previous normal onto plane perpendicular to t
        let mut nn = sub(normal, scale(t, dot(normal, t)));
        if len(nn) < 1e-9 {
            let seed = if t[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            nn = sub(seed, scale(t, dot(seed, t)));
        }
        nn = norm(nn);
        let bin = norm(cross(t, nn));
        frames.push((t, nn, bin));
        normal = nn;
    }
    frames
}

/// Sweep a closed ring of 2D profile points (x,y in frame normal/binormal plane)
/// along a 3D path. Radii are interpolated per path point when `radii` given.
pub fn sweep_ring(
    profile: &[(f64, f64)],
    path: &[V3],
    radii: Option<&[f64]>,
    cap_ends: bool,
) -> Result<Mesh, String> {
    if profile.len() < 3 {
        return Err("sweep/tube: profile needs at least 3 points".into());
    }
    if path.len() < 2 {
        return Err("sweep/tube: path needs at least 2 points".into());
    }
    let frames = path_frames(path);
    let ring_pt = |pi: usize, si: usize| -> V3 {
        let (t, nn, bin) = frames[pi];
        let _ = t;
        let scale_r = match radii {
            Some(rs) => {
                let f = pi as f64 / (path.len() - 1).max(1) as f64;
                let x = f * (rs.len() - 1) as f64;
                let i = (x.floor() as usize).min(rs.len() - 2);
                let fr = x - i as f64;
                rs[i] * (1.0 - fr) + rs[i + 1] * fr
            }
            None => 1.0,
        };
        let (u, v2) = profile[si];
        add(
            path[pi],
            add(scale(nn, u * scale_r), scale(bin, v2 * scale_r)),
        )
    };
    let pn = profile.len();
    let mut m = Mesh::new();
    for pi in 0..path.len() - 1 {
        for si in 0..pn {
            let sj = (si + 1) % pn;
            m.quad(
                ring_pt(pi, si),
                ring_pt(pi, sj),
                ring_pt(pi + 1, sj),
                ring_pt(pi + 1, si),
            );
        }
    }
    if cap_ends {
        let cap = |m: &mut Mesh, pi: usize, flip: bool| {
            let c = path[pi];
            for si in 0..pn {
                let sj = (si + 1) % pn;
                if flip {
                    m.tri(c, ring_pt(pi, sj), ring_pt(pi, si));
                } else {
                    m.tri(c, ring_pt(pi, si), ring_pt(pi, sj));
                }
            }
        };
        cap(&mut m, 0, true);
        cap(&mut m, path.len() - 1, false);
    }
    m.weld();
    Ok(m)
}

pub fn tube_along(path: &[V3], r0: f64, r1: f64, segs: usize) -> Result<Mesh, String> {
    let seg = segs.max(3);
    let profile: Vec<(f64, f64)> = (0..seg)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / seg as f64;
            (a.cos(), a.sin())
        })
        .collect();
    // radius interpolation handled by sweep radii if r0!=r1 via profile scaling:
    // bake radius into profile per-point is not supported by sweep_ring scaling
    // (it scales uniformly), so emulate by generating profile unit and radii list.
    let radii = [r0, r1];
    sweep_ring(&profile, path, Some(&radii), true)
}

/// Loft through rings (each ring a list of 3D points with equal counts).
pub fn loft_rings(rings: &[Vec<V3>]) -> Result<Mesh, String> {
    if rings.len() < 2 {
        return Err("loft: need at least 2 sections".into());
    }
    let cols = rings[0].len();
    if cols < 3 {
        return Err("loft: each section needs at least 3 points".into());
    }
    if rings.iter().any(|r| r.len() != cols) {
        return Err("loft: all sections must have the same number of points".into());
    }
    let mut m = Mesh::new();
    for ri in 0..rings.len() - 1 {
        for ci in 0..cols {
            let cj = (ci + 1) % cols;
            m.quad(rings[ri][ci], rings[ri][cj], rings[ri + 1][cj], rings[ri + 1][ci]);
        }
    }
    // caps
    let cap = |m: &mut Mesh, ring: &[V3], flip: bool| {
        let c: V3 = {
            let mut s = [0.0; 3];
            for p in ring {
                s = add(s, *p);
            }
            scale(s, 1.0 / ring.len() as f64)
        };
        for ci in 0..ring.len() {
            let cj = (ci + 1) % ring.len();
            if flip {
                m.tri(c, ring[cj], ring[ci]);
            } else {
                m.tri(c, ring[ci], ring[cj]);
            }
        }
    };
    cap(&mut m, &rings[0], true);
    cap(&mut m, &rings[rings.len() - 1], false);
    m.weld();
    Ok(m)
}

/// Midpoint subdivision (each tri -> 4) with Loop-style smoothing of new edge
/// vertices toward the average of their neighbours. Counters blow-up: caller caps levels.
pub fn subdivide(mesh: &Mesh) -> Mesh {
    let mut m = Mesh::new();
    let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut mid = |m: &mut Mesh, a: u32, b: u32, edge_mid: &mut HashMap<(u32, u32), u32>| -> u32 {
        let k = if a < b { (a, b) } else { (b, a) };
        if let Some(&i) = edge_mid.get(&k) {
            return i;
        }
        let p = lerp(mesh.pos[a as usize], mesh.pos[b as usize], 0.5);
        let i = m.push_vert(p);
        edge_mid.insert(k, i);
        i
    };
    // copy original verts first
    for p in &mesh.pos {
        m.push_vert(*p);
    }
    for t in &mesh.tris {
        let (a, b, c) = (t[0], t[1], t[2]);
        let ab = mid(&mut m, a, b, &mut edge_mid);
        let bc = mid(&mut m, b, c, &mut edge_mid);
        let ca = mid(&mut m, c, a, &mut edge_mid);
        m.tris.push([a, ab, ca]);
        m.tris.push([ab, b, bc]);
        m.tris.push([ca, bc, c]);
        m.tris.push([ab, bc, ca]);
    }
    // Relax new vertices toward centroid of connected originals (cheap Loop feel):
    // one smoothing pass over midpoint vertices only.
    let orig = mesh.pos.len();
    let mut pos = m.pos.clone();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); m.pos.len()];
    for t in &m.tris {
        for e in 0..3 {
            adj[t[e] as usize].push(t[(e + 1) % 3]);
            adj[t[e] as usize].push(t[(e + 2) % 3]);
        }
    }
    for i in orig..m.pos.len() {
        let mut s = [0.0; 3];
        let mut cnt = 0;
        for &j in &adj[i] {
            s = add(s, m.pos[j as usize]);
            cnt += 1;
        }
        if cnt > 0 {
            pos[i] = lerp(m.pos[i], scale(s, 1.0 / cnt as f64), 0.5);
        }
    }
    m.pos = pos;
    m.weld();
    m
}

/// Laplacian smoothing pass (keeping boundary-ish behaviour simple: all verts move).
pub fn laplacian(mesh: &Mesh, iterations: usize, lambda: f64) -> Mesh {
    let mut m = mesh.clone();
    for _ in 0..iterations {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); m.pos.len()];
        for t in &m.tris {
            for e in 0..3 {
                adj[t[e] as usize].push(t[(e + 1) % 3]);
            }
        }
        let mut next = m.pos.clone();
        for i in 0..m.pos.len() {
            if adj[i].is_empty() {
                continue;
            }
            let mut s = [0.0; 3];
            for &j in &adj[i] {
                s = add(s, m.pos[j as usize]);
            }
            let avg = scale(s, 1.0 / adj[i].len() as f64);
            next[i] = lerp(m.pos[i], avg, lambda);
        }
        m.pos = next;
    }
    m
}
