//! Mesh operations: bevel, shell, mirror/array/radial, subdiv, deforms,
//! gears, threads, 3D text and OBJ/STL loading.

use crate::math3::*;
use crate::mesh::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

// ---------------- bevel ----------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BevelSel {
    Vertical,
    Horizontal,
    All,
    Top,
    Bottom,
}

impl BevelSel {
    pub fn parse(s: &str) -> Option<BevelSel> {
        match s.to_ascii_lowercase().as_str() {
            "vertical" => Some(BevelSel::Vertical),
            "horizontal" => Some(BevelSel::Horizontal),
            "all" | "outer_rim" | "outer" => Some(BevelSel::All),
            "top" | "top_rim" => Some(BevelSel::Top),
            "bottom" | "bottom_rim" => Some(BevelSel::Bottom),
            _ => None,
        }
    }
}

/// Chamfer/round selected edges by insetting faces and bridging with strips.
/// `segs` subdivides the bridge (1 = chamfer). Returns Err on failure so the
/// caller can warn and keep the original mesh.
pub fn bevel_mesh(mesh: &Mesh, sel: BevelSel, width: f64, segs: usize) -> Result<Mesh, String> {
    if width <= 0.0 {
        return Err("bevel width must be > 0".into());
    }
    let segs = segs.clamp(1, 8);
    let (mn, mx) = mesh.bbox();
    let size_z = (mx[2] - mn[2]).abs().max(1e-9);
    // edge -> incident face indices
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, t) in mesh.tris.iter().enumerate() {
        for e in 0..3 {
            let a = t[e];
            let b = t[(e + 1) % 3];
            let k = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(k).or_default().push(fi);
        }
    }
    let selected = |a: V3, b: V3| -> bool {
        let d = norm(sub(b, a));
        let zmax = mx[2];
        let zmin = mn[2];
        match sel {
            BevelSel::Vertical => d[2].abs() > 0.85,
            BevelSel::Horizontal => d[2].abs() < 0.35,
            BevelSel::All => true,
            BevelSel::Top => d[2].abs() < 0.35 && a[2] > zmax - 0.02 * size_z && b[2] > zmax - 0.02 * size_z,
            BevelSel::Bottom => d[2].abs() < 0.35 && a[2] < zmin + 0.02 * size_z && b[2] < zmin + 0.02 * size_z,
        }
    };
    let mut bev_edges: HashSet<(u32, u32)> = HashSet::new();
    for (&(a, b), faces) in &edge_faces {
        if faces.len() != 2 {
            continue;
        }
        // Never bevel coplanar interior edges (triangulation diagonals, cap fans).
        let n0 = mesh.face_normal(mesh.tris[faces[0]]);
        let n1 = mesh.face_normal(mesh.tris[faces[1]]);
        if dot(n0, n1) > 0.999 {
            continue;
        }
        if selected(mesh.pos[a as usize], mesh.pos[b as usize]) {
            bev_edges.insert((a, b));
        }
    }
    if bev_edges.is_empty() {
        return Err("bevel: no edges matched the selector".into());
    }

    // Try progressively smaller widths until every affected face insets cleanly.
    for attempt in 0..6 {
        let w = width * (0.55f64).powi(attempt);
        match bevel_once(mesh, &bev_edges, w, segs) {
            Ok(m) => return Ok(m),
            Err(e) => {
                if attempt == 5 {
                    return Err(e);
                }
            }
        }
    }
    Err("bevel failed".into())
}

fn poly_normal_pts(pts: &[V3]) -> V3 {
    let mut n = [0.0; 3];
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    norm(n)
}

/// Pair coplanar triangles sharing an edge into quads (bevel needs true faces,
/// not triangulation diagonals). Returns faces as vertex-index polygons.
fn quadify(mesh: &Mesh) -> Vec<Vec<u32>> {
    let normals: Vec<V3> = mesh.tris.iter().map(|&t| mesh.face_normal(t)).collect();
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, t) in mesh.tris.iter().enumerate() {
        for e in 0..3 {
            let a = t[e];
            let b = t[(e + 1) % 3];
            let k = if a < b { (a, b) } else { (b, a) };
            edge_tris.entry(k).or_default().push(fi);
        }
    }
    let mut used = vec![false; mesh.tris.len()];
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for fi in 0..mesh.tris.len() {
        if used[fi] {
            continue;
        }
        used[fi] = true;
        let t = mesh.tris[fi];
        let mut paired: Option<Vec<u32>> = None;
        'outer: for e in 0..3 {
            let a = t[e];
            let b = t[(e + 1) % 3];
            let k = if a < b { (a, b) } else { (b, a) };
            if let Some(cands) = edge_tris.get(&k) {
                for &fj in cands {
                    if fj == fi || used[fj] {
                        continue;
                    }
                    if dot(normals[fi], normals[fj]) < 0.999 {
                        continue;
                    }
                    let t2 = mesh.tris[fj];
                    let o1 = t.iter().cloned().find(|v| *v != a && *v != b).unwrap();
                    let o2 = t2.iter().cloned().find(|v| *v != a && *v != b).unwrap();
                    if o1 == o2 {
                        continue;
                    }
                    // quad loop o1 -> a -> o2 -> b (order fixed by winding check below)
                    let mut quad = vec![o1, a, o2, b];
                    let qpts: Vec<V3> = quad.iter().map(|&vi| mesh.pos[vi as usize]).collect();
                    if dot(poly_normal_pts(&qpts), normals[fi]) < 0.0 {
                        quad = vec![o1, b, o2, a];
                    }
                    used[fj] = true;
                    paired = Some(quad);
                    break 'outer;
                }
            }
        }
        match paired {
            Some(q) => faces.push(q),
            None => faces.push(t.to_vec()),
        }
    }
    faces
}

fn inset_corner_poly(
    face: &[V3],
    corner: usize,
    offsets: &[f64],
    w: f64,
) -> Option<V3> {
    let n = poly_normal_pts(face);
    let m = face.len();
    let prev = (corner + m - 1) % m;
    let next = (corner + 1) % m;
    let mut centroid = [0.0; 3];
    for p in face {
        centroid = add(centroid, *p);
    }
    centroid = scale(centroid, 1.0 / m as f64);
    let offset_line = |a: V3, b: V3, off: f64| -> (V3, V3) {
        let e = norm(sub(b, a));
        let mut inward = cross(n, e);
        if dot(inward, sub(centroid, a)) < 0.0 {
            inward = neg(inward);
        }
        let d = scale(inward, off);
        (add(a, d), add(b, d))
    };
    let (p1, p2) = offset_line(face[prev], face[corner], offsets[prev] * w);
    let (q1, q2) = offset_line(face[corner], face[next], offsets[corner] * w);
    // intersect in plane basis (u = d1 dir, v = n x u)
    let d1v = sub(p2, p1);
    let d2v = sub(q2, q1);
    if len(d1v) < 1e-14 || len(d2v) < 1e-14 {
        return None;
    }
    let u = norm(d1v);
    let vv = norm(cross(n, u));
    let to2 = |pt: V3| -> [f64; 2] {
        let r = sub(pt, p1);
        [dot(r, u), dot(r, vv)]
    };
    let b2 = to2(p2);
    let c2 = to2(q1);
    let d2 = to2(q2);
    let dd = [d2[0] - c2[0], d2[1] - c2[1]];
    let den = b2[0] * dd[1] - b2[1] * dd[0];
    if den.abs() < 1e-14 {
        return None;
    }
    let t = ((c2[0]) * dd[1] - (c2[1]) * dd[0]) / den;
    Some(add(p1, scale(d1v, t)))
}

fn bevel_once(
    mesh: &Mesh,
    bev_edges: &HashSet<(u32, u32)>,
    w: f64,
    segs: usize,
) -> Result<Mesh, String> {
    let faces_idx = quadify(mesh);
    // per-face inset corners
    let mut face_corners: Vec<Vec<V3>> = Vec::with_capacity(faces_idx.len());
    for face in &faces_idx {
        let pts: Vec<V3> = face.iter().map(|&vi| mesh.pos[vi as usize]).collect();
        let m = pts.len();
        let mut offsets = vec![0.0f64; m];
        for e in 0..m {
            let a = face[e];
            let b = face[(e + 1) % m];
            let k = if a < b { (a, b) } else { (b, a) };
            offsets[e] = if bev_edges.contains(&k) { 1.0 } else { 0.0 };
        }
        let mut corners = pts.clone();
        for ci in 0..m {
            let prev = (ci + m - 1) % m;
            if offsets[ci] > 0.0 || offsets[prev] > 0.0 {
                match inset_corner_poly(&pts, ci, &offsets, w) {
                    Some(p) => corners[ci] = p,
                    None => return Err("bevel: inset intersection failed".into()),
                }
            }
        }
        // validate: inset polygon normal aligns with face and has area
        let n0 = poly_normal_pts(&pts);
        let n1 = poly_normal_pts(&corners);
        if dot(n0, n1) <= 0.0 {
            return Err("bevel: inset would flip a face (width too large)".into());
        }
        // area check via Newell magnitude
        let area_of = |pp: &[V3]| -> f64 {
            let mut nn = [0.0; 3];
            for i in 0..pp.len() {
                let a = pp[i];
                let b = pp[(i + 1) % pp.len()];
                nn[0] += (a[1] - b[1]) * (a[2] + b[2]);
                nn[1] += (a[2] - b[2]) * (a[0] + b[0]);
                nn[2] += (a[0] - b[0]) * (a[1] + b[1]);
            }
            len(nn) * 0.5
        };
        if area_of(&corners) < 1e-12 {
            return Err("bevel: inset collapsed a face (width too large)".into());
        }
        face_corners.push(corners);
    }

    // edge -> incident (face, edge_idx, flipped)
    let mut edge_faces: HashMap<(u32, u32), Vec<(usize, usize, bool)>> = HashMap::new();
    for (fi, face) in faces_idx.iter().enumerate() {
        let m = face.len();
        for e in 0..m {
            let a = face[e];
            let b = face[(e + 1) % m];
            let k = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(k).or_default().push((fi, e, a > b));
        }
    }

    // Strip rings per beveled edge: (rings at a_idx end, rings at b_idx end)
    let mut strip_rings: HashMap<(u32, u32), (Vec<V3>, Vec<V3>)> = HashMap::new();
    let mut arc_points: HashMap<u32, Vec<V3>> = HashMap::new();
    let mut bev_sorted: Vec<(u32, u32)> = bev_edges.iter().cloned().collect();
    bev_sorted.sort();
    for &(a_idx, b_idx) in &bev_sorted {
        let faces = match edge_faces.get(&(a_idx, b_idx)) {
            Some(f) => f.clone(),
            None => continue,
        };
        if faces.len() != 2 {
            continue;
        }
        let (a, b) = (mesh.pos[a_idx as usize], mesh.pos[b_idx as usize]);
        let seg_of = |fi: usize, e: usize, flipped: bool| -> (V3, V3) {
            let m = face_corners[fi].len();
            let c0 = face_corners[fi][e];
            let c1 = face_corners[fi][(e + 1) % m];
            if flipped {
                (c1, c0)
            } else {
                (c0, c1)
            }
        };
        let (a1, b1) = seg_of(faces[0].0, faces[0].1, faces[0].2);
        let (a2, b2) = seg_of(faces[1].0, faces[1].1, faces[1].2);
        let off_a1 = sub(a1, a);
        let off_a2 = sub(a2, a);
        let rings_a: Vec<V3> = (0..=segs)
            .map(|s| {
                let f = s as f64 / segs as f64;
                let dir = norm(lerp(norm(off_a1), norm(off_a2), f));
                let mag = len(off_a1) * (1.0 - f) + len(off_a2) * f;
                add(a, scale(dir, mag))
            })
            .collect();
        let off_b1 = sub(b1, b);
        let off_b2 = sub(b2, b);
        let rings_b: Vec<V3> = (0..=segs)
            .map(|s| {
                let f = s as f64 / segs as f64;
                let dir = norm(lerp(norm(off_b1), norm(off_b2), f));
                let mag = len(off_b1) * (1.0 - f) + len(off_b2) * f;
                add(b, scale(dir, mag))
            })
            .collect();
        arc_points.entry(a_idx).or_default().extend(rings_a.iter().cloned());
        arc_points.entry(b_idx).or_default().extend(rings_b.iter().cloned());
        strip_rings.insert((a_idx, b_idx), (rings_a, rings_b));
    }

    // beveled-edge incidence per vertex
    let mut bev_at_vertex: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for &(a, b) in bev_edges.iter() {
        bev_at_vertex.entry(a).or_default().push((a, b));
        bev_at_vertex.entry(b).or_default().push((a, b));
    }

    let mut out = Mesh::new();
    // Vertices whose incident faces were all trimmed (inset or chain): no patch needed.
    let mut vertex_trimmed: HashSet<u32> = HashSet::new();
    let mut vertex_untrimmed: HashSet<u32> = HashSet::new();

    let dist_to_segment = |pt: V3, a: V3, b: V3| -> f64 {
        let e = sub(b, a);
        let l2 = dot(e, e).max(1e-18);
        let t = (dot(sub(pt, a), e) / l2).clamp(0.0, 1.0);
        dist(pt, lerp(a, b, t))
    };

    for (fi, face) in faces_idx.iter().enumerate() {
        let m = face.len();
        let pts: Vec<V3> = face.iter().map(|&vi| mesh.pos[vi as usize]).collect();
        // per-edge bevel flags for this face
        let mut edge_bev = vec![false; m];
        for e in 0..m {
            let a = face[e];
            let b = face[(e + 1) % m];
            let k = if a < b { (a, b) } else { (b, a) };
            edge_bev[e] = bev_edges.contains(&k);
        }
        let mut loop_pts: Vec<V3> = Vec::new();
        for ci in 0..m {
            let vtx = face[ci];
            let prev = (ci + m - 1) % m;
            let next = (ci + 1) % m;
            if edge_bev[ci] || edge_bev[prev] {
                loop_pts.push(face_corners[fi][ci]);
                vertex_trimmed.insert(vtx);
            } else if let Some(edges_here) = bev_at_vertex.get(&vtx) {
                // Corner not on a beveled edge of this face, but a beveled edge
                // ends here: replace corner by the arc chain across this corner
                // if an arc endpoint lies on this face's prev/next edges.
                let mut chain: Vec<V3> = Vec::new();
                let mut found_chain = false;
                for &(ea, eb) in edges_here {
                    let key = (ea, eb);
                    let rings = match strip_rings.get(&key) {
                        Some(r) => {
                            if vtx == ea {
                                r.0.clone()
                            } else {
                                r.1.clone()
                            }
                        }
                        None => continue,
                    };
                    if rings.len() < 2 {
                        continue;
                    }
                    let first = rings[0];
                    let last = rings[rings.len() - 1];
                    let d_prev_first = dist_to_segment(first, pts[prev], pts[ci]);
                    let d_next_first = dist_to_segment(first, pts[ci], pts[next]);
                    let d_prev_last = dist_to_segment(last, pts[prev], pts[ci]);
                    let d_next_last = dist_to_segment(last, pts[ci], pts[next]);
                    let tol = 1e-5;
                    let on_prev_first = d_prev_first < tol;
                    let on_next_first = d_next_first < tol;
                    let on_prev_last = d_prev_last < tol;
                    let on_next_last = d_next_last < tol;
                    if (on_prev_first && on_next_last) || (on_next_first && on_prev_last) {
                        found_chain = true;
                        if on_prev_first {
                            chain.extend(rings.iter().cloned());
                        } else {
                            chain.extend(rings.iter().rev().cloned());
                        }
                    }
                }
                if found_chain {
                    // loop order: prev edge -> ... -> this corner chain -> next edge
                    loop_pts.extend(chain);
                    vertex_trimmed.insert(vtx);
                } else {
                    loop_pts.push(pts[ci]);
                    vertex_untrimmed.insert(vtx);
                }
            } else {
                loop_pts.push(pts[ci]);
            }
        }
        // triangulate loop as fan from first point (convex-ish faces)
        if loop_pts.len() >= 3 {
            for i in 1..loop_pts.len() - 1 {
                out.tri(loop_pts[0], loop_pts[i], loop_pts[i + 1]);
            }
        }
    }

    // Emit strips (sorted for deterministic output)
    let mut strip_keys: Vec<(u32, u32)> = strip_rings.keys().cloned().collect();
    strip_keys.sort();
    for &(a_idx, b_idx) in &strip_keys {
        let (rings_a, rings_b) = strip_rings.get(&(a_idx, b_idx)).unwrap();
        let (a, b) = (mesh.pos[a_idx as usize], mesh.pos[b_idx as usize]);
        let faces = edge_faces.get(&(a_idx, b_idx)).cloned().unwrap_or_default();
        let _ = faces;
        // outward test using first inset segment endpoints vs edge midpoint direction:
        // desired outward = direction from segment midpoint to edge midpoint, averaged ends.
        let seg_mid_a = scale(add(rings_a[0], rings_a[segs]), 0.5);
        let seg_mid_b = scale(add(rings_b[0], rings_b[segs]), 0.5);
        let desired = add(
            norm(sub(a, seg_mid_a)),
            norm(sub(b, seg_mid_b)),
        );
        let test_n = cross(
            sub(rings_b[0], rings_a[0]),
            sub(rings_b[1.min(segs)], rings_a[0]),
        );
        let flip_strip = dot(test_n, desired) < 0.0;
        for s in 0..segs {
            if flip_strip {
                out.quad(rings_a[s], rings_a[s + 1], rings_b[s + 1], rings_b[s]);
            } else {
                out.quad(rings_a[s], rings_b[s], rings_b[s + 1], rings_a[s + 1]);
            }
        }
    }

    // corner fans
    let mut touched: HashSet<u32> = HashSet::new();
    for &(a, b) in bev_edges {
        touched.insert(a);
        touched.insert(b);
    }
    let mut v_faces: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
    for (fi, face) in faces_idx.iter().enumerate() {
        for (ci, &vi) in face.iter().enumerate() {
            v_faces.entry(vi).or_default().push((fi, ci));
        }
    }
    // degree (number of beveled edges) per touched vertex
    let mut bev_deg: HashMap<u32, usize> = HashMap::new();
    for &(a, b) in bev_edges.iter() {
        *bev_deg.entry(a).or_insert(0) += 1;
        *bev_deg.entry(b).or_insert(0) += 1;
    }
    let mut touched_sorted: Vec<u32> = touched.iter().cloned().collect();
    touched_sorted.sort();
    for &v in &touched_sorted {
        if vertex_trimmed.contains(&v) && !vertex_untrimmed.contains(&v) {
            continue;
        }
        let center = mesh.pos[v as usize];
        let mut pts: Vec<V3> = Vec::new();
        if let Some(list) = v_faces.get(&v) {
            for &(fi, ci) in list {
                pts.push(face_corners[fi][ci]);
            }
        }
        if let Some(arc) = arc_points.get(&v) {
            pts.extend(arc.iter().cloned());
        }
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        pts.dedup_by(|a, b| dist(*a, *b) < 1e-9);
        if pts.len() < 3 {
            continue;
        }
        let mut nrm = [0.0; 3];
        if let Some(list) = v_faces.get(&v) {
            for &(fi, _) in list {
                let fp: Vec<V3> = faces_idx[fi]
                    .iter()
                    .map(|&vi| mesh.pos[vi as usize])
                    .collect();
                nrm = add(nrm, poly_normal_pts(&fp));
            }
        }
        let nrm = norm(nrm);
        // Single beveled edge at this vertex with the original corner point
        // present: fan from the original vertex along the bevel arc. This
        // avoids a patch-centroid vertex lying on neighbouring face diagonals.
        if bev_deg.get(&v).cloned().unwrap_or(0) == 1 {
            if let Some(arc) = arc_points.get(&v) {
                let mut ordered: Vec<V3> = Vec::new();
                for &q in arc {
                    if ordered.last().map(|l: &V3| dist(*l, q) > 1e-9).unwrap_or(true) {
                        ordered.push(q);
                    }
                }
                if ordered.len() >= 2 {
                    let flip = dot(
                        cross(sub(ordered[0], center), sub(ordered[1], center)),
                        nrm,
                    ) < 0.0;
                    for i in 0..ordered.len() - 1 {
                        if flip {
                            out.tri(center, ordered[i + 1], ordered[i]);
                        } else {
                            out.tri(center, ordered[i], ordered[i + 1]);
                        }
                    }
                    continue;
                }
            }
        }
        let mut cen0 = [0.0; 3];
        for p in &pts {
            cen0 = add(cen0, *p);
        }
        cen0 = scale(cen0, 1.0 / pts.len() as f64);
        let u = norm(sub(pts[0], cen0));
        let wv = norm(cross(nrm, u));
        pts.sort_by(|a, b| {
            let ang = |p: &V3| {
                let d = sub(*p, cen0);
                dot(d, wv).atan2(dot(d, u))
            };
            ang(a).partial_cmp(&ang(b)).unwrap_or(std::cmp::Ordering::Equal)
        });
        let cen = cen0;
        let _ = center;
        let test_n = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]));
        let flip = dot(test_n, nrm) < 0.0;
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            if flip {
                out.tri(cen, pts[j], pts[i]);
            } else {
                out.tri(cen, pts[i], pts[j]);
            }
        }
    }

    out.weld();
    out.repair_t_junctions();
    Ok(out)
}

// ---------------- shell ----------------

pub fn shell_mesh(mesh: &Mesh, t: f64, open_top: bool) -> Result<Mesh, String> {
    if t <= 0.0 {
        return Err("shell thickness must be > 0".into());
    }
    let normals = mesh.smooth_normals();
    let (mn, mx) = mesh.bbox();
    let mut inner = Mesh::new();
    for (i, p) in mesh.pos.iter().enumerate() {
        inner.push_vert(sub(*p, scale(normals[i], t)));
    }
    let top_z = mx[2];
    for tr in &mesh.tris {
        let c = scale(
            add(
                add(mesh.pos[tr[0] as usize], mesh.pos[tr[1] as usize]),
                mesh.pos[tr[2] as usize],
            ),
            1.0 / 3.0,
        );
        if open_top && c[2] > top_z - t * 1.6 {
            continue;
        }
        inner.tris.push([tr[0], tr[2], tr[1]]); // reversed: inner surface faces inward-to-cavity
    }
    let _ = mn;
    let cut = crate::csg::subtract(mesh, &inner);
    if cut.is_empty() {
        return Err("shell: inner offset produced an empty result (thickness too large?)".into());
    }
    Ok(cut)
}

// ---------------- deforms ----------------

pub fn twist_mesh(mesh: &Mesh, total_deg: f64, z0: f64, z1: f64) -> Mesh {
    let mut m = mesh.clone();
    let span = (z1 - z0).abs().max(1e-9);
    for p in &mut m.pos {
        let f = ((p[2] - z0) / span).clamp(0.0, 1.0);
        let a = rotate_axis([p[0], p[1], 0.0], [0.0, 0.0, 1.0], total_deg * f);
        p[0] = a[0];
        p[1] = a[1];
    }
    m
}

pub fn taper_mesh(mesh: &Mesh, top_scale: f64, z0: f64, z1: f64) -> Mesh {
    let mut m = mesh.clone();
    let span = (z1 - z0).abs().max(1e-9);
    for p in &mut m.pos {
        let f = ((p[2] - z0) / span).clamp(0.0, 1.0);
        let s = 1.0 + (top_scale - 1.0) * f;
        p[0] *= s;
        p[1] *= s;
    }
    m
}

pub fn bend_mesh(mesh: &Mesh, angle_deg: f64, radius: f64) -> Mesh {
    // Bend around X axis: (y,z) arc. Points beyond the arc continue straight-ish
    // via cylindrical mapping clamped along arc length.
    let mut m = mesh.clone();
    let r = radius.max(1e-6);
    let total = angle_deg.to_radians();
    let _ = total;
    for p in &mut m.pos {
        // s = arc length from y=0 plane along current y (relative to shape min y handled by caller via move)
        let s = p[1] + r * (std::f64::consts::PI / 2.0) * 0.0 + p[1] * 0.0; // placeholder replaced below
        let _ = s;
        let arc = p[1];
        let theta = arc / r;
        let radial = r + 0.0 - p[2] * 0.0 + (p[2] - 0.0) * 0.0;
        let _ = radial;
        let rr = r - p[2] + p[2] * 0.0 - 0.0 * p[2];
        let _ = rr;
        // cylindrical bend: new_y = (r + z_off) * sin(theta), new_z = (r+z_off)*cos(theta) - r
        // where z_off measured from bend plane: use p[2] as height above bend start approximated
        let height = p[2];
        let rad = r + height;
        p[1] = rad * theta.sin();
        p[2] = rad * theta.cos() - r;
        // note: for small angles this approximates a gentle bend; documented in spec
    }
    m
}

// ---------------- gears / threads / text ----------------

pub fn gear_mesh(module: f64, teeth: usize, thickness: f64, bore: f64) -> Result<Mesh, String> {
    if teeth < 3 || module <= 0.0 || thickness <= 0.0 {
        return Err("gear: need module>0, teeth>=3, thickness>0".into());
    }
    let rp = module * teeth as f64 / 2.0;
    let rtip = rp + module;
    let rroot = (rp - 1.25 * module).max(0.05 * rp);
    let pitch = 2.0 * std::f64::consts::PI / teeth as f64;
    // trapezoid tooth: fractions of pitch: root run, rise, tip, fall
    let (f_rise, f_tip) = (0.28, 0.42);
    let mut outline: Vec<[f64; 2]> = Vec::new();
    for k in 0..teeth {
        let a0 = pitch * k as f64;
        let pts = [
            (a0, rroot),
            (a0 + pitch * 0.18, rroot),
            (a0 + pitch * f_rise, rtip),
            (a0 + pitch * (1.0 - f_rise) * 0.5 + pitch * 0.25, rtip),
            (a0 + pitch * f_tip + pitch * 0.21, rtip),
            (a0 + pitch * 0.82, rroot),
        ];
        // simpler symmetric tooth:
        let tooth = [
            (a0, rroot),
            (a0 + pitch * 0.30, rroot),
            (a0 + pitch * 0.42, rtip),
            (a0 + pitch * 0.58, rtip),
            (a0 + pitch * 0.70, rroot),
        ];
        let _ = pts;
        for (ang, r) in tooth {
            outline.push([r * ang.cos(), r * ang.sin()]);
        }
    }
    let mut m = extrude_poly(&outline, -thickness / 2.0, thickness / 2.0)?;
    if bore > 1e-9 {
        let hole = prim_cyl(bore, thickness * 3.0, 32.min(64), 0);
        m = crate::csg::subtract(&m, &hole);
    }
    Ok(m)
}

pub fn thread_mesh(r: f64, h: f64, pitch: f64) -> Result<Mesh, String> {
    if r <= 0.0 || h <= 0.0 || pitch <= 0.0 {
        return Err("thread: radius, height and pitch must be > 0".into());
    }
    let turns = (h / pitch).max(1.0);
    let steps_per_turn = 24usize.min(48);
    let n = ((turns * steps_per_turn as f64) as usize).max(8);
    let tube_r = pitch * 0.30;
    let seg = 6usize;
    let mut m = Mesh::new();
    let mut prev_ring: Vec<V3> = Vec::new();
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let theta = f * turns * 2.0 * std::f64::consts::PI;
        let center = [r * theta.cos(), r * theta.sin(), f * h];
        let radial = [theta.cos(), theta.sin(), 0.0];
        let ring: Vec<V3> = (0..seg)
            .map(|s| {
                let a = 2.0 * std::f64::consts::PI * s as f64 / seg as f64;
                add(
                    center,
                    add(scale(radial, a.cos() * tube_r), [0.0, 0.0, a.sin() * tube_r]),
                )
            })
            .collect();
        if i > 0 {
            for s in 0..seg {
                let t = (s + 1) % seg;
                m.quad(prev_ring[s], prev_ring[t], ring[t], ring[s]);
            }
        }
        prev_ring = ring;
    }
    m.weld();
    Ok(m)
}

// Tiny 5x7 block font (uppercase, digits, basic punctuation). Rows top->bottom, '#' = filled.
pub fn glyph_rows(ch: char) -> Option<[&'static str; 7]> {
    let rows: [&str; 7] = match ch {
        'A' => [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
        'B' => ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
        'C' => [" ####", "#    ", "#    ", "#    ", "#    ", "#    ", " ####"],
        'D' => ["#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "],
        'E' => ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
        'F' => ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
        'G' => [" ####", "#    ", "#    ", "#  ##", "#   #", "#   #", " ####"],
        'H' => ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
        'I' => ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "#####"],
        'J' => ["#####", "    #", "    #", "    #", "    #", "#   #", " ### "],
        'K' => ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
        'L' => ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
        'M' => ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
        'N' => ["#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"],
        'O' => [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
        'P' => ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
        'Q' => [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
        'R' => ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
        'S' => [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
        'T' => ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
        'U' => ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
        'V' => ["#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "],
        'W' => ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
        'X' => ["#   #", " # # ", "  #  ", "  #  ", "  #  ", " # # ", "#   #"],
        'Y' => ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
        'Z' => ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
        '0' => [" ### ", "#  ##", "# # #", "# # #", "##  #", "#   #", " ### "],
        '1' => ["  #  ", " ##  ", "# #  ", "  #  ", "  #  ", "  #  ", "#####"],
        '2' => [" ### ", "#   #", "    #", "  ## ", " #   ", "#    ", "#####"],
        '3' => [" ### ", "#   #", "    #", "  ## ", "    #", "#   #", " ### "],
        '4' => ["   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "],
        '5' => ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
        '6' => [" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "],
        '7' => ["#####", "    #", "   # ", "  #  ", "  #  ", "  #  ", "  #  "],
        '8' => [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
        '9' => [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "],
        ' ' => ["     ", "     ", "     ", "     ", "     ", "     ", "     "],
        '-' => ["     ", "     ", "     ", "#####", "     ", "     ", "     "],
        '_' => ["     ", "     ", "     ", "     ", "     ", "     ", "#####"],
        '+' => ["     ", "  #  ", "  #  ", "#####", "  #  ", "  #  ", "     "],
        '.' => ["     ", "     ", "     ", "     ", "     ", "  #  ", "  #  "],
        '!' => ["  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "     ", "  #  "],
        '\'' => ["  #  ", "  #  ", " #   ", "     ", "     ", "     ", "     "],
        _ => return None,
    };
    Some(rows)
}

pub fn text_mesh(text: &str, size: f64, depth: f64) -> Result<Mesh, String> {
    if text.is_empty() {
        return Err("text3d: empty text".into());
    }
    let cell = size / 7.0;
    let mut meshes: Vec<Mesh> = Vec::new();
    let mut cursor_x = 0.0f64;
    for ch in text.chars() {
        let up = ch.to_ascii_uppercase();
        let rows = glyph_rows(up).ok_or_else(|| {
            format!("text3d: unsupported character '{ch}' (use A-Z, 0-9, space, - _ + . ! ')")
        })?;
        for (ri, row) in rows.iter().enumerate() {
            let z = (6 - ri) as f64 * cell;
            let bytes = row.as_bytes();
            let mut ci = 0usize;
            while ci < 5 {
                if bytes[ci] == b'#' {
                    let start = ci;
                    while ci < 5 && bytes[ci] == b'#' {
                        ci += 1;
                    }
                    let run = (ci - start) as f64;
                    let mut b = prim_box(run * cell, cell, depth);
                    b.translate([
                        cursor_x + (start as f64 * cell) + run * cell / 2.0,
                        z + cell / 2.0,
                        depth / 2.0,
                    ]);
                    meshes.push(b);
                } else {
                    ci += 1;
                }
            }
        }
        cursor_x += 6.0 * cell;
    }
    // center horizontally
    let total_w = cursor_x - cell;
    let mut m = Mesh::joined(&meshes);
    m.translate([-total_w / 2.0, -size / 2.0, 0.0]);
    m.weld();
    Ok(m)
}

// ---------------- load OBJ / STL ----------------

pub fn load_mesh_file(path: &Path) -> Result<Mesh, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "obj" => load_obj(path),
        "stl" => load_stl(path),
        _ => Err(format!(
            "load: unsupported extension '.{ext}' (use .obj or .stl)"
        )),
    }
}

pub fn load_obj(path: &Path) -> Result<Mesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("load {}: {e}", path.display()))?;
    let mut m = Mesh::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                m.push_vert([x, y, z]);
            }
            Some("f") => {
                let idxs: Vec<u32> = parts
                    .filter_map(|tok| {
                        let head = tok.split('/').next()?;
                        let v: i64 = head.parse().ok()?;
                        Some(if v < 0 {
                            (m.pos.len() as i64 + v) as u32
                        } else {
                            (v - 1) as u32
                        })
                    })
                    .collect();
                if idxs.len() >= 3 {
                    for i in 1..idxs.len() - 1 {
                        m.tris.push([idxs[0], idxs[i], idxs[i + 1]]);
                    }
                }
            }
            _ => {}
        }
    }
    if m.tris.is_empty() {
        return Err(format!("load {}: no faces found in OBJ", path.display()));
    }
    m.weld();
    Ok(m)
}

pub fn load_stl(path: &Path) -> Result<Mesh, String> {
    let data = std::fs::read(path).map_err(|e| format!("load {}: {e}", path.display()))?;
    if data.len() >= 84 {
        let n = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
        if 84 + n * 50 == data.len() || 84 + n * 50 <= data.len() {
            let mut m = Mesh::new();
            for i in 0..n {
                let off = 84 + i * 50;
                let mut vs = [[0.0f64; 3]; 3];
                for k in 0..3 {
                    let o = off + 12 + k * 12;
                    vs[k] = [
                        f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as f64,
                        f32::from_le_bytes([data[o + 4], data[o + 5], data[o + 6], data[o + 7]])
                            as f64,
                        f32::from_le_bytes([data[o + 8], data[o + 9], data[o + 10], data[o + 11]])
                            as f64,
                    ];
                }
                m.tri(vs[0], vs[1], vs[2]);
            }
            m.weld();
            return Ok(m);
        }
    }
    // ASCII STL
    let text = String::from_utf8_lossy(&data);
    let mut m = Mesh::new();
    let mut vs: Vec<V3> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if nums.len() >= 3 {
                vs.push([nums[0], nums[1], nums[2]]);
                if vs.len() == 3 {
                    m.tri(vs[0], vs[1], vs[2]);
                    vs.clear();
                }
            }
        }
    }
    if m.tris.is_empty() {
        return Err(format!("load {}: no triangles found in STL", path.display()));
    }
    m.weld();
    Ok(m)
}
