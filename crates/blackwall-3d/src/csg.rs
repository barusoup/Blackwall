//! Polygon BSP boolean operations (union / subtract / intersect) in the
//! classic plane-splitting style. Inputs should be closed, consistently
//! oriented meshes; outputs are welded triangle meshes.

use crate::math3::*;
use crate::mesh::Mesh;

const EPS: f64 = 1e-5;
const COPLANAR: i32 = 0;
const FRONT: i32 = 1;
const BACK: i32 = 2;
const SPANNING: i32 = 3;

#[derive(Clone, Debug)]
struct Plane {
    n: V3,
    w: f64,
}

impl Plane {
    fn from_points(a: V3, b: V3, c: V3) -> Plane {
        let n = norm(cross(sub(b, a), sub(c, a)));
        Plane {
            n,
            w: dot(n, a),
        }
    }
    fn flip(&mut self) {
        self.n = neg(self.n);
        self.w = -self.w;
    }
    fn classify(&self, p: V3) -> i32 {
        let t = dot(self.n, p) - self.w;
        if t < -EPS {
            BACK
        } else if t > EPS {
            FRONT
        } else {
            COPLANAR
        }
    }
    fn split_polygon(
        &self,
        poly: &[V3],
        coplanar_front: &mut Vec<Vec<V3>>,
        coplanar_back: &mut Vec<Vec<V3>>,
        front: &mut Vec<Vec<V3>>,
        back: &mut Vec<Vec<V3>>,
    ) {
        let mut ptype = 0i32;
        let types: Vec<i32> = poly.iter().map(|&p| self.classify(p)).collect();
        for &t in &types {
            ptype |= t;
        }
        match ptype {
            COPLANAR => {
                if dot(self.n, poly_normal(poly)) > 0.0 {
                    coplanar_front.push(poly.to_vec());
                } else {
                    coplanar_back.push(poly.to_vec());
                }
            }
            FRONT => front.push(poly.to_vec()),
            BACK => back.push(poly.to_vec()),
            _ => {
                // spanning
                let mut f: Vec<V3> = Vec::new();
                let mut b: Vec<V3> = Vec::new();
                let n = poly.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let ti = types[i];
                    let tj = types[j];
                    let vi = poly[i];
                    let vj = poly[j];
                    if ti != BACK {
                        f.push(vi);
                    }
                    if ti != FRONT {
                        b.push(vi);
                    }
                    if (ti | tj) == SPANNING {
                        let denom = dot(self.n, sub(vj, vi));
                        let t = if denom.abs() < 1e-12 {
                            0.5
                        } else {
                            (self.w - dot(self.n, vi)) / denom
                        };
                        let v = lerp(vi, vj, t);
                        f.push(v);
                        b.push(v);
                    }
                }
                if f.len() >= 3 {
                    front.push(f);
                }
                if b.len() >= 3 {
                    back.push(b);
                }
            }
        }
    }
}

fn poly_normal(poly: &[V3]) -> V3 {
    if poly.len() < 3 {
        return [0.0, 0.0, 1.0];
    }
    // Newell's method
    let mut n = [0.0; 3];
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    norm(n)
}

#[derive(Clone, Debug)]
struct Node {
    plane: Option<Plane>,
    front: Option<Box<Node>>,
    back: Option<Box<Node>>,
    polygons: Vec<Vec<V3>>,
}

impl Node {
    fn new(polygons: Vec<Vec<V3>>) -> Node {
        let mut node = Node {
            plane: None,
            front: None,
            back: None,
            polygons: Vec::new(),
        };
        node.build(polygons);
        node
    }

    fn build(&mut self, polygons: Vec<Vec<V3>>) {
        if polygons.is_empty() {
            return;
        }
        if self.plane.is_none() {
            let p = &polygons[0];
            self.plane = Some(Plane::from_points(p[0], p[1], p[2]));
        }
        let plane = self.plane.clone().unwrap();
        let mut front: Vec<Vec<V3>> = Vec::new();
        let mut back: Vec<Vec<V3>> = Vec::new();
        for poly in polygons {
            let mut cf = Vec::new();
            let mut cb = Vec::new();
            plane.split_polygon(&poly, &mut cf, &mut cb, &mut front, &mut back);
            self.polygons.extend(cf);
            self.polygons.extend(cb);
        }
        if let Some(f) = &mut self.front {
            f.build(front);
        } else if !front.is_empty() {
            self.front = Some(Box::new(Node::new(front)));
        }
        if let Some(b) = &mut self.back {
            b.build(back);
        } else if !back.is_empty() {
            self.back = Some(Box::new(Node::new(back)));
        }
    }

    fn clip_polygons(&self, polygons: Vec<Vec<V3>>) -> Vec<Vec<V3>> {
        if self.plane.is_none() {
            return polygons;
        }
        let plane = self.plane.clone().unwrap();
        let mut coplanar: Vec<Vec<V3>> = Vec::new();
        let mut front: Vec<Vec<V3>> = Vec::new();
        let mut back: Vec<Vec<V3>> = Vec::new();
        for poly in polygons {
            let mut cf: Vec<Vec<V3>> = Vec::new();
            let mut cb: Vec<Vec<V3>> = Vec::new();
            plane.split_polygon(&poly, &mut cf, &mut cb, &mut front, &mut back);
            // csg.js clipPolygons routes coplanar-front to front, coplanar-back to back.
            front.extend(cf);
            back.extend(cb);
            let _ = coplanar;
        }
        if let Some(f) = &self.front {
            front = f.clip_polygons(front);
        }
        if let Some(b) = &self.back {
            back = b.clip_polygons(back);
        } else {
            back.clear();
        }
        front.extend(back);
        front
    }

    fn clip_to(&mut self, other: &Node) {
        self.polygons = other.clip_polygons(self.polygons.clone());
        if let Some(f) = &mut self.front {
            f.clip_to(other);
        }
        if let Some(b) = &mut self.back {
            b.clip_to(other);
        }
    }

    fn invert(&mut self) {
        for p in &mut self.polygons {
            p.reverse();
        }
        if let Some(pl) = &mut self.plane {
            pl.flip();
        }
        if let Some(f) = &mut self.front {
            f.invert();
        }
        if let Some(b) = &mut self.back {
            b.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn all_polygons(&self, out: &mut Vec<Vec<V3>>) {
        out.extend(self.polygons.iter().cloned());
        if let Some(f) = &self.front {
            f.all_polygons(out);
        }
        if let Some(b) = &self.back {
            b.all_polygons(out);
        }
    }
}

fn mesh_to_polygons(mesh: &Mesh) -> Vec<Vec<V3>> {
    let mut polys: Vec<Vec<V3>> = mesh
        .tris
        .iter()
        .map(|t| {
            vec![
                mesh.pos[t[0] as usize],
                mesh.pos[t[1] as usize],
                mesh.pos[t[2] as usize],
            ]
        })
        .collect();
    // Deterministic shuffle: BSP trees built from ring-ordered meshes are
    // degenerate (deep recursion). A fixed-seed shuffle keeps depth ~log n.
    let mut seed: u64 = 0x2545f491 ^ (polys.len() as u64).wrapping_mul(0x9e3779b1);
    let next = |seed: &mut u64| -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    let n = polys.len();
    for i in (1..n).rev() {
        let j = (next(&mut seed) % ((i + 1) as u64)) as usize;
        polys.swap(i, j);
    }
    polys
}

fn polygons_to_mesh(polys: &[Vec<V3>]) -> Mesh {
    let mut m = Mesh::new();
    for p in polys {
        if p.len() >= 3 {
            for i in 1..p.len() - 1 {
                m.tri(p[0], p[i], p[i + 1]);
            }
        }
    }
    m.weld();
    for _ in 0..3 {
        m.repair_t_junctions();
        m.remove_coplanar_duplicates();
    }
    m.repair_t_junctions();
    m
}

fn orient_outward(mesh: &Mesh) -> Mesh {
    // If signed volume is negative, flip winding so booleans see outward normals.
    if mesh.signed_volume() < 0.0 {
        mesh.reversed()
    } else {
        mesh.clone()
    }
}

fn csg_op(a: &Mesh, b: &Mesh, op: CsgOp) -> Mesh {
    let a = orient_outward(a);
    let b = orient_outward(b);
    let mut na = Node::new(mesh_to_polygons(&a));
    let mut nb = Node::new(mesh_to_polygons(&b));
    match op {
        CsgOp::Union => {
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            na.build(nb_polygons(&nb));
        }
        CsgOp::Subtract => {
            na.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            na.build(nb_polygons(&nb));
            na.invert();
        }
        CsgOp::Intersect => {
            na.invert();
            nb.clip_to(&na);
            nb.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            na.build(nb_polygons(&nb));
            na.invert();
        }
    }
    let mut polys = Vec::new();
    na.all_polygons(&mut polys);
    polygons_to_mesh(&polys)
}

fn nb_polygons(n: &Node) -> Vec<Vec<V3>> {
    let mut v = Vec::new();
    n.all_polygons(&mut v);
    v
}

#[derive(Clone, Copy, PartialEq)]
pub enum CsgOp {
    Union,
    Subtract,
    Intersect,
}

pub fn union(a: &Mesh, b: &Mesh) -> Mesh {
    csg_op(a, b, CsgOp::Union)
}
pub fn subtract(a: &Mesh, b: &Mesh) -> Mesh {
    csg_op(a, b, CsgOp::Subtract)
}
pub fn intersect(a: &Mesh, b: &Mesh) -> Mesh {
    csg_op(a, b, CsgOp::Intersect)
}
