//! Scene graph: named parts with materials and optional node transforms,
//! lights, camera, world and animation settings.

use crate::material::Material;
use crate::math3::*;
use crate::mesh::Mesh;

#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub mesh: Mesh,
    pub material: Material,
    /// Optional node transform (used by `inst`); world geometry = transform * mesh.
    pub transform: Option<Mat4>,
    /// Crease angle (degrees) for shading/export normals; 180 = fully smooth-ish by angle grouping at 180 means everything averages.
    pub crease_deg: f32,
    pub smooth_iterations: usize,
    /// Variable this part was last assigned to (for consumed-part tracking).
    pub source_var: Option<String>,
}

impl Part {
    pub fn new(name: &str, mesh: Mesh) -> Part {
        Part {
            name: name.to_string(),
            mesh,
            material: Material::default(),
            transform: None,
            crease_deg: 55.0,
            smooth_iterations: 0,
            source_var: None,
        }
    }
    pub fn baked(&self) -> Mesh {
        if self.smooth_iterations > 0 {
            let m = crate::mesh::laplacian(&self.mesh, self.smooth_iterations, 0.5);
            return match self.transform {
                Some(t) => {
                    let mut mm = m;
                    mm.transform(t);
                    mm
                }
                None => m,
            };
        }
        match self.transform {
            Some(t) => {
                let mut m = self.mesh.clone();
                m.transform(t);
                m
            }
            None => self.mesh.clone(),
        }
    }
    pub fn bake_in_place(&mut self) {
        let b = self.baked();
        self.mesh = b;
        self.transform = None;
        self.smooth_iterations = 0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Point,
    Area,
    Spot,
    Sun,
}

#[derive(Clone, Debug)]
pub struct Light {
    pub kind: LightKind,
    pub name: String,
    pub at: V3,
    pub look: V3,
    pub power: f64,
    pub color: V3,
    pub size: f64,
    pub angle_deg: f64,
}

impl Default for Light {
    fn default() -> Self {
        Light {
            kind: LightKind::Point,
            name: String::new(),
            at: [2.0, -2.0, 3.0],
            look: [0.0, 0.0, 0.0],
            power: 100.0,
            color: [1.0, 1.0, 1.0],
            size: 1.0,
            angle_deg: 45.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub at: V3,
    pub look: V3,
    pub fov_deg: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            at: [4.0, -5.0, 3.0],
            look: [0.0, 0.0, 0.5],
            fov_deg: 40.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct World {
    pub color: V3,
    pub strength: f64,
    pub physical: f64,
    pub sun_dir: V3,
    pub sun_strength: f64,
    pub has_sky: bool,
}

impl Default for World {
    fn default() -> Self {
        World {
            color: [0.25, 0.27, 0.3],
            strength: 0.6,
            physical: 0.0,
            sun_dir: [0.0, 0.0, 1.0],
            sun_strength: 0.0,
            has_sky: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Group {
    pub name: String,
    pub children: Vec<String>,
    pub pivot: V3,
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub parts: Vec<Part>,
    pub lights: Vec<Light>,
    pub camera: Option<Camera>,
    pub world: World,
    pub groups: Vec<Group>,
    pub warnings: Vec<String>,
    pub render_size: (u32, u32),
    pub render_spp: u32,
    pub transparent: bool,
}

impl Scene {
    pub fn new() -> Scene {
        Scene {
            render_size: (960, 720),
            render_spp: 32,
            transparent: false,
            ..Default::default()
        }
    }
    pub fn part_index(&self, name: &str) -> Option<usize> {
        self.parts.iter().position(|p| p.name == name)
    }
}
