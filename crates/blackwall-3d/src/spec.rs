//! Compact agent-facing language spec, sliced by topic so an agent pays
//! only for the slice it needs (~700 tokens for the core slice).

pub fn spec_text(topic: Option<&str>) -> String {
    match topic {
        None | Some("") | Some("core") => CORE.into(),
        Some("materials") => MATERIALS.into(),
        Some("anim") | Some("animation") => ANIM.into(),
        Some("scene") => SCENE.into(),
        Some("ops") => OPS.into(),
        Some(t) => format!(
            "unknown topic '{t}'. topics: core (default), materials, anim, scene, ops\n\n{}",
            CORE
        ),
    }
}

const CORE: &str = r##"Blackwall 3D scripts (.pipe): metres, Z-up, degrees. One statement per line;
'|' continues a pipeline across lines. '#' comments. Parts starting with '_' are
templates (excluded from the scene); prefix helpers with '_'. Parts used as the other side of add/cut/join/inst are consumed (removed from the scene) - only final assignments render.

Shapes (centred at origin unless z0=): box(w,d,h), cyl(r,h,segs=24,axis=z|x|y),
cone(r_bottom,r_top,h), sphere(r,segs=24,rings=16), icosphere(r,detail=1),
torus(R,tube,segs=,rings=), revolve([(r,z)...],segs=48), extrude2d([(x,y)...],z0,z1),
tube(path,[r0,r1],segs=), arc_tube(center=,rx=,rz=,start=,end=,r=),
sweep(profile2d,path), loft([ring,...]), sheet(rows=[[pt...]...],t=),
gear(module=,teeth=,thickness=,bore=), thread(r,h,pitch=), text3d("HI",size=,depth=),
load("f.obj") / load("f.stl") (yup=true rotates Y-up files). at=(x,y,z) moves a shape.

Pipeline ops: move(x,y,z)|move((x,y,z)), rot(x,y,z,origin=), scale(s)|scale(x,y,z),
mirror(x|y|z), align_z0(z), add(p,at=[pts]), cut(p,at=[pts]), intersect(p),
join([..]), inst(p,at=[pts],rot=[(x,y,z)...],scale=), array(p,n,step), radial(p,n),
bevel(vertical|horizontal|all|top|bottom, w, segs=1), shell(t,open_top=true),
subsurf(n), smooth(n) pipeline / bare smooth(n) statement = smooth all later parts,
flat(), twist(deg), taper(top_scale), bend(deg,radius=), mat(preset,color=,...).
Also a+b = add, a-b = cut (parts). One material per part: keep coloured pieces separate.

Example:
plate = box(4,2,0.4,z0=0) | bevel(vertical,0.2,segs=2)
  | cut(cyl(0.5,0.6), at=[(1.4,0.5,0),(-1.4,0.5,0)])
  | mat("steel", roughness=0.3)

Vars: w = 2.0 top-level; used in exprs. def f(a,b=1) = expr (params usable in defaults).
Comprehensions: [expr for x in xs for y in ys if cond]. xs from range(n)|range(a,b,step).
Math (sin/cos/tan take DEGREES; radians(x) converts): abs,min,max,sqrt,floor,ceil,round,
pow,lerp,clamp(x,lo,hi),ease(t),wave(x,y),rand(i,seed=),len,spline(pts,n),resample(pts,n).
Ternary: value if cond else other. and/or/not, == != < > <= >=.
Colours sRGB: (0.8,0.1,0.1) or "#cc2222".

Complete example (copy this shape):
mug = cyl(0.32,0.55,segs=48,z0=0.8) | cut(cyl(0.28,0.62,segs=48,z0=0.84)) | mat("ceramic",color=(0.85,0.25,0.2))
handle = arc_tube(center=(0.295,0,1.07),rx=0.2,rz=0.14,start=-90,end=90,r=0.032,segs=20)
mug = mug | add(handle)
table = box(3.2,2.2,0.08,z0=0.72) | mat("wood",color=(0.42,0.28,0.16))
world(strength=0.5)
light("area",at=(-2.2,-1.6,3.2),look=(0,0,0.9),power=260,size=2.2)
camera((1.7,-2.1,1.7),(0,0,0.95),fov=38)
render(size=(960,720),spp=48)

Rules that prevent most failures:
- Every renderable scene needs camera() + light() or world(). Frame the subject:
  camera distance about 2-4x the subject's size, look at its centre.
- Cut tools must extend PAST the faces they cut (taller/longer than the part,
  sticking out both sides for through-holes). A tool ending inside the part
  leaves a sealed void / leak (WT=LEAK, pieces=2).
- join() merges without booleans: never boolean (add/cut) a joined part later.
  Use add() to fuse solids you will cut afterwards.
- Parts only touching at a face (no volume overlap) do not fuse: overlap
  volumes by a few % or position ends inside the other part.
- One material per part (join keeps the first part's material).

Workflow: build -> read the per-part checks (WT=ok means watertight; vol/bbox in metres)
-> fix warnings (cut misses, near-touch gaps) -> render a preview -> final GLB/PNG.
Ask for topic 'materials', 'anim', 'scene' or 'ops' only when needed."##;

const MATERIALS: &str = r#"Materials: | mat("preset", color=, metallic=, roughness=, emission=,
alpha=, clearcoat=, shader=, scale=, bump=, rough_var=, texture=, rough_tex=, bump_tex=, tscale=)
Presets: steel, chrome, gold, copper, plastic, ceramic, porcelain, wood, marble, glass,
water, mirror, rubber, neon, leaf, bark, stone, skin, fabric. Unknown preset = warning + grey.
Procedural shaders (computed in-renderer, stored in GLB extras): wood, marble, brick,
checker, stripes, noise, voronoi, plaster, ripple, dirt, grass. scale= pattern size,
bump= relief strength. Textures are world-planar mapped (tscale= tiles per metre);
bake PBR sets with the texture action, then texture=/rough_tex=/bump_tex=.
alpha<1 or transmission= (glass/water) refracts. emission= glows (neon preset).
Light power is watts with inverse-square falloff: ~10W at 0.5m for a small part,
~300W at 2-3m for a table scene. Split at=[p1,p2..] gives each light the FULL power."#;

const ANIM: &str = r#"Animation: render(frames=N, fps=F) re-runs the script per frame with
t (seconds), frame, frames, fps set. Animate anything with expressions:
  arm | rot(40*sin(radians(180*t)),0,0,origin=(0,0,1))
Camera orbits: camera((5*sin(radians(a)),-5*cos(radians(a)),2),(0,0,1)) with a=360*frame/frames.
Output: GIF (looping preview), PNG frame sequence, or Y4M frames file. Keep spp low (8-16)
for animation previews; 24-32 for finals."#;

const SCENE: &str = r#"Scene statements: light("point"|"area"|"spot"|"sun", at=, look=, power=,
size=, color=, angle=) — at= takes a list for rows of lights.
world(color=, strength=) gradient sky; world(physical=2, sun=(x,y,z)) sky + sun light
(sun tuple points TOWARD the sun). camera((x,y,z) at, (x,y,z) look, fov=40).
render(size=(w,h), spp=32, transparent=true) — transparent drops the sky backdrop (alpha PNG).
group("level/walls", ["wall","door"], pivot=(x,y,z)) — named node hierarchy in scene GLB.
Game assets: model once at origin bottom z=0, place copies with inst(), one part per
material/moving piece, low segs (6-12) + flat() for low-poly. GLB is Y-up glTF 2.0 with
PBR materials, lights and camera; OBJ/STL are Z-up metres."#;

const OPS: &str = r#"Ops detail:
- add/cut/intersect: exact BSP booleans. at=[...] applies the tool at many points
  (bolt patterns, pegboards in one call). A cut whose tool misses warns "cut tool misses".
- join(): merges meshes WITHOUT booleans (fast for trees/foliage; overlaps fine, not watertight).
- bevel(sel,w,segs): segs=1 chamfer, segs>1 rounded. Widths auto-shrink if too large for a face.
- shell(t): hollows by inner offset, open at top by default. shell(t,open_top=false) sealed.
- subsurf(n): smooths coarse cages (faces x4 per level — keep n<=3 and base faces low).
- smooth(n) pipeline: Laplacian-smoothing geometry. flat(): faceted shading.
- twist(deg): rotates around Z proportional to z. taper(s): scales xy to s at top.
  bend(deg,radius=): cylindrical bend around X.
- array(p,n,(dx,dy,dz)) / radial(p,n): joined copies (good as cut tools).
- inst(p,at=[...],rot=[...]): scene copies sharing the source mesh in GLB.
Checks catch: cut misses, empty parts, near-touch gaps (<0.02), non-watertight (WT=LEAK; WT=near = a few sliver seam edges left, visually closed - fine for display/game assets, chase WT=ok for 3D printing),
pieces>1 when you meant one solid. revolve auto-caps profile ends with r>0; include (0,z)
profile points for open vessels (then shell()). Spline+revolve makes vases/pawns/bottles."#;
