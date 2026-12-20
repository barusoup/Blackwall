//! Small f64 3D vector/matrix helpers (metres, Z-up, degrees at the DSL edge).

pub type V3 = [f64; 3];

pub fn v(x: f64, y: f64, z: f64) -> V3 {
    [x, y, z]
}
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn neg(a: V3) -> V3 {
    [-a[0], -a[1], -a[2]]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn norm(a: V3) -> V3 {
    let l = len(a);
    if l < 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        scale(a, 1.0 / l)
    }
}
pub fn lerp(a: V3, b: V3, t: f64) -> V3 {
    add(a, scale(sub(b, a), t))
}
pub fn dist(a: V3, b: V3) -> f64 {
    len(sub(a, b))
}

/// Column-major 4x4 affine helpers, enough for node transforms.
pub type Mat4 = [f64; 16];

pub fn mat_identity() -> Mat4 {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

pub fn mat_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut o = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + r] * b[c * 4 + k];
            }
            o[c * 4 + r] = s;
        }
    }
    o
}

pub fn mat_point(m: Mat4, p: V3) -> V3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

pub fn mat_dir(m: Mat4, p: V3) -> V3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2],
    ]
}

pub fn mat_transpose3(m: Mat4) -> Mat4 {
    // Transpose of upper 3x3 (adequate for normal transforms of uniform-ish matrices
    // combined with renormalization at use sites).
    let mut o = m;
    for r in 0..3 {
        for c in 0..3 {
            o[c * 4 + r] = m[r * 4 + c];
        }
    }
    o
}

pub fn mat_from_rt(euler_deg: V3, translation: V3, scale3: V3) -> Mat4 {
    let (rx, ry, rz) = (
        euler_deg[0].to_radians(),
        euler_deg[1].to_radians(),
        euler_deg[2].to_radians(),
    );
    let (sx, cx) = (rx.sin(), rx.cos());
    let (sy, cy) = (ry.sin(), ry.cos());
    let (sz, cz) = (rz.sin(), rz.cos());
    // R = Rz * Ry * Rx (column-major entries)
    let r: Mat4 = [
        cz * cy,
        cz * sy * sx + sz * cx,
        cz * sy * cx - sz * sx,
        0.0,
        -sz * cy,
        -sz * sy * sx + cz * cx,
        -sz * sy * cx - cz * sx,
        0.0,
        -sy,
        cy * sx,
        cy * cx,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let s: Mat4 = [
        scale3[0], 0.0, 0.0, 0.0, //
        0.0, scale3[1], 0.0, 0.0, //
        0.0, 0.0, scale3[2], 0.0, //
        translation[0], translation[1], translation[2], 1.0,
    ];
    mat_mul(r, s)
}

pub fn mat_inverse(m: Mat4) -> Option<Mat4> {
    // General 4x4 inverse via adjugate (affine matrices from our builders are invertible).
    let m00 = m[0];
    let m01 = m[1];
    let m02 = m[2];
    let m03 = m[3];
    let m10 = m[4];
    let m11 = m[5];
    let m12 = m[6];
    let m13 = m[7];
    let m20 = m[8];
    let m21 = m[9];
    let m22 = m[10];
    let m23 = m[11];
    let m30 = m[12];
    let m31 = m[13];
    let m32 = m[14];
    let m33 = m[15];
    let b00 = m00 * m11 - m01 * m10;
    let b01 = m00 * m12 - m02 * m10;
    let b02 = m00 * m13 - m03 * m10;
    let b03 = m01 * m12 - m02 * m11;
    let b04 = m01 * m13 - m03 * m11;
    let b05 = m02 * m13 - m03 * m12;
    let b06 = m20 * m31 - m21 * m30;
    let b07 = m20 * m32 - m22 * m30;
    let b08 = m20 * m33 - m23 * m30;
    let b09 = m21 * m32 - m22 * m31;
    let b10 = m21 * m33 - m23 * m31;
    let b11 = m22 * m33 - m23 * m32;
    let mut det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if det.abs() < 1e-14 {
        return None;
    }
    det = 1.0 / det;
    Some([
        (m11 * b11 - m12 * b10 + m13 * b09) * det,
        (m02 * b10 - m01 * b11 - m03 * b09) * det,
        (m31 * b05 - m32 * b04 + m33 * b03) * det,
        (m22 * b04 - m21 * b05 - m23 * b03) * det,
        (m12 * b08 - m10 * b11 - m13 * b07) * det,
        (m00 * b11 - m02 * b08 + m03 * b07) * det,
        (m32 * b02 - m30 * b05 - m33 * b01) * det,
        (m20 * b05 - m22 * b02 + m23 * b01) * det,
        (m10 * b10 - m11 * b08 + m13 * b06) * det,
        (m01 * b08 - m00 * b10 - m03 * b06) * det,
        (m30 * b04 - m31 * b02 + m33 * b00) * det,
        (m21 * b02 - m20 * b04 - m23 * b00) * det,
        (m11 * b07 - m12 * b06 - m10 * b09) * det,
        (m00 * b06 - m01 * b07 + m02 * b09) * det,
        (m31 * b01 - m30 * b03 - m32 * b00) * det,
        (m20 * b03 - m21 * b01 + m22 * b00) * det,
    ])
}

/// Axis-angle rotation of vector `p` around unit `axis` by `deg` degrees.
pub fn rotate_axis(p: V3, axis: V3, deg: f64) -> V3 {
    let a = deg.to_radians();
    let (s, c) = (a.sin(), a.cos());
    add(
        add(scale(p, c), scale(cross(axis, p), s)),
        scale(axis, dot(axis, p) * (1.0 - c)),
    )
}

pub fn rotate_euler(p: V3, euler_deg: V3) -> V3 {
    // Apply X then Y then Z rotations.
    let mut q = p;
    q = rotate_axis(q, [1.0, 0.0, 0.0], euler_deg[0]);
    q = rotate_axis(q, [0.0, 1.0, 0.0], euler_deg[1]);
    q = rotate_axis(q, [0.0, 0.0, 1.0], euler_deg[2]);
    q
}

pub fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(c: f64) -> f64 {
    let c = c.max(0.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub fn parse_color(s: &str) -> Option<V3> {
    let s = s.trim().trim_start_matches('#');
    if s.len() == 6 {
        let r = u8::from_str_radix(&s[0..2], 16).ok()?;
        let g = u8::from_str_radix(&s[2..4], 16).ok()?;
        let b = u8::from_str_radix(&s[4..6], 16).ok()?;
        Some([r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0])
    } else {
        None
    }
}
