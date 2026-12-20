//! Minimal PNG encoder (stored DEFLATE blocks — valid, no compression) and
//! PNG/JPEG decoding via the `image` crate. RGBA8 buffers throughout.

use std::path::Path;

pub struct Image {
    pub w: u32,
    pub h: u32,
    /// RGBA8 row-major
    pub rgba: Vec<u8>,
}

impl Image {
    pub fn new(w: u32, h: u32) -> Image {
        Image {
            w,
            h,
            rgba: vec![0u8; (w * h * 4) as usize],
        }
    }
    pub fn set(&mut self, x: u32, y: u32, px: [u8; 4]) {
        if x < self.w && y < self.h {
            let i = ((y * self.w + x) * 4) as usize;
            self.rgba[i..i + 4].copy_from_slice(&px);
        }
    }
    pub fn get(&self, x: u32, y: u32) -> [u8; 4] {
        let x = x.min(self.w.saturating_sub(1));
        let y = y.min(self.h.saturating_sub(1));
        let i = ((y * self.w + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }
    pub fn sample(&self, u: f64, v: f64) -> [f64; 3] {
        // bilinear, wrap repeat
        let x = u.rem_euclid(1.0) * self.w as f64 - 0.5;
        let y = v.rem_euclid(1.0) * self.h as f64 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let xi = x0 as i64;
        let yi = y0 as i64;
        let w = self.w as i64;
        let h = self.h as i64;
        let at = |xx: i64, yy: i64| -> [f64; 3] {
            let px = self.get(xx.rem_euclid(w) as u32, yy.rem_euclid(h) as u32);
            [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0]
        };
        let c00 = at(xi, yi);
        let c10 = at(xi + 1, yi);
        let c01 = at(xi, yi + 1);
        let c11 = at(xi + 1, yi + 1);
        let mut out = [0.0; 3];
        for i in 0..3 {
            let a = c00[i] * (1.0 - fx) + c10[i] * fx;
            let b = c01[i] * (1.0 - fx) + c11[i] * fx;
            out[i] = a * (1.0 - fy) + b * fy;
        }
        out
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb88320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        table[i as usize] = c;
    }
    let mut crc = 0xffffffffu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffffffff
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 64);
    out.push(0x78);
    out.push(0x01);
    let mut chunks: Vec<&[u8]> = data.chunks(65535).collect();
    if chunks.is_empty() {
        chunks.push(&[]);
    }
    let n = chunks.len();
    for (i, ch) in chunks.iter().enumerate() {
        let last = i + 1 == n;
        out.push(if last { 1 } else { 0 });
        let len = ch.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(ch);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_data = Vec::with_capacity(4 + data.len());
    crc_data.extend_from_slice(kind);
    crc_data.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_data).to_be_bytes());
}

pub fn encode_png(img: &Image) -> Vec<u8> {
    let mut raw = Vec::with_capacity(((img.w * 4 + 1) * img.h) as usize);
    for y in 0..img.h {
        raw.push(0u8); // filter none
        let start = (y * img.w * 4) as usize;
        raw.extend_from_slice(&img.rgba[start..start + (img.w * 4) as usize]);
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&img.w.to_be_bytes());
    ihdr.extend_from_slice(&img.h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

pub fn write_png(img: &Image, path: &Path) -> Result<u64, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let bytes = encode_png(img);
    std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
    Ok(bytes.len() as u64)
}

pub fn decode_image(path: &Path) -> Result<Image, String> {
    let dyn_img = image::open(path).map_err(|e| format!("decode {}: {e}", path.display()))?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    Ok(Image {
        w,
        h,
        rgba: rgba.into_raw(),
    })
}

pub fn encode_jpeg_bytes(_img: &Image) -> Vec<u8> {
    Vec::new()
}
