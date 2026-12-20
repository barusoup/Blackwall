//! Minimal GIF89a encoder (3-3-2 colour cube palette + LZW). Good enough for
//! looping previews; full-colour PNG frames remain the high-quality path.

use crate::pngio::Image;
use std::path::Path;

fn palette_cube() -> Vec<[u8; 3]> {
    let mut pal = Vec::with_capacity(256);
    for r in 0..8 {
        for g in 0..8 {
            for b in 0..4 {
                pal.push([
                    ((r * 255) / 7) as u8,
                    ((g * 255) / 7) as u8,
                    ((b * 255) / 3) as u8,
                ]);
            }
        }
    }
    pal
}

fn nearest_idx(pal: &[[u8; 3]], px: [u8; 3]) -> u8 {
    // direct mapping for the 3-3-2 cube (no search needed):
    let r = ((px[0] as u32 * 7 + 127) / 255) as usize;
    let g = ((px[1] as u32 * 7 + 127) / 255) as usize;
    let b = ((px[2] as u32 * 3 + 127) / 255) as usize;
    let idx = ((r * 8 + g) * 4 + b) as u8;
    let _ = pal;
    idx
}

struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    nbits: u32,
}
impl BitWriter {
    fn new() -> Self {
        BitWriter {
            bytes: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }
    fn push(&mut self, code: u32, bits: u32) {
        self.acc |= code << self.nbits;
        self.nbits += bits;
        while self.nbits >= 8 {
            self.bytes.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.bytes.push((self.acc & 0xff) as u8);
        }
        self.bytes
    }
}

fn lzw_encode(indices: &[u8]) -> Vec<u8> {
    // GIF LZW with min code size 8, clear code 256, EOI 257.
    let mut w = BitWriter::new();
    let mut table: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
    for i in 0..256u32 {
        table.insert(vec![i as u8], i);
    }
    let mut next_code = 258u32;
    let mut code_size = 9u32;
    w.push(256, code_size);
    let mut cur: Vec<u8> = Vec::new();
    for &px in indices {
        if cur.is_empty() {
            cur.push(px);
            continue;
        }
        let mut cand = cur.clone();
        cand.push(px);
        if table.contains_key(&cand) {
            cur = cand;
        } else {
            w.push(table[&cur], code_size);
            if next_code < 4096 {
                table.insert(cand, next_code);
                next_code += 1;
                if next_code > (1 << code_size) && code_size < 12 {
                    code_size += 1;
                }
            } else {
                w.push(256, code_size);
                table.clear();
                for i in 0..256u32 {
                    table.insert(vec![i as u8], i);
                }
                next_code = 258;
                code_size = 9;
            }
            cur = vec![px];
        }
    }
    if !cur.is_empty() {
        w.push(table[&cur], code_size);
    }
    w.push(257, code_size);
    w.finish()
}

pub fn write_gif(frames: &[Image], fps: u32, out_path: &Path) -> Result<u64, String> {
    if frames.is_empty() {
        return Err("gif: no frames".into());
    }
    let pal = palette_cube();
    let (w, h) = (frames[0].w, frames[0].h);
    let delay = ((100.0 / fps.max(1) as f64).round() as u16).max(2);
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.push(0xf7); // GCT, 8-bit colour, size 256
    out.push(0);
    out.push(0);
    for c in &pal {
        out.extend_from_slice(c);
    }
    // NETSCAPE loop extension
    out.extend_from_slice(&[
        0x21, 0xff, 0x0b, b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0', 0x03,
        0x01, 0x00, 0x00, 0x00,
    ]);
    for frame in frames {
        out.extend_from_slice(&[0x21, 0xf9, 0x04, 0x00]);
        out.extend_from_slice(&delay.to_le_bytes());
        out.extend_from_slice(&[0x00, 0x00]);
        out.push(0x2c);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(frame.w as u16).to_le_bytes());
        out.extend_from_slice(&(frame.h as u16).to_le_bytes());
        out.push(0x00);
        out.push(8); // min code size
        let indices: Vec<u8> = (0..(frame.w * frame.h) as usize)
            .map(|i| {
                let o = i * 4;
                nearest_idx(
                    &pal,
                    [
                        frame.rgba[o],
                        frame.rgba[o + 1],
                        frame.rgba[o + 2],
                    ],
                )
            })
            .collect();
        let compressed = lzw_encode(&indices);
        for chunk in compressed.chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0x00);
    }
    out.push(0x3b);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(out_path, &out).map_err(|e| e.to_string())?;
    Ok(out.len() as u64)
}
