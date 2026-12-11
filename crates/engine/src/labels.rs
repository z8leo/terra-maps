//! Labels are rasterized and placed in the core (not by platform text APIs) so
//! they look identical everywhere. Placement = priority order + screen-space
//! collision + terrain occlusion via CPU ray marching on the DEM.

use crate::render::GlyphVertex;
use std::collections::HashMap;

pub struct Glyph {
    pub uv: [f32; 4],
    pub size: [f32; 2],
    pub offset: [f32; 2],
    pub advance: f32,
}

pub struct FontAtlas {
    pub glyphs: HashMap<char, Glyph>,
    pub pixels: Vec<u8>,
    pub px: f32,
    pub line_height: f32,
}

impl FontAtlas {
    pub fn build(ttf: &[u8], px: f32, atlas: (u32, u32)) -> Result<Self, String> {
        let font = fontdue::Font::from_bytes(ttf, fontdue::FontSettings::default()).map_err(|e| e.to_string())?;
        let (aw, ah) = (atlas.0 as usize, atlas.1 as usize);
        let mut pixels = vec![0u8; aw * ah];
        let mut glyphs = HashMap::new();
        let chars = (32u32..127).chain(160..384).filter_map(char::from_u32).chain(['▲', '⌂', '△', '•', '·', '–', '’']);
        let (mut x, mut y, mut row_h) = (2usize, 2usize, 0usize);
        for c in chars {
            if !font.has_glyph(c) && c != ' ' {
                continue;
            }
            let (m, bmp) = font.rasterize(c, px);
            if x + m.width + 4 > aw {
                x = 2;
                y += row_h + 4;
                row_h = 0;
            }
            if y + m.height + 4 > ah {
                break;
            }
            for r in 0..m.height {
                let dst = (y + r) * aw + x;
                pixels[dst..dst + m.width].copy_from_slice(&bmp[r * m.width..(r + 1) * m.width]);
            }
            glyphs.insert(
                c,
                Glyph {
                    uv: [x as f32 / aw as f32, y as f32 / ah as f32, (x + m.width) as f32 / aw as f32, (y + m.height) as f32 / ah as f32],
                    size: [m.width as f32, m.height as f32],
                    // offset from pen position (baseline) to the bitmap's top-left
                    offset: [m.xmin as f32, -(m.ymin as f32) - m.height as f32],
                    advance: m.advance_width,
                },
            );
            x += m.width + 4;
            row_h = row_h.max(m.height);
        }
        let line_height = font.horizontal_line_metrics(px).map(|l| l.new_line_size).unwrap_or(px * 1.2);
        Ok(Self { glyphs, pixels, px, line_height })
    }

    pub fn measure(&self, s: &str, scale: f32) -> f32 {
        s.chars().map(|c| self.glyphs.get(&c).map_or(self.px * 0.5, |g| g.advance)).sum::<f32>() * scale
    }

    /// Append quads for `s` with its baseline-left at (x, y).
    pub fn emit(&self, out: &mut Vec<GlyphVertex>, s: &str, x: f32, y: f32, scale: f32, color: [u8; 4], halo: [u8; 4]) {
        let mut pen = x;
        for c in s.chars() {
            let Some(g) = self.glyphs.get(&c) else {
                pen += self.px * 0.5 * scale;
                continue;
            };
            if g.size[0] > 0.0 {
                // pad by 2 px so the shader halo has room
                let pad = 2.0;
                let du = (g.uv[2] - g.uv[0]) / g.size[0];
                let dv = (g.uv[3] - g.uv[1]) / g.size[1];
                let x0 = (pen + g.offset[0] * scale - pad * scale).round();
                let y0 = (y + g.offset[1] * scale - pad * scale).round();
                let x1 = x0 + (g.size[0] + 2.0 * pad) * scale;
                let y1 = y0 + (g.size[1] + 2.0 * pad) * scale;
                let (u0, v0, u1, v1) = (g.uv[0] - pad * du, g.uv[1] - pad * dv, g.uv[2] + pad * du, g.uv[3] + pad * dv);
                let v = |px, py, u, v| GlyphVertex { pos: [px, py], uv: [u, v], color, halo };
                out.extend_from_slice(&[v(x0, y0, u0, v0), v(x1, y0, u1, v0), v(x0, y1, u0, v1), v(x1, y0, u1, v0), v(x1, y1, u1, v1), v(x0, y1, u0, v1)]);
            }
            pen += g.advance * scale;
        }
    }
}

#[derive(Clone)]
pub struct LabelCandidate {
    pub pos: glam::DVec3,
    pub text: String,
    pub sub: Option<String>,
    pub icon: Option<char>,
    pub priority: f32,
    pub max_dist: f64,
    pub scale: f32,
    pub color: [u8; 4],
    pub halo: [u8; 4],
}

/// Axis-aligned screen boxes for collision (simple grid-free O(n^2); n <= ~150).
#[derive(Default)]
pub struct Collider {
    boxes: Vec<[f32; 4]>,
}

impl Collider {
    pub fn try_insert(&mut self, b: [f32; 4]) -> bool {
        if self.boxes.iter().any(|o| b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) {
            return false;
        }
        self.boxes.push(b);
        true
    }

    pub fn boxes_pop(&mut self) {
        self.boxes.pop();
    }
}
