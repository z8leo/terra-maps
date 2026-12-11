//! Baked vector tile codec: "vec-baked-zstd".
//!
//! Unlike MVT this is not an interchange format: geometry is already clipped,
//! densified and *draped* at build time (each vertex carries its terrain
//! elevation), so the engine turns it into GPU instance buffers with a single
//! linear pass: no parsing of geometry commands, no height lookups.
//! Styling stays dynamic: features keep a compact (class, sub) attribute pair
//! that the engine maps to a style index at load time.
//!
//! Coordinates: tile-local, quantized to `EXTENT` (u east, v south), elevation
//! in decimeters, all delta + zigzag varint encoded, then zstd.

#[cfg(feature = "encode")]
use crate::varint::{put_i32, put_u32};
use crate::varint::Reader;
use crate::PackError;

pub const EXTENT: f32 = 65536.0;

/// Feature classes of the outdoor schema.
pub mod class {
    /// sub = SAC scale 0 (unknown) ..= 6
    pub const PATH: u8 = 1;
    /// sub = tracktype 0..=5
    pub const TRACK: u8 = 2;
    /// sub = 1 motorway/trunk, 2 primary, 3 secondary, 4 tertiary
    pub const ROAD: u8 = 3;
    /// sub = 1 cable car/gondola, 2 chair lift, 3 drag lift, 4 other
    pub const AERIALWAY: u8 = 4;
    /// sub = 1 easy, 2 intermediate, 3 advanced, 4 expert/freeride
    pub const PISTE: u8 = 5;
    pub const SKITOUR: u8 = 6;
    pub const RAILWAY: u8 = 7;
    pub const PEAK: u8 = 10;
    /// sub = 1 alpine hut, 2 wilderness hut
    pub const HUT: u8 = 11;
    /// sub = 1 city, 2 town, 3 village
    pub const PLACE: u8 = 12;
    pub const SADDLE: u8 = 13;
}

#[derive(Clone, Debug, PartialEq)]
pub struct Feature {
    pub class: u8,
    pub sub: u8,
    pub name: Option<String>,
    /// Elevation tag (m), for peaks/huts.
    pub ele: Option<i32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub feature: u32,
    /// (u, v, elevation_m), u/v normalized in [0,1] tile space.
    pub pts: Vec<[f32; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub feature: u32,
    pub pos: [f32; 3],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorTile {
    pub features: Vec<Feature>,
    pub lines: Vec<Line>,
    pub points: Vec<Point>,
}

#[cfg(feature = "encode")]
fn q_uv(v: f32) -> i32 {
    (v * EXTENT).round() as i32
}
#[cfg(feature = "encode")]
fn q_h(h: f32) -> i32 {
    (h * 10.0).round() as i32
}

#[cfg(feature = "encode")]
pub fn encode(t: &VectorTile) -> Vec<u8> {
    let mut o = Vec::new();
    put_u32(&mut o, t.features.len() as u32);
    for f in &t.features {
        o.push(f.class);
        o.push(f.sub);
        o.push(f.name.is_some() as u8 | (f.ele.is_some() as u8) << 1);
        if let Some(n) = &f.name {
            put_u32(&mut o, n.len() as u32);
            o.extend_from_slice(n.as_bytes());
        }
        if let Some(e) = f.ele {
            put_i32(&mut o, e);
        }
    }
    put_u32(&mut o, t.lines.len() as u32);
    for l in &t.lines {
        put_u32(&mut o, l.feature);
        put_u32(&mut o, l.pts.len() as u32);
        let mut prev = [0i32; 3];
        for p in &l.pts {
            let q = [q_uv(p[0]), q_uv(p[1]), q_h(p[2])];
            for k in 0..3 {
                put_i32(&mut o, q[k] - prev[k]);
            }
            prev = q;
        }
    }
    put_u32(&mut o, t.points.len() as u32);
    for p in &t.points {
        put_u32(&mut o, p.feature);
        put_i32(&mut o, q_uv(p.pos[0]));
        put_i32(&mut o, q_uv(p.pos[1]));
        put_i32(&mut o, q_h(p.pos[2]));
    }
    crate::zstd_encode(&o)
}

pub fn decode(b: &[u8]) -> Result<VectorTile, PackError> {
    let raw = crate::zstd_decode(b)?;
    let mut r = Reader::new(&raw);
    let e = || PackError::Truncated;
    let mut t = VectorTile::default();
    let nf = r.u32().ok_or_else(e)?;
    for _ in 0..nf {
        let class = r.u8().ok_or_else(e)?;
        let sub = r.u8().ok_or_else(e)?;
        let flags = r.u8().ok_or_else(e)?;
        let name = if flags & 1 != 0 {
            let n = r.u32().ok_or_else(e)? as usize;
            Some(String::from_utf8_lossy(r.bytes(n).ok_or_else(e)?).into_owned())
        } else {
            None
        };
        let ele = if flags & 2 != 0 { Some(r.i32().ok_or_else(e)?) } else { None };
        t.features.push(Feature { class, sub, name, ele });
    }
    let nl = r.u32().ok_or_else(e)?;
    for _ in 0..nl {
        let feature = r.u32().ok_or_else(e)?;
        let n = r.u32().ok_or_else(e)? as usize;
        let mut pts = Vec::with_capacity(n);
        let mut q = [0i32; 3];
        for _ in 0..n {
            for k in &mut q {
                *k += r.i32().ok_or_else(e)?;
            }
            pts.push([q[0] as f32 / EXTENT, q[1] as f32 / EXTENT, q[2] as f32 / 10.0]);
        }
        t.lines.push(Line { feature, pts });
    }
    let np = r.u32().ok_or_else(e)?;
    for _ in 0..np {
        let feature = r.u32().ok_or_else(e)?;
        let u = r.i32().ok_or_else(e)? as f32 / EXTENT;
        let v = r.i32().ok_or_else(e)? as f32 / EXTENT;
        let h = r.i32().ok_or_else(e)? as f32 / 10.0;
        t.points.push(Point { feature, pos: [u, v, h] });
    }
    Ok(t)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let t = VectorTile {
            features: vec![
                Feature { class: class::PATH, sub: 3, name: Some("Goetheweg".into()), ele: None },
                Feature { class: class::PEAK, sub: 0, name: Some("Hafelekarspitze".into()), ele: Some(2334) },
            ],
            lines: vec![Line { feature: 0, pts: vec![[0.25, 0.5, 1900.0], [0.26, 0.51, 1910.5]] }],
            points: vec![Point { feature: 1, pos: [0.5, 0.5, 2334.0] }],
        };
        let d = decode(&encode(&t)).unwrap();
        assert_eq!(d.features, t.features);
        assert!((d.lines[0].pts[1][2] - 1910.5).abs() < 0.01);
        assert!((d.points[0].pos[0] - 0.5).abs() < 1e-4);
    }
}
