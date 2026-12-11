//! DEM tile codec: "dem-dq-zstd".
//!
//! A tile holds `DEM_N x DEM_N` elevation samples taken at the tile's grid
//! *corners* (sample i sits at i / (DEM_N - 1) of the tile width), so adjacent
//! tiles share their edge samples exactly and terrain meshes don't crack.
//!
//! Encoding: quantize to 0.1 m -> planar predictor (left + up - upleft) ->
//! zigzag varint -> zstd. Lossless at 0.1 m; on the Innsbruck region it is
//! about the same size as lossless Terrarium WebP (2.4x smaller than Terrarium
//! PNG), and decoding is one linear pass.

#[cfg(feature = "encode")]
use crate::varint::put_i32;
use crate::varint::Reader;
use crate::PackError;

pub const DEM_N: usize = 257;
pub const DEM_STEP_M: f32 = 0.1;

pub struct DemTile {
    pub n: usize,
    /// Row-major, row 0 = north edge. Meters.
    pub heights: Vec<f32>,
}

impl DemTile {
    pub fn min_max(&self) -> (f32, f32) {
        self.heights.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)))
    }

    /// Bilinear sample at normalized tile coordinates (u east, v south).
    pub fn sample(&self, u: f64, v: f64) -> f32 {
        let m = (self.n - 1) as f64;
        let x = (u * m).clamp(0.0, m);
        let y = (v * m).clamp(0.0, m);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.n - 1), (y0 + 1).min(self.n - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let h = |x: usize, y: usize| self.heights[y * self.n + x];
        let a = h(x0, y0) + (h(x1, y0) - h(x0, y0)) * fx;
        let b = h(x0, y1) + (h(x1, y1) - h(x0, y1)) * fx;
        a + (b - a) * fy
    }
}

#[inline]
fn predict(q: &[i32], n: usize, x: usize, y: usize) -> i32 {
    match (x, y) {
        (0, 0) => 0,
        (_, 0) => q[x - 1],
        (0, _) => q[(y - 1) * n],
        _ => q[y * n + x - 1] + q[(y - 1) * n + x] - q[(y - 1) * n + x - 1],
    }
}

#[cfg(feature = "encode")]
pub fn encode(t: &DemTile) -> Vec<u8> {
    let n = t.n;
    let q: Vec<i32> = t.heights.iter().map(|h| (h / DEM_STEP_M).round() as i32).collect();
    let mut raw = Vec::with_capacity(n * n * 2);
    for y in 0..n {
        for x in 0..n {
            put_i32(&mut raw, q[y * n + x] - predict(&q, n, x, y));
        }
    }
    let mut out = (n as u16).to_le_bytes().to_vec();
    out.extend(crate::zstd_encode(&raw));
    out
}

pub fn decode(b: &[u8]) -> Result<DemTile, PackError> {
    if b.len() < 2 {
        return Err(PackError::Truncated);
    }
    let n = u16::from_le_bytes([b[0], b[1]]) as usize;
    let raw = crate::zstd_decode(&b[2..])?;
    let mut r = Reader::new(&raw);
    let mut q = vec![0i32; n * n];
    for y in 0..n {
        for x in 0..n {
            let d = r.i32().ok_or(PackError::Truncated)?;
            q[y * n + x] = predict(&q, n, x, y) + d;
        }
    }
    Ok(DemTile { n, heights: q.into_iter().map(|v| v as f32 * DEM_STEP_M).collect() })
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let n = 33;
        let heights = (0..n * n).map(|i| 500.0 + ((i % n) as f32 * 0.37).sin() * 300.0 + (i / n) as f32).collect();
        let t = DemTile { n, heights };
        let d = decode(&encode(&t)).unwrap();
        for (a, b) in t.heights.iter().zip(&d.heights) {
            assert!((a - b).abs() <= 0.051, "{a} {b}");
        }
    }
}
