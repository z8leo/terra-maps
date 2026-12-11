//! Shared geo math: Web Mercator, XYZ tile addressing, Hilbert ordering and the
//! local metric frame the engine renders in.
//!
//! Coordinate conventions
//! - `TileId` is standard XYZ (y grows southwards).
//! - "Mercator meters": EPSG:3857, x east, y north.
//! - "Local meters": Mercator meters relative to a region origin, scaled by
//!   cos(origin latitude) so distances are ~true ground meters near the origin.
//!   x east, y north, z up (true elevation meters).

use std::f64::consts::PI;

pub const EARTH_RADIUS: f64 = 6_378_137.0;
pub const WORLD_SIZE: f64 = 2.0 * PI * EARTH_RADIUS;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileId {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

impl TileId {
    pub const fn new(z: u8, x: u32, y: u32) -> Self {
        Self { z, x, y }
    }

    pub fn parent(&self) -> Option<TileId> {
        (self.z > 0).then(|| TileId::new(self.z - 1, self.x / 2, self.y / 2))
    }

    pub fn children(&self) -> [TileId; 4] {
        let (z, x, y) = (self.z + 1, self.x * 2, self.y * 2);
        [
            TileId::new(z, x, y),
            TileId::new(z, x + 1, y),
            TileId::new(z, x, y + 1),
            TileId::new(z, x + 1, y + 1),
        ]
    }

    /// Ancestor at zoom `z` (self if `z >= self.z`).
    pub fn ancestor(&self, z: u8) -> TileId {
        if z >= self.z {
            return *self;
        }
        let d = self.z - z;
        TileId::new(z, self.x >> d, self.y >> d)
    }

    /// Sub-rectangle of `ancestor` covered by `self`, as (offset_u, offset_v, scale)
    /// in the ancestor's normalized [0,1] texture space (v grows southwards).
    pub fn uv_in_ancestor(&self, ancestor: &TileId) -> [f32; 3] {
        debug_assert!(ancestor.z <= self.z);
        let d = self.z - ancestor.z;
        let n = (1u32 << d) as f32;
        let ox = (self.x - (ancestor.x << d)) as f32 / n;
        let oy = (self.y - (ancestor.y << d)) as f32 / n;
        [ox, oy, 1.0 / n]
    }

    /// Bounds in Mercator meters: (min_x, min_y, max_x, max_y).
    pub fn merc_bounds(&self) -> [f64; 4] {
        let size = WORLD_SIZE / (1u64 << self.z) as f64;
        let min_x = -WORLD_SIZE / 2.0 + self.x as f64 * size;
        let max_y = WORLD_SIZE / 2.0 - self.y as f64 * size;
        [min_x, max_y - size, min_x + size, max_y]
    }

    /// Position on the Hilbert curve within its zoom level: keeps spatially close
    /// tiles close in a pack file.
    pub fn hilbert(&self) -> u64 {
        hilbert_index(self.z, self.x, self.y)
    }
}

impl std::fmt::Display for TileId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}", self.z, self.x, self.y)
    }
}

pub fn hilbert_index(z: u8, x: u32, y: u32) -> u64 {
    let n: u64 = 1 << z;
    let (mut x, mut y) = (x as u64, y as u64);
    let mut d = 0u64;
    let mut s = n / 2;
    while s > 0 {
        let rx = ((x & s) > 0) as u64;
        let ry = ((y & s) > 0) as u64;
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = n - 1 - x;
                y = n - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}

pub fn lonlat_to_merc(lon: f64, lat: f64) -> [f64; 2] {
    let x = lon.to_radians() * EARTH_RADIUS;
    let y = (PI / 4.0 + lat.to_radians() / 2.0).tan().ln() * EARTH_RADIUS;
    [x, y]
}

pub fn merc_to_lonlat(x: f64, y: f64) -> [f64; 2] {
    let lon = (x / EARTH_RADIUS).to_degrees();
    let lat = (2.0 * (y / EARTH_RADIUS).exp().atan() - PI / 2.0).to_degrees();
    [lon, lat]
}

/// Fractional tile coordinates of a lon/lat at zoom z.
pub fn lonlat_to_tile_f(lon: f64, lat: f64, z: u8) -> [f64; 2] {
    let n = (1u64 << z) as f64;
    let x = (lon + 180.0) / 360.0 * n;
    let lat_r = lat.to_radians();
    let y = (1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / PI) / 2.0 * n;
    [x, y]
}

/// All tiles at zoom z intersecting a lon/lat bbox (west, south, east, north).
pub fn tiles_in_bbox(bbox: [f64; 4], z: u8) -> Vec<TileId> {
    let [w, s, e, n] = bbox;
    let a = lonlat_to_tile_f(w, n, z);
    let b = lonlat_to_tile_f(e, s, z);
    let mut out = Vec::new();
    for y in a[1].floor() as u32..=b[1].floor() as u32 {
        for x in a[0].floor() as u32..=b[0].floor() as u32 {
            out.push(TileId::new(z, x, y));
        }
    }
    out
}

/// Local metric frame centred on an origin (see module docs).
#[derive(Copy, Clone, Debug)]
pub struct LocalFrame {
    pub origin_merc: [f64; 2],
    /// cos(origin latitude): Mercator meters -> ground meters.
    pub scale: f64,
}

impl LocalFrame {
    pub fn new(lon: f64, lat: f64) -> Self {
        Self { origin_merc: lonlat_to_merc(lon, lat), scale: lat.to_radians().cos() }
    }

    pub fn merc_to_local(&self, m: [f64; 2]) -> [f64; 2] {
        [(m[0] - self.origin_merc[0]) * self.scale, (m[1] - self.origin_merc[1]) * self.scale]
    }

    pub fn local_to_merc(&self, l: [f64; 2]) -> [f64; 2] {
        [l[0] / self.scale + self.origin_merc[0], l[1] / self.scale + self.origin_merc[1]]
    }

    pub fn lonlat_to_local(&self, lon: f64, lat: f64) -> [f64; 2] {
        self.merc_to_local(lonlat_to_merc(lon, lat))
    }

    pub fn local_to_lonlat(&self, l: [f64; 2]) -> [f64; 2] {
        let m = self.local_to_merc(l);
        merc_to_lonlat(m[0], m[1])
    }

    /// Tile bounds in local meters: (min_x, min_y, max_x, max_y).
    pub fn tile_bounds(&self, t: &TileId) -> [f64; 4] {
        let b = t.merc_bounds();
        let a = self.merc_to_local([b[0], b[1]]);
        let c = self.merc_to_local([b[2], b[3]]);
        [a[0], a[1], c[0], c[1]]
    }

    /// Tile containing a local point at zoom z, plus normalized (u, v) inside it.
    pub fn local_to_tile(&self, l: [f64; 2], z: u8) -> (TileId, [f64; 2]) {
        let m = self.local_to_merc(l);
        let n = (1u64 << z) as f64;
        let fx = (m[0] / WORLD_SIZE + 0.5) * n;
        let fy = (0.5 - m[1] / WORLD_SIZE) * n;
        let (tx, ty) = (fx.floor().max(0.0), fy.floor().max(0.0));
        (TileId::new(z, tx as u32, ty as u32), [fx - tx, fy - ty])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn innsbruck_tiles() {
        let [x, y] = lonlat_to_tile_f(11.4041, 47.2692, 15);
        assert_eq!((x as u32, y as u32), (17422, 11489));
    }

    #[test]
    fn hilbert_is_permutation() {
        let mut v: Vec<u64> = (0..16).flat_map(|y| (0..16).map(move |x| hilbert_index(4, x, y))).collect();
        v.sort();
        assert_eq!(v, (0..256).collect::<Vec<_>>());
    }

    #[test]
    fn local_roundtrip() {
        let f = LocalFrame::new(11.4, 47.27);
        let l = f.lonlat_to_local(11.5, 47.3);
        let ll = f.local_to_lonlat(l);
        assert!((ll[0] - 11.5).abs() < 1e-9 && (ll[1] - 47.3).abs() < 1e-9);
        // ~7.5 km east of origin
        assert!((l[0] - 7_560.0).abs() < 100.0, "{l:?}");
    }
}
