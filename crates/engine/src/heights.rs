//! CPU copy of loaded DEM tiles: elevation queries, camera collision, picking
//! and label occlusion all use the same data the GPU renders.

use geo::{LocalFrame, TileId};
use glam::DVec3;
use pack::dem::DemTile;
use std::collections::HashMap;

pub struct Heights {
    pub frame: LocalFrame,
    tiles: HashMap<TileId, DemTile>,
    pub min_z: u8,
    pub max_z: u8,
}

impl Heights {
    pub fn new(frame: LocalFrame) -> Self {
        Self { frame, tiles: HashMap::new(), min_z: 8, max_z: 13 }
    }

    pub fn insert(&mut self, id: TileId, t: DemTile) {
        self.max_z = self.max_z.max(id.z);
        self.tiles.insert(id, t);
    }

    pub fn remove(&mut self, id: &TileId) {
        self.tiles.remove(id);
    }

    pub fn get(&self, id: &TileId) -> Option<&DemTile> {
        self.tiles.get(id)
    }

    /// Elevation from the most detailed loaded tile.
    pub fn sample(&self, x: f64, y: f64) -> Option<f32> {
        for z in (self.min_z..=self.max_z).rev() {
            let (id, uv) = self.frame.local_to_tile([x, y], z);
            if let Some(t) = self.tiles.get(&id) {
                return Some(t.sample(uv[0], uv[1]));
            }
        }
        None
    }

    /// Surface normal (z-up) via central differences.
    pub fn normal(&self, x: f64, y: f64, step: f64) -> Option<DVec3> {
        let hx0 = self.sample(x - step, y)? as f64;
        let hx1 = self.sample(x + step, y)? as f64;
        let hy0 = self.sample(x, y - step)? as f64;
        let hy1 = self.sample(x, y + step)? as f64;
        Some(DVec3::new(-(hx1 - hx0) / (2.0 * step), -(hy1 - hy0) / (2.0 * step), 1.0).normalize())
    }

    /// First terrain hit along a ray (heightfield sphere-tracing + refinement).
    pub fn raycast(&self, origin: DVec3, dir: DVec3, max_t: f64) -> Option<DVec3> {
        let mut t = 0.0;
        let mut prev_t = 0.0;
        while t < max_t {
            let p = origin + dir * t;
            let h = self.sample(p.x, p.y)? as f64;
            let above = p.z - h;
            if above <= 0.0 {
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..12 {
                    let mid = (lo + hi) * 0.5;
                    let q = origin + dir * mid;
                    if q.z - self.sample(q.x, q.y).unwrap_or(f32::MIN) as f64 > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(origin + dir * hi);
            }
            prev_t = t;
            t += (above * 0.6).max(t * 0.002).max(2.0);
        }
        None
    }

    /// Is the segment eye -> p blocked by terrain (ignoring the last few %)?
    pub fn occluded(&self, eye: DVec3, p: DVec3) -> bool {
        let d = p - eye;
        let len = d.length();
        let dir = d / len;
        let mut t = len * 0.01;
        let end = len * 0.97 - 30.0;
        while t < end {
            let q = eye + dir * t;
            let Some(h) = self.sample(q.x, q.y) else { return false };
            let above = q.z - h as f64;
            if above < -8.0 {
                return true;
            }
            t += (above * 0.7).max(len * 0.004).max(10.0);
        }
        false
    }
}
