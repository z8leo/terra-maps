//! Orbit camera over terrain + gesture physics. Platforms forward raw pointer
//! events; all interpretation (pan/rotate/tilt/pinch/inertia) lives here so the
//! map feels identical on every device.

use glam::{DVec2, DVec3, Mat4, Vec3};
use std::collections::HashMap;

pub const MIN_DISTANCE: f64 = 60.0;
pub const MAX_DISTANCE: f64 = 450_000.0;
pub const MAX_TILT: f64 = 82.0 * std::f64::consts::PI / 180.0;

#[derive(Clone, Debug)]
pub struct Camera {
    /// Orbit target in local meters (z = terrain height under target).
    pub target: DVec3,
    pub distance: f64,
    /// 0 = looking straight down.
    pub tilt: f64,
    /// 0 = north up, clockwise positive.
    pub bearing: f64,
    pub fov_y: f64,
    pub viewport: DVec2,
}

pub struct CameraBasis {
    pub eye: DVec3,
    pub forward: DVec3,
    pub right: DVec3,
    pub up: DVec3,
}

impl Camera {
    pub fn basis(&self) -> CameraBasis {
        let (sb, cb) = self.bearing.sin_cos();
        let (st, ct) = self.tilt.sin_cos();
        let f_h = DVec3::new(sb, cb, 0.0);
        let eye = self.target - f_h * self.distance * st + DVec3::Z * self.distance * ct;
        let forward = (self.target - eye).normalize();
        let up = DVec3::new(sb * ct, cb * ct, st);
        let right = forward.cross(up).normalize();
        CameraBasis { eye, forward, right, up }
    }

    pub fn eye(&self) -> DVec3 {
        self.basis().eye
    }

    pub fn aspect(&self) -> f64 {
        self.viewport.x / self.viewport.y.max(1.0)
    }

    /// Camera-relative view-projection (eye at origin), reversed-Z infinite.
    pub fn view_proj(&self, near: f64) -> Mat4 {
        let b = self.basis();
        let view = glam::dcamera::rh::view::look_to_mat4(DVec3::ZERO, b.forward, b.up);
        let proj = glam::dcamera::rh::proj::directx::perspective_infinite_reverse(self.fov_y, self.aspect(), near);
        (proj * view).as_mat4()
    }

    /// World-space ray direction through a pixel (physical px, origin top-left).
    pub fn ray_dir(&self, px: f64, py: f64) -> DVec3 {
        let b = self.basis();
        let t = (self.fov_y / 2.0).tan();
        let nx = (px / self.viewport.x) * 2.0 - 1.0;
        let ny = 1.0 - (py / self.viewport.y) * 2.0;
        (b.forward + b.right * nx * t * self.aspect() + b.up * ny * t).normalize()
    }

    /// Project a world point to pixels; None if behind the camera.
    pub fn project(&self, vp: &Mat4, eye: DVec3, p: DVec3) -> Option<(f64, f64, f64)> {
        let rel = (p - eye).as_vec3();
        let c = *vp * rel.extend(1.0);
        if c.w <= 1e-3 {
            return None;
        }
        let x = (c.x / c.w) as f64;
        let y = (c.y / c.w) as f64;
        Some(((x + 1.0) * 0.5 * self.viewport.x, (1.0 - y) * 0.5 * self.viewport.y, c.w as f64))
    }
}

/// Planes for frustum culling (camera-relative space), extracted from the
/// reversed-Z infinite projection: left, right, bottom, top, near.
pub fn frustum_planes(vp: &Mat4) -> [glam::Vec4; 5] {
    let m = vp.transpose();
    let (r0, r1, r2, r3) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2].map(|p| p / p.truncate().length())
}

pub fn aabb_visible(planes: &[glam::Vec4; 5], min: Vec3, max: Vec3) -> bool {
    planes.iter().all(|p| {
        let v = Vec3::new(
            if p.x >= 0.0 { max.x } else { min.x },
            if p.y >= 0.0 { max.y } else { min.y },
            if p.z >= 0.0 { max.z } else { min.z },
        );
        p.truncate().dot(v) + p.w >= 0.0
    })
}

#[derive(Copy, Clone, Debug)]
struct Pointer {
    pos: DVec2,
    button: u32,
    modifier: bool,
}

#[derive(Copy, Clone)]
enum Gesture {
    None,
    /// grab point on the horizontal plane at `z`
    Pan { grab: DVec3 },
    Rotate,
    Pinch { dist: f64, angle: f64, mid: DVec2 },
}

/// Turns raw pointer input into camera motion.
pub struct Controls {
    pointers: HashMap<i32, Pointer>,
    gesture: Gesture,
    /// world-space pan velocity (m/s) for inertia
    velocity: DVec2,
    last_move_time: f64,
    pub now: f64,
}

impl Default for Controls {
    fn default() -> Self {
        Self { pointers: HashMap::new(), gesture: Gesture::None, velocity: DVec2::ZERO, last_move_time: 0.0, now: 0.0 }
    }
}

fn ray_plane(eye: DVec3, dir: DVec3, z: f64, max_t: f64) -> DVec3 {
    let t = if dir.z.abs() > 1e-6 { (z - eye.z) / dir.z } else { -1.0 };
    let t = if t <= 0.0 || t > max_t { max_t } else { t };
    eye + dir * t
}

impl Controls {
    pub fn is_active(&self) -> bool {
        !self.pointers.is_empty() || self.velocity.length_squared() > 1.0
    }

    fn start_gesture(&mut self, cam: &Camera, grab: Option<DVec3>) {
        self.gesture = match self.pointers.len() {
            0 => Gesture::None,
            1 => {
                let p = *self.pointers.values().next().unwrap();
                if p.button == 2 || p.modifier {
                    Gesture::Rotate
                } else {
                    // grab the actual terrain point under the finger (falls back to a plane)
                    let eye = cam.eye();
                    let g = grab.unwrap_or_else(|| ray_plane(eye, cam.ray_dir(p.pos.x, p.pos.y), cam.target.z, cam.distance * 8.0));
                    Gesture::Pan { grab: g }
                }
            }
            _ => {
                let mut it = self.pointers.values();
                let (a, b) = (it.next().unwrap().pos, it.next().unwrap().pos);
                let d = b - a;
                Gesture::Pinch { dist: d.length().max(1.0), angle: d.y.atan2(d.x), mid: (a + b) * 0.5 }
            }
        };
    }

    pub fn pointer_down(&mut self, cam: &Camera, id: i32, x: f64, y: f64, button: u32, modifier: bool, grab: Option<DVec3>) {
        self.pointers.insert(id, Pointer { pos: DVec2::new(x, y), button, modifier });
        self.velocity = DVec2::ZERO;
        self.start_gesture(cam, grab);
    }

    /// Restart the current gesture with a new terrain grab point.
    pub fn regrab(&mut self, cam: &Camera, grab: Option<DVec3>) {
        self.start_gesture(cam, grab);
    }

    /// Position of the only remaining pointer (pinch -> pan transition).
    pub fn remaining_pointer(&self) -> Option<DVec2> {
        (self.pointers.len() == 1).then(|| self.pointers.values().next().unwrap().pos)
    }

    pub fn pointer_up(&mut self, cam: &Camera, id: i32, grab: Option<DVec3>) {
        self.pointers.remove(&id);
        if self.now - self.last_move_time > 80.0 {
            self.velocity = DVec2::ZERO;
        }
        if !matches!(self.gesture, Gesture::Pan { .. }) || !self.pointers.is_empty() {
            self.velocity = DVec2::ZERO;
        }
        self.start_gesture(cam, grab);
    }

    pub fn pointer_move(&mut self, cam: &mut Camera, id: i32, x: f64, y: f64) {
        let Some(p) = self.pointers.get_mut(&id) else { return };
        let prev = p.pos;
        p.pos = DVec2::new(x, y);
        let dt = ((self.now - self.last_move_time) / 1000.0).clamp(1e-3, 0.1);
        self.last_move_time = self.now;
        match self.gesture {
            Gesture::Pan { grab } => {
                let eye = cam.eye();
                let hit = ray_plane(eye, cam.ray_dir(x, y), grab.z, cam.distance * 8.0);
                let delta = (grab - hit).truncate();
                cam.target.x += delta.x;
                cam.target.y += delta.y;
                self.velocity = self.velocity * 0.4 + (delta / dt) * 0.6;
            }
            Gesture::Rotate => {
                let d = p.pos - prev;
                cam.bearing -= d.x * 0.005;
                cam.tilt = (cam.tilt - d.y * 0.005).clamp(0.0, MAX_TILT);
            }
            Gesture::Pinch { dist, angle, mid } => {
                if self.pointers.len() < 2 {
                    return;
                }
                let mut it = self.pointers.values();
                let (a, b) = (it.next().unwrap().pos, it.next().unwrap().pos);
                let d = b - a;
                let (nd, na, nm) = (d.length().max(1.0), d.y.atan2(d.x), (a + b) * 0.5);
                cam.distance = (cam.distance * dist / nd).clamp(MIN_DISTANCE, MAX_DISTANCE);
                cam.bearing -= na - angle;
                // two-finger vertical drag (without spreading) tilts
                let dm = nm - mid;
                if (nd - dist).abs() < 4.0 && dm.y.abs() > dm.x.abs() {
                    cam.tilt = (cam.tilt - dm.y * 0.006).clamp(0.0, MAX_TILT);
                } else {
                    // pan by midpoint movement, scaled to ground
                    let eye = cam.eye();
                    let h0 = ray_plane(eye, cam.ray_dir(mid.x, mid.y), cam.target.z, cam.distance * 8.0);
                    let h1 = ray_plane(eye, cam.ray_dir(nm.x, nm.y), cam.target.z, cam.distance * 8.0);
                    let delta = (h0 - h1).truncate();
                    cam.target.x += delta.x;
                    cam.target.y += delta.y;
                }
                self.gesture = Gesture::Pinch { dist: nd, angle: na, mid: nm };
            }
            Gesture::None => {}
        }
    }

    /// Zoom around the given ground point (picked under the cursor). Scaling the
    /// whole camera rig about the point in 3D keeps it exactly under the cursor.
    pub fn wheel(&mut self, cam: &mut Camera, delta_y: f64, anchor: Option<DVec3>) {
        let factor = (delta_y * 0.0015).clamp(-0.5, 0.5).exp();
        let nd = (cam.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
        let f = nd / cam.distance;
        if let Some(p) = anchor {
            cam.target = p + (cam.target - p) * f;
        }
        cam.distance = nd;
    }

    /// Inertia; returns true while moving.
    pub fn update(&mut self, cam: &mut Camera, dt: f64) -> bool {
        if !self.pointers.is_empty() {
            return false;
        }
        if self.velocity.length() < 2.0 {
            self.velocity = DVec2::ZERO;
            return false;
        }
        cam.target.x += self.velocity.x * dt;
        cam.target.y += self.velocity.y * dt;
        self.velocity *= (-dt * 4.0).exp();
        true
    }
}
