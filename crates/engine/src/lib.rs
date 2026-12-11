//! Alpine map engine core (platform-agnostic).
//!
//! The platform shell (web, iOS, Android, desktop) owns: the surface, fetching
//! bytes (HTTP range requests or local pack files), image decoding, and
//! forwarding raw input. Everything that determines what the map looks like and
//! how it feels lives here.

pub mod camera;
pub mod heights;
pub mod labels;
pub mod render;
pub mod style;
pub mod tiles;

use camera::{Camera, Controls};
use geo::{LocalFrame, TileId};
use glam::{DVec2, DVec3};
use heights::Heights;
use labels::{Collider, FontAtlas, LabelCandidate};
use pack::vector::class;
use pack::{Layer, PackIndex};
use render::{Globals, LineMesh, NodeInstance, Renderer, Segment};
use std::collections::HashMap;
pub use tiles::TileRequest;

pub const ROOT_Z: u8 = 8;
/// Quadtree levels below a DEM tile until the node grid matches its sample spacing.
const DEM_GEOMETRY_LEVELS: u8 = 3;
/// Innsbruck (Marktplatz) – origin of the local frame.
pub const ORIGIN: (f64, f64) = (11.3936, 47.2683);

#[derive(Clone, Debug)]
pub struct Options {
    pub imagery: bool,
    pub slope: bool,
    pub contours: bool,
    pub labels: bool,
    pub winter: bool,
    pub debug_lod: bool,
    pub hillshade: f32,
    pub lod_px: f64,
    /// Present to the surface (off = offscreen-only, for headless golden tests)
    pub present: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { imagery: true, slope: false, contours: false, labels: true, winter: false, debug_lod: false, hillshade: 0.8, lod_px: 300.0, present: true }
    }
}

struct VectorTile {
    lines: Option<LineMesh>,
    labels: Vec<LabelCandidate>,
    /// local-meter AABB for culling
    min: DVec3,
    max: DVec3,
}

fn visible_lines<'a>(vtiles: &'a HashMap<TileId, VectorTile>, vp: &glam::Mat4, eye: DVec3) -> Vec<&'a LineMesh> {
    let planes = camera::frustum_planes(vp);
    vtiles
        .values()
        .filter(|v| {
            let (mn, mx) = (v.min - eye, v.max - eye);
            DVec3::ZERO.clamp(mn, mx).length() < 30_000.0 && camera::aabb_visible(&planes, mn.as_vec3(), mx.as_vec3())
        })
        .filter_map(|v| v.lines.as_ref())
        .collect()
}

struct FlyTo {
    from: Camera,
    to: Camera,
    t0: f64,
    dur: f64,
}

pub struct Engine {
    pub renderer: Renderer,
    pub camera: Camera,
    controls: Controls,
    pub options: Options,
    frame_no: u64,
    time: f64,
    dpr: f64,
    pub local: LocalFrame,
    heights: Heights,
    dem: tiles::LayerCache,
    img: tiles::LayerCache,
    vec: tiles::LayerCache,
    vtiles: HashMap<TileId, VectorTile>,
    roots: Vec<TileId>,
    font: Option<FontAtlas>,
    dirty: bool,
    last_cam: Option<(DVec3, f64, f64, f64, DVec2)>,
    nodes: Vec<NodeInstance>,
    fly: Option<FlyTo>,
    stats: Stats,
}

#[derive(Default, Clone)]
struct Stats {
    nodes: usize,
    frame_ms: f64,
    fps: f64,
    labels: usize,
    segments: u32,
}

impl Engine {
    pub fn new(adapter: &wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, surface: wgpu::Surface<'static>, width: u32, height: u32, dpr: f64) -> Self {
        let renderer = Renderer::new(adapter, device, queue, surface, width, height);
        let local = LocalFrame::new(ORIGIN.0, ORIGIN.1);
        let camera = Camera {
            target: DVec3::new(0.0, 2_000.0, 600.0),
            distance: 16_000.0,
            tilt: 62f64.to_radians(),
            bearing: 0.0,
            fov_y: 45f64.to_radians(),
            viewport: DVec2::new(width as f64, height as f64),
        };
        let roots = vec![TileId::new(ROOT_Z, 135, 89), TileId::new(ROOT_Z, 136, 89), TileId::new(ROOT_Z, 135, 90), TileId::new(ROOT_Z, 136, 90)];
        let e = Self {
            renderer,
            camera,
            controls: Controls::default(),
            options: Options::default(),
            frame_no: 0,
            time: 0.0,
            dpr,
            local,
            heights: Heights::new(local),
            dem: tiles::LayerCache::new(Layer::Dem, render::DEM_SLOTS),
            img: tiles::LayerCache::new(Layer::Imagery, render::IMG_SLOTS),
            vec: tiles::LayerCache::new(Layer::Vector, 100_000),
            vtiles: HashMap::new(),
            roots,
            font: None,
            dirty: true,
            last_cam: None,
            nodes: Vec::new(),
            fly: None,
            stats: Stats::default(),
        };
        e.renderer.set_style(&style::build(style::Season::Summer));
        e
    }

    pub fn backend(&self) -> &str {
        &self.renderer.backend
    }

    // ------------------------------------------------------------ data in

    pub fn set_pack(&mut self, index: PackIndex) {
        match index.meta.layer {
            Layer::Dem => self.dem.index = Some(index),
            Layer::Imagery => self.img.index = Some(index),
            Layer::Vector => self.vec.index = Some(index),
        }
        self.dirty = true;
    }

    pub fn attribution(&self) -> String {
        [&self.dem, &self.img, &self.vec].iter().filter_map(|c| c.index.as_ref().map(|i| i.meta.attribution.clone())).collect::<Vec<_>>().join(" · ")
    }

    pub fn set_font(&mut self, ttf: &[u8]) -> Result<(), String> {
        let px = (13.0 * self.dpr as f32).round();
        let atlas = FontAtlas::build(ttf, px, self.renderer.atlas_size)?;
        self.renderer.upload_atlas(&atlas.pixels);
        self.font = Some(atlas);
        self.dirty = true;
        Ok(())
    }

    /// Tile bytes for DEM or vector layers.
    pub fn on_tile_bytes(&mut self, layer: Layer, id: TileId, bytes: &[u8]) -> Result<(), String> {
        match layer {
            Layer::Dem => {
                let tile = pack::dem::decode(bytes).map_err(|e| e.to_string())?;
                let b = self.local.tile_bounds(&id);
                let texel = ((b[2] - b[0]) / (tile.n - 1) as f64) as f32;
                let Some(slot) = self.dem.complete(id, self.frame_no) else { return Ok(()) };
                self.renderer.upload_dem(slot, &tile.heights, texel);
                self.heights.insert(id, tile);
            }
            Layer::Vector => {
                let vt = pack::vector::decode(bytes).map_err(|e| e.to_string())?;
                self.vec.complete(id, self.frame_no);
                let built = self.build_vector_tile(&id, &vt);
                self.vtiles.insert(id, built);
            }
            Layer::Imagery => return Err("imagery must be decoded by the platform".into()),
        }
        self.dirty = true;
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    pub fn on_imagery_bitmap(&mut self, id: TileId, bitmap: web_sys::ImageBitmap) {
        if let Some(slot) = self.img.complete(id, self.frame_no) {
            self.renderer.upload_imagery_bitmap(slot, bitmap);
            self.dirty = true;
        }
    }

    pub fn on_imagery_rgba(&mut self, id: TileId, rgba: &[u8], w: u32, h: u32) {
        if let Some(slot) = self.img.complete(id, self.frame_no) {
            self.renderer.upload_imagery_rgba(slot, rgba, w, h);
            self.dirty = true;
        }
    }

    pub fn on_tile_failed(&mut self, layer: Layer, id: TileId) {
        match layer {
            Layer::Dem => self.dem.fail(id),
            Layer::Imagery => self.img.fail(id),
            Layer::Vector => self.vec.fail(id),
        }
    }

    /// Requests the shell should fetch now (call once per frame).
    pub fn take_requests(&mut self) -> Vec<TileRequest> {
        let mut out = Vec::new();
        for (cache, max_in_flight) in [(&mut self.dem, 6usize), (&mut self.img, 8), (&mut self.vec, 4)] {
            let budget = max_in_flight.saturating_sub(cache.in_flight);
            let (reqs, evicted) = cache.take_requests(budget, self.frame_no);
            if cache.layer == Layer::Dem {
                for t in &evicted {
                    self.heights.remove(t);
                }
            }
            out.extend(reqs);
        }
        out
    }

    fn build_vector_tile(&self, id: &TileId, vt: &pack::vector::VectorTile) -> VectorTile {
        let b = self.local.tile_bounds(id);
        let (sx, sy) = (b[2] - b[0], b[3] - b[1]);
        let to_local = |p: [f32; 3]| DVec3::new(b[0] + p[0] as f64 * sx, b[3] - p[1] as f64 * sy, p[2] as f64);
        let mut segs = Vec::new();
        let (mut zmin, mut zmax) = (f64::MAX, f64::MIN);
        for l in &vt.lines {
            let f = &vt.features[l.feature as usize];
            let sid = style::style_index(f.class, f.sub);
            if sid == 0 {
                continue;
            }
            for p in &l.pts {
                zmin = zmin.min(p[2] as f64);
                zmax = zmax.max(p[2] as f64);
            }
            for w in l.pts.windows(2) {
                let (a, c) = (to_local(w[0]), to_local(w[1]));
                segs.push(Segment { p0: a.as_vec3().into(), p1: c.as_vec3().into(), style: sid });
            }
        }
        let mut labels = Vec::new();
        let white = [255, 255, 255, 255];
        let halo = [20, 22, 28, 200];
        for p in &vt.points {
            let f = &vt.features[p.feature as usize];
            let Some(name) = f.name.clone() else { continue };
            let pos = to_local(p.pos);
            let ele = f.ele.unwrap_or(p.pos[2].round() as i32);
            let c = match f.class {
                class::PEAK => LabelCandidate {
                    pos,
                    text: name,
                    sub: Some(format!("{ele} m")),
                    icon: Some('▲'),
                    priority: 2.0 + ele as f32 / 1000.0,
                    max_dist: 45_000.0,
                    scale: 1.0,
                    color: white,
                    halo,
                },
                class::HUT => LabelCandidate {
                    pos,
                    text: name,
                    sub: f.ele.map(|e| format!("{e} m")),
                    icon: Some('⌂'),
                    priority: 3.0,
                    max_dist: 14_000.0,
                    scale: 0.92,
                    color: [255, 226, 170, 255],
                    halo,
                },
                class::PLACE => {
                    let (prio, dist, scale) = match f.sub {
                        1 => (12.0, 150_000.0, 1.45),
                        2 => (7.0, 50_000.0, 1.15),
                        _ => (2.5, 14_000.0, 0.95),
                    };
                    LabelCandidate { pos, text: name, sub: None, icon: None, priority: prio, max_dist: dist, scale, color: white, halo: [10, 10, 10, 230] }
                }
                class::SADDLE => LabelCandidate {
                    pos,
                    text: name,
                    sub: None,
                    icon: Some('·'),
                    priority: 0.6,
                    max_dist: 5_000.0,
                    scale: 0.85,
                    color: [230, 230, 230, 255],
                    halo,
                },
                _ => continue,
            };
            labels.push(c);
        }
        if zmin > zmax {
            (zmin, zmax) = (0.0, 4000.0);
        }
        VectorTile {
            lines: self.renderer.create_line_mesh(&segs),
            labels,
            min: DVec3::new(b[0], b[1], zmin - 50.0),
            max: DVec3::new(b[2], b[3], zmax + 50.0),
        }
    }

    // ------------------------------------------------------------ options & queries

    pub fn set_option(&mut self, name: &str, v: f64) {
        let on = v > 0.5;
        match name {
            "imagery" => self.options.imagery = on,
            "slope" => self.options.slope = on,
            "contours" => self.options.contours = on,
            "labels" => self.options.labels = on,
            "debug_lod" => self.options.debug_lod = on,
            "hillshade" => self.options.hillshade = v as f32,
            "lod_px" => self.options.lod_px = v,
            "present" => self.options.present = on,
            "winter" => {
                self.options.winter = on;
                self.renderer.set_style(&style::build(if on { style::Season::Winter } else { style::Season::Summer }));
            }
            _ => log::warn!("unknown option {name}"),
        }
        self.dirty = true;
    }

    /// Ground point under a pixel (physical px).
    pub fn pick(&self, px: f64, py: f64) -> Option<DVec3> {
        let b = self.camera.basis();
        self.heights.raycast(b.eye, self.camera.ray_dir(px, py), 600_000.0)
    }

    /// (lon, lat, elevation m, slope deg) under a pixel.
    pub fn query(&self, px: f64, py: f64) -> Option<[f64; 4]> {
        let p = self.pick(px, py)?;
        let ll = self.local.local_to_lonlat([p.x, p.y]);
        let n = self.heights.normal(p.x, p.y, 15.0)?;
        Some([ll[0], ll[1], p.z, n.z.clamp(-1.0, 1.0).acos().to_degrees()])
    }

    pub fn fly_to(&mut self, lon: f64, lat: f64, distance: f64, tilt_deg: f64, bearing_deg: f64, duration_ms: f64) {
        let l = self.local.lonlat_to_local(lon, lat);
        let mut to = self.camera.clone();
        to.target = DVec3::new(l[0], l[1], self.heights.sample(l[0], l[1]).unwrap_or(self.camera.target.z as f32) as f64);
        to.distance = distance;
        to.tilt = tilt_deg.to_radians();
        to.bearing = bearing_deg.to_radians();
        self.fly = Some(FlyTo { from: self.camera.clone(), to, t0: self.time, dur: duration_ms.max(1.0) });
        self.dirty = true;
    }

    // ------------------------------------------------------------ input

    pub fn resize(&mut self, w: u32, h: u32, dpr: f64) {
        self.renderer.resize(w, h);
        self.camera.viewport = DVec2::new(w as f64, h as f64);
        if (dpr - self.dpr).abs() > 0.01 {
            self.dpr = dpr;
        }
        self.dirty = true;
    }

    pub fn pointer_down(&mut self, id: i32, x: f64, y: f64, button: u32, modifier: bool) {
        self.fly = None;
        self.controls.now = self.time;
        let grab = self.pick(x, y);
        self.controls.pointer_down(&self.camera, id, x, y, button, modifier, grab);
    }

    pub fn pointer_move(&mut self, id: i32, x: f64, y: f64) {
        self.controls.now = self.time;
        self.controls.pointer_move(&mut self.camera, id, x, y);
        self.dirty = true;
    }

    pub fn pointer_up(&mut self, id: i32) {
        self.controls.pointer_up(&self.camera, id, None);
        // re-grab under the remaining finger (pinch -> pan transition)
        if let Some(p) = self.controls.remaining_pointer() {
            let grab = self.pick(p.x, p.y);
            self.controls.regrab(&self.camera, grab);
        }
    }

    pub fn wheel(&mut self, dy: f64, x: f64, y: f64) {
        self.fly = None;
        let anchor = self.pick(x, y);
        self.controls.wheel(&mut self.camera, dy, anchor);
        self.dirty = true;
    }

    // ------------------------------------------------------------ frame

    fn constrain_camera(&mut self) {
        let cam = &mut self.camera;
        let lim = 115_000.0;
        cam.target.x = cam.target.x.clamp(-lim, lim);
        cam.target.y = cam.target.y.clamp(-lim, lim);
        cam.distance = cam.distance.clamp(camera::MIN_DISTANCE, camera::MAX_DISTANCE);
        cam.tilt = cam.tilt.clamp(0.0, camera::MAX_TILT);
        // Re-anchor the orbit target to the terrain under the screen centre without
        // moving the eye: the view stays pixel-identical, so grab-pan and zoom-to-cursor
        // never drift, while rotation/zoom pivot around a real ground point.
        let b = cam.basis();
        let anchored = match self.heights.raycast(b.eye, b.forward, cam.distance * 3.0) {
            Some(hit) => {
                let d = (hit - b.eye).length();
                if d > cam.distance * 0.33 && d > camera::MIN_DISTANCE {
                    cam.target = hit;
                    cam.distance = d.min(camera::MAX_DISTANCE);
                    true
                } else {
                    false
                }
            }
            None => false,
        };
        if !anchored {
            if let Some(h) = self.heights.sample(cam.target.x, cam.target.y) {
                let dz = h as f64 - cam.target.z;
                cam.target.z += if dz.abs() > 2000.0 { dz } else { dz * 0.25 };
            }
        }
        // keep the eye above terrain by flattening the tilt
        for _ in 0..40 {
            let eye = cam.eye();
            let ground = self.heights.sample(eye.x, eye.y).unwrap_or(f32::MIN) as f64;
            if eye.z > ground + 25.0 || cam.tilt <= 0.0 {
                break;
            }
            cam.tilt = (cam.tilt - 1.5f64.to_radians()).max(0.0);
        }
    }

    fn camera_key(&self) -> (DVec3, f64, f64, f64, DVec2) {
        let c = &self.camera;
        (c.target, c.distance, c.tilt, c.bearing, c.viewport)
    }

    /// Advance and draw. Returns true if a frame was rendered (render-on-demand).
    pub fn frame(&mut self, time_ms: f64) -> bool {
        let dt = if self.time > 0.0 { ((time_ms - self.time) / 1000.0).clamp(0.0, 0.1) } else { 0.016 };
        self.time = time_ms;
        self.controls.now = time_ms;
        self.frame_no += 1;

        if let Some(f) = &self.fly {
            let t = ((time_ms - f.t0) / f.dur).clamp(0.0, 1.0);
            let e = t * t * (3.0 - 2.0 * t);
            let (a, b) = (&f.from, &f.to);
            // zoom out mid-flight for long hops
            let hop = (b.target - a.target).truncate().length();
            let arc = (hop * 0.6 - a.distance.max(b.distance)).max(0.0) * (std::f64::consts::PI * t).sin();
            let mut c = a.clone();
            c.target = a.target.lerp(b.target, e);
            c.distance = a.distance * (1.0 - e) + b.distance * e + arc;
            c.tilt = a.tilt + (b.tilt - a.tilt) * e;
            let mut db = (b.bearing - a.bearing) % std::f64::consts::TAU;
            if db > std::f64::consts::PI {
                db -= std::f64::consts::TAU;
            }
            if db < -std::f64::consts::PI {
                db += std::f64::consts::TAU;
            }
            c.bearing = a.bearing + db * e;
            c.viewport = self.camera.viewport;
            self.camera = c;
            if t >= 1.0 {
                self.fly = None;
            }
        }
        self.controls.update(&mut self.camera, dt);
        self.constrain_camera();

        let key = self.camera_key();
        let moved = self.last_cam.map_or(true, |k| {
            k.0.distance(key.0) > 0.01 || (k.1 - key.1).abs() > 0.01 || (k.2 - key.2).abs() > 1e-6 || (k.3 - key.3).abs() > 1e-6 || k.4 != key.4
        });
        // terrain-follow and tile wants must run every frame while data streams in
        let loading = self.dem.in_flight + self.img.in_flight + self.vec.in_flight > 0;
        if !(moved || self.dirty || loading || self.fly.is_some()) {
            return false;
        }

        let t0 = self.time;
        let basis = self.camera.basis();
        let eye = basis.eye;
        let ground = self.heights.sample(eye.x, eye.y).map_or(0.0, |h| h as f64);
        let near = ((eye.z - ground) * 0.35).clamp(1.0, self.camera.distance * 0.2).max(1.0);
        let vp = self.camera.view_proj(near);
        self.select_nodes(&vp, eye);

        let render_now = moved || self.dirty;
        if render_now {
            if self.options.labels {
                self.place_labels(&vp, eye);
            } else {
                self.renderer.set_glyphs(&[]);
                self.stats.labels = 0;
            }
            let g = self.globals(&vp, &basis);
            let lines = visible_lines(&self.vtiles, &vp, eye);
            self.stats.segments = lines.iter().map(|m| m.count).sum();
            if self.options.present {
                if let Err(e) = self.renderer.render(&g, &self.nodes, &lines) {
                    log::warn!("render: {e}");
                }
            }
            self.last_cam = Some(key);
            self.dirty = false;
        }
        let ms = dt * 1000.0;
        self.stats.frame_ms = self.stats.frame_ms * 0.9 + ms * 0.1;
        self.stats.fps = if self.stats.frame_ms > 0.0 { 1000.0 / self.stats.frame_ms } else { 0.0 };
        let _ = t0;
        render_now
    }

    /// Draw the current view offscreen for readback (see `render::Capture`).
    pub fn capture(&mut self) -> render::Capture {
        let basis = self.camera.basis();
        let eye = basis.eye;
        let ground = self.heights.sample(eye.x, eye.y).map_or(0.0, |h| h as f64);
        let near = ((eye.z - ground) * 0.35).clamp(1.0, self.camera.distance * 0.2).max(1.0);
        let vp = self.camera.view_proj(near);
        self.select_nodes(&vp, eye);
        if self.options.labels {
            self.place_labels(&vp, eye);
        }
        let g = self.globals(&vp, &basis);
        let lines = visible_lines(&self.vtiles, &vp, eye);
        self.renderer.capture(&g, &self.nodes, &lines)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.renderer.device
    }

    fn globals(&self, vp: &glam::Mat4, b: &camera::CameraBasis) -> Globals {
        let sun = DVec3::new(-0.55, 0.55, 0.63).normalize().as_vec3();
        let v = self.camera.viewport;
        Globals {
            view_proj: vp.to_cols_array_2d(),
            eye: [b.eye.x as f32, b.eye.y as f32, b.eye.z as f32, (self.time / 1000.0) as f32],
            cam_fwd: [b.forward.x as f32, b.forward.y as f32, b.forward.z as f32, (self.camera.fov_y / 2.0).tan() as f32],
            cam_right: [b.right.x as f32, b.right.y as f32, b.right.z as f32, self.camera.aspect() as f32],
            cam_up: [b.up.x as f32, b.up.y as f32, b.up.z as f32, self.dpr as f32],
            viewport: [v.x as f32, v.y as f32, 1.0 / v.x as f32, 1.0 / v.y as f32],
            sun: [sun.x, sun.y, sun.z, 0.42],
            fog: [0.70, 0.78, 0.88, 1.0 / 95_000.0],
            params: [
                self.options.imagery as u8 as f32,
                self.options.slope as u8 as f32,
                self.options.contours as u8 as f32,
                self.options.hillshade,
            ],
            params2: [1.0, self.options.debug_lod as u8 as f32, 0.0, 0.0],
        }
    }

    /// Screen-space-error quadtree selection + tile wants.
    fn select_nodes(&mut self, vp: &glam::Mat4, eye: DVec3) {
        let planes = camera::frustum_planes(vp);
        let proj_scale = self.camera.viewport.y / (2.0 * (self.camera.fov_y / 2.0).tan());
        let frame = self.frame_no;
        let mut leaves: Vec<(TileId, f64, [f64; 4])> = Vec::new();
        let mut stack: Vec<TileId> = self.roots.clone();
        while let Some(id) = stack.pop() {
            let b = self.local.tile_bounds(&id);
            let (hmin, hmax) = self
                .dem
                .best_available(&id)
                .and_then(|t| self.dem.index.as_ref()?.get(&t).map(|e| (e.min_h as f64, e.max_h as f64)))
                .unwrap_or((0.0, 4000.0));
            let skirt = (b[2] - b[0]) * 0.02 + 20.0;
            let min = DVec3::new(b[0], b[1], hmin - skirt) - eye;
            let max = DVec3::new(b[2], b[3], hmax) - eye;
            if !camera::aabb_visible(&planes, min.as_vec3(), max.as_vec3()) {
                continue;
            }
            let closest = DVec3::ZERO.clamp(min, max);
            let dist = closest.length().max(1.0);
            let size = b[2] - b[0];
            let px = size / dist * proj_scale;
            let children = id.children();
            // Split while children have own data, or while the node's 33x33 grid is
            // coarser than the 257x257 DEM it samples (257 / 32 = 8 = 3 levels): the
            // mesh then follows the DEM at its native spacing (1.6 m on the Nordkette).
            let dem_z = self.dem.best_available(&id).map_or(0, |t| t.z);
            let can_split = id.z < 19
                && (id.z < dem_z + DEM_GEOMETRY_LEVELS || children.iter().any(|c| self.img.has(c) || self.dem.has(c)));
            if can_split && px > self.options.lod_px && leaves.len() + stack.len() < render::MAX_NODES - 4 {
                stack.extend(children);
            } else {
                leaves.push((id, dist, b));
            }
        }

        // nearest first: better early-z, and request priority
        leaves.sort_by(|a, b| a.1.total_cmp(&b.1));
        self.nodes.clear();
        let mut vec_wants: Vec<(TileId, f64)> = Vec::new();
        for (id, dist, b) in &leaves {
            if let Some(t) = self.dem.best_available(id) {
                self.dem.want(t, *dist);
            }
            if let Some(t) = self.img.best_available(id) {
                self.img.want(t, *dist);
            }
            if id.z >= 11 && *dist < 30_000.0 {
                if id.z >= 12 {
                    vec_wants.push((id.ancestor(12), *dist));
                } else {
                    vec_wants.extend(id.children().map(|c| (c, *dist)));
                }
            }
            let Some((dem_id, dem_slot)) = self.dem.ready_ancestor(id, frame) else { continue };
            let du = id.uv_in_ancestor(&dem_id);
            let img = match self.img.ready_ancestor(id, frame) {
                Some((img_id, slot)) => {
                    let u = id.uv_in_ancestor(&img_id);
                    [u[0], u[1], u[2], slot as f32]
                }
                None => [0.0, 0.0, 1.0, -1.0],
            };
            let size = b[2] - b[0];
            self.nodes.push(NodeInstance {
                rect: [b[0] as f32, b[3] as f32, (b[2] - b[0]) as f32, (b[3] - b[1]) as f32],
                dem: [du[0], du[1], du[2], dem_slot as f32],
                img,
                misc: [(size * 0.02 + 20.0) as f32, id.z as f32, 0.0, 0.0],
            });
        }
        for (t, d) in vec_wants {
            if self.vec.has(&t) {
                self.vec.want(t, d);
            }
        }
        // the coarse roots are always wanted (fallback for everything)
        for r in self.roots.clone() {
            self.dem.want(r, 0.0);
            self.img.want(r, 0.0);
        }
        self.stats.nodes = self.nodes.len();
    }

    fn place_labels(&mut self, vp: &glam::Mat4, eye: DVec3) {
        let Some(font) = &self.font else { return };
        let mut cands: Vec<(f32, &LabelCandidate, f64, f64)> = Vec::new();
        let (vw, vh) = (self.camera.viewport.x, self.camera.viewport.y);
        for vt in self.vtiles.values() {
            for c in &vt.labels {
                let d = (c.pos - eye).length();
                if d > c.max_dist {
                    continue;
                }
                let Some((sx, sy, _)) = self.camera.project(vp, eye, c.pos) else { continue };
                if sx < -50.0 || sy < -50.0 || sx > vw + 50.0 || sy > vh + 50.0 {
                    continue;
                }
                let score = c.priority - (d / c.max_dist) as f32 * 1.5;
                cands.push((score, c, sx, sy));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut coll = Collider::default();
        let mut verts = Vec::new();
        let mut placed = 0;
        let dpr = self.dpr as f32;
        let lh = font.line_height;
        for (_, c, sx, sy) in cands {
            if placed >= 140 {
                break;
            }
            let (sx, sy) = (sx as f32, sy as f32);
            let s = c.scale;
            let tw = font.measure(&c.text, s);
            let sub_s = s * 0.8;
            let sw = c.sub.as_ref().map_or(0.0, |t| font.measure(t, sub_s));
            let icon_h = if c.icon.is_some() { 10.0 * dpr } else { 0.0 };
            let block_h = lh * s + c.sub.as_ref().map_or(0.0, |_| lh * sub_s);
            let w = tw.max(sw);
            let pad = 3.0 * dpr;
            let bottom = if c.icon.is_some() { sy - icon_h * 0.7 } else { sy + block_h * 0.5 };
            let bx = [sx - w / 2.0 - pad, bottom - block_h - pad, sx + w / 2.0 + pad, sy + icon_h * 0.5 + pad];
            if !coll.try_insert(bx) {
                continue;
            }
            // occlusion test last: it's the expensive part
            if self.heights.occluded(eye, c.pos + DVec3::Z * 15.0) {
                coll.boxes_pop();
                continue;
            }
            if let Some(ic) = c.icon {
                let iw = font.measure(&ic.to_string(), 0.8);
                font.emit(&mut verts, &ic.to_string(), sx - iw / 2.0, sy + icon_h * 0.4, 0.8, c.color, c.halo);
            }
            let mut base = bottom;
            if let Some(sub) = &c.sub {
                font.emit(&mut verts, sub, sx - sw / 2.0, base - lh * sub_s * 0.2, sub_s, [225, 230, 235, 255], c.halo);
                base -= lh * sub_s;
            }
            font.emit(&mut verts, &c.text, sx - tw / 2.0, base - lh * s * 0.2, s, c.color, c.halo);
            placed += 1;
        }
        self.stats.labels = placed;
        self.renderer.set_glyphs(&verts);
    }

    pub fn stats(&self) -> String {
        format!(
            "nodes {} · dem {}/{} (+{}) · img {}/{} (+{}) · vec {} · segs {}k · labels {} · {:.0} fps",
            self.stats.nodes,
            self.dem.resident(),
            self.dem.capacity,
            self.dem.in_flight,
            self.img.resident(),
            self.img.capacity,
            self.img.in_flight,
            self.vtiles.len(),
            self.stats.segments / 1000,
            self.stats.labels,
            self.stats.fps
        )
    }
}
