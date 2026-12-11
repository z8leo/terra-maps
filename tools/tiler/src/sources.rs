//! HTTP fetching with an on-disk cache, plus the Terrarium DEM sampler.

use geo::TileId;
use pack::dem::{DemTile, DEM_N};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

const USER_AGENT: &str = "alpine-map-mvp-tiler/0.1 (research prototype)";

pub fn eox_url(t: &TileId) -> String {
    format!("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{}/{}/{}.jpg", t.z, t.y, t.x)
}

pub fn basemap_url(t: &TileId) -> String {
    format!("https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{}/{}/{}.jpeg", t.z, t.y, t.x)
}

pub fn terrarium_url(t: &TileId) -> String {
    format!("https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png", t.z, t.x, t.y)
}

pub struct Fetcher {
    dir: PathBuf,
}

impl Fetcher {
    pub fn new(dir: PathBuf) -> Self {
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self, url: &str) -> PathBuf {
        let name = url.trim_start_matches("https://").replace(['/', '?', '&', '='], "_");
        self.dir.join(name)
    }

    /// Cached GET. 404s are cached as empty files and return None.
    pub fn get(&self, url: &str) -> Option<Vec<u8>> {
        let p = self.path(url);
        if let Ok(b) = std::fs::read(&p) {
            return (!b.is_empty()).then_some(b);
        }
        for attempt in 0..4 {
            match ureq::get(url).header("User-Agent", USER_AGENT).call() {
                Ok(mut r) => {
                    let b = r.body_mut().with_config().limit(500 << 20).read_to_vec().ok()?;
                    std::fs::write(&p, &b).ok();
                    return Some(b);
                }
                Err(ureq::Error::StatusCode(404)) | Err(ureq::Error::StatusCode(400)) => {
                    std::fs::write(&p, b"").ok();
                    return None;
                }
                Err(e) => {
                    eprintln!("  fetch error ({attempt}) {url}: {e}");
                    std::thread::sleep(std::time::Duration::from_millis(500 << attempt));
                }
            }
        }
        None
    }

    pub fn post_cached(&self, url: &str, body: &str, cache_key: &str) -> Option<Vec<u8>> {
        let p = self.dir.join(cache_key);
        if let Ok(b) = std::fs::read(&p) {
            return Some(b);
        }
        for attempt in 0..4 {
            match ureq::post(url).header("User-Agent", USER_AGENT).send_form([("data", body)]) {
                Ok(mut r) => {
                    let b = r.body_mut().with_config().limit(1 << 30).read_to_vec().ok()?;
                    std::fs::write(&p, &b).ok();
                    return Some(b);
                }
                Err(e) => {
                    eprintln!("  overpass error ({attempt}): {e}");
                    std::thread::sleep(std::time::Duration::from_secs(10 << attempt));
                }
            }
        }
        None
    }

    /// Fetch many URLs in parallel into the cache.
    pub fn prefetch(&self, urls: &[String], workers: usize) {
        let todo: Vec<&String> = urls.iter().filter(|u| !self.path(u).exists()).collect();
        if todo.is_empty() {
            return;
        }
        eprintln!("  downloading {} files ({} cached)", todo.len(), urls.len() - todo.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(u) = todo.get(i) else { break };
                    self.get(u);
                    if i % 200 == 0 {
                        eprintln!("  {i}/{}", todo.len());
                    }
                });
            }
        });
    }
}

/// Decoded Terrarium tiles with a continuous bilinear sampler.
pub struct Terrarium<'a> {
    fetcher: &'a Fetcher,
    tiles: Mutex<HashMap<TileId, Option<std::sync::Arc<Vec<f32>>>>>,
    sizes: HashMap<TileId, usize>,
}

impl<'a> Terrarium<'a> {
    /// Prefetches every target tile plus its 8 neighbours (edge samples).
    pub fn new(fetcher: &'a Fetcher, targets: &[TileId]) -> Self {
        let mut need: Vec<TileId> = Vec::new();
        for t in targets {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    need.push(TileId::new(t.z, (t.x as i64 + dx) as u32, (t.y as i64 + dy) as u32));
                }
            }
        }
        need.sort();
        need.dedup();
        let urls: Vec<String> = need.iter().map(terrarium_url).collect();
        fetcher.prefetch(&urls, 6);
        let sizes = targets.iter().map(|t| (*t, fetcher.get(&terrarium_url(t)).map_or(0, |b| b.len()))).collect();
        Self { fetcher, tiles: Mutex::new(HashMap::new()), sizes }
    }

    pub fn source_size(&self, t: &TileId) -> usize {
        self.sizes.get(t).copied().unwrap_or(0)
    }

    fn tile(&self, t: TileId) -> Option<std::sync::Arc<Vec<f32>>> {
        if let Some(v) = self.tiles.lock().unwrap().get(&t) {
            return v.clone();
        }
        let decoded = self.fetcher.get(&terrarium_url(&t)).and_then(|b| {
            let img = image::load_from_memory(&b).ok()?.to_rgb8();
            Some(std::sync::Arc::new(
                img.pixels().map(|p| p[0] as f32 * 256.0 + p[1] as f32 + p[2] as f32 / 256.0 - 32768.0).collect::<Vec<f32>>(),
            ))
        });
        self.tiles.lock().unwrap().insert(t, decoded.clone());
        decoded
    }

    fn pixel(&self, z: u8, gx: i64, gy: i64) -> f32 {
        let n = 256i64 << z;
        let gx = gx.clamp(0, n - 1);
        let gy = gy.clamp(0, n - 1);
        let t = TileId::new(z, (gx / 256) as u32, (gy / 256) as u32);
        match self.tile(t) {
            Some(px) => px[((gy % 256) * 256 + gx % 256) as usize],
            None => 0.0,
        }
    }

    /// Bilinear sample at continuous global pixel coordinates (pixel k covers
    /// [k, k+1)) at Terrarium zoom z.
    pub fn sample(&self, z: u8, px: f64, py: f64) -> f32 {
        let (x, y) = (px - 0.5, py - 0.5);
        let (x0, y0) = (x.floor() as i64, y.floor() as i64);
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let a = self.pixel(z, x0, y0);
        let b = self.pixel(z, x0 + 1, y0);
        let c = self.pixel(z, x0, y0 + 1);
        let d = self.pixel(z, x0 + 1, y0 + 1);
        let top = a + (b - a) * fx;
        let bot = c + (d - c) * fx;
        (top + (bot - top) * fy).max(-100.0)
    }

    #[allow(dead_code)]
    pub fn sample_lonlat(&self, z: u8, lon: f64, lat: f64) -> f32 {
        let [fx, fy] = geo::lonlat_to_tile_f(lon, lat, z);
        self.sample(z, fx * 256.0, fy * 256.0)
    }

    /// DEM tile with corner-aligned samples (see pack::dem).
    pub fn bake_dem_tile(&self, t: &TileId) -> DemTile {
        let step = 256.0 / (DEM_N - 1) as f64;
        let mut heights = Vec::with_capacity(DEM_N * DEM_N);
        for j in 0..DEM_N {
            for i in 0..DEM_N {
                let px = t.x as f64 * 256.0 + i as f64 * step;
                let py = t.y as f64 * 256.0 + j as f64 * step;
                heights.push(self.sample(t.z, px, py));
            }
        }
        DemTile { n: DEM_N, heights }
    }
}
