//! Web platform shell: canvas surface, HTTP range fetching from pack files,
//! browser-native JPEG decoding, and the JS-facing API. Contains no map logic.

use engine::{Engine, TileRequest};
use pack::{Layer, PackIndex, TileId};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::{spawn_local, JsFuture};

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);
}

struct Shared {
    engine: Engine,
    base: String,
    /// copyExternalImageToTexture (zero-copy) vs. RGBA readback via OffscreenCanvas
    zero_copy: bool,
    /// Must outlive the device: browsers reject async ops (mapAsync) once the
    /// GPU instance is gone.
    _instance: wgpu::Instance,
}

#[wasm_bindgen]
pub struct MapApp {
    inner: Rc<RefCell<Shared>>,
    dpr: f64,
}

fn err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

fn pack_url(base: &str, layer: &Layer) -> String {
    let name = match layer {
        Layer::Dem => "dem",
        Layer::Imagery => "imagery",
        Layer::Vector => "vector",
    };
    format!("{base}/{name}.alpk")
}

/// GET with a byte range; tolerates servers that ignore Range (200 + full body).
async fn fetch_bytes(url: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>, JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let init = web_sys::RequestInit::new();
    let headers = web_sys::Headers::new()?;
    if let Some((s, e)) = range {
        headers.set("Range", &format!("bytes={}-{}", s, e - 1))?;
    }
    init.set_headers(&headers);
    let req = web_sys::Request::new_with_str_and_init(url, &init)?;
    let resp: web_sys::Response = JsFuture::from(window.fetch_with_request(&req)).await?.dyn_into()?;
    if !resp.ok() {
        return Err(err(format!("HTTP {} for {url}", resp.status())));
    }
    let status = resp.status();
    let buf = JsFuture::from(resp.array_buffer()?).await?;
    let bytes = js_sys::Uint8Array::new(&buf).to_vec();
    match (range, status) {
        (Some((s, e)), 200) => Ok(bytes.get(s as usize..e as usize).ok_or("short body")?.to_vec()),
        _ => Ok(bytes),
    }
}

async fn load_index(url: &str) -> Result<PackIndex, JsValue> {
    let pre = fetch_bytes(url, Some((0, pack::PREAMBLE_LEN as u64))).await?;
    let (meta_len, dir_len) = PackIndex::parse_preamble(&pre).map_err(err)?;
    let end = (pack::PREAMBLE_LEN + meta_len + dir_len) as u64;
    let rest = fetch_bytes(url, Some((pack::PREAMBLE_LEN as u64, end))).await?;
    let mut head = pre;
    head.extend_from_slice(&rest);
    PackIndex::parse(&head).map_err(err)
}

/// Decode to RGBA via a 2D OffscreenCanvas (works on every backend).
fn bitmap_to_rgba(bmp: &web_sys::ImageBitmap) -> Result<(Vec<u8>, u32, u32), JsValue> {
    let (w, h) = (bmp.width(), bmp.height());
    let canvas = web_sys::OffscreenCanvas::new(w, h)?;
    let ctx: web_sys::OffscreenCanvasRenderingContext2d = canvas.get_context("2d")?.ok_or("no 2d")?.dyn_into()?;
    ctx.draw_image_with_image_bitmap(bmp, 0.0, 0.0)?;
    let data = ctx.get_image_data(0.0, 0.0, w as f64, h as f64)?;
    Ok((data.data().0, w, h))
}

async fn decode_image(bytes: &[u8]) -> Result<web_sys::ImageBitmap, JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let arr = js_sys::Uint8Array::from(bytes);
    let parts = js_sys::Array::of1(&arr);
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type("image/jpeg");
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts)?;
    let bmp = JsFuture::from(window.create_image_bitmap_with_blob(&blob)?).await?;
    bmp.dyn_into()
}

fn spawn_fetch(inner: Rc<RefCell<Shared>>, req: TileRequest) {
    spawn_local(async move {
        let url = pack_url(&inner.borrow().base, &req.layer);
        let id: TileId = req.id;
        let res = fetch_bytes(&url, Some((req.start, req.end))).await;
        match (res, &req.layer) {
            (Ok(b), Layer::Imagery) => match decode_image(&b).await {
                Ok(bmp) => {
                    let zero_copy = inner.borrow().zero_copy;
                    if zero_copy {
                        inner.borrow_mut().engine.on_imagery_bitmap(id, bmp);
                    } else {
                        match bitmap_to_rgba(&bmp) {
                            Ok((rgba, w, h)) => inner.borrow_mut().engine.on_imagery_rgba(id, &rgba, w, h),
                            Err(e) => {
                                log::warn!("readback {id}: {e:?}");
                                inner.borrow_mut().engine.on_tile_failed(Layer::Imagery, id);
                            }
                        }
                        bmp.close();
                    }
                }
                Err(e) => {
                    log::warn!("decode {id}: {e:?}");
                    inner.borrow_mut().engine.on_tile_failed(Layer::Imagery, id);
                }
            },
            (Ok(b), layer) => {
                let mut s = inner.borrow_mut();
                if let Err(e) = s.engine.on_tile_bytes(layer.clone(), id, &b) {
                    log::warn!("tile {id}: {e}");
                    s.engine.on_tile_failed(layer.clone(), id);
                }
            }
            (Err(e), layer) => {
                log::warn!("fetch {id}: {e:?}");
                inner.borrow_mut().engine.on_tile_failed(layer.clone(), id);
            }
        }
    });
}

/// Create the app on a canvas. `data_url` points at the directory with the packs.
#[wasm_bindgen]
pub async fn create_app(canvas: web_sys::HtmlCanvasElement, data_url: String, force_webgl: bool, zero_copy: bool) -> Result<MapApp, JsValue> {
    let dpr = web_sys::window().map_or(1.0, |w| w.device_pixel_ratio());
    let (w, h) = (canvas.width(), canvas.height());
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = if force_webgl { wgpu::Backends::GL } else { wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL };
    let instance = wgpu::util::new_instance_with_webgpu_detection(desc).await;
    let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(err)?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        })
        .await
        .map_err(err)?;
    let limits = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor { label: Some("alp"), required_limits: limits, ..Default::default() })
        .await
        .map_err(err)?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| log::error!("wgpu: {e}")));

    let mut engine = Engine::new(&adapter, device, queue, surface, w, h, dpr);
    log::info!("backend: {}", engine.backend());

    let base = data_url.trim_end_matches('/').to_string();
    for layer in [Layer::Dem, Layer::Imagery, Layer::Vector] {
        let url = pack_url(&base, &layer);
        match load_index(&url).await {
            Ok(idx) => {
                log::info!("{url}: {} tiles, z{}-{}", idx.entries.len(), idx.meta.min_zoom, idx.meta.max_zoom);
                engine.set_pack(idx);
            }
            Err(e) => log::error!("pack {url}: {e:?}"),
        }
    }
    match fetch_bytes(&format!("{base}/fonts/DejaVuSans-Bold.ttf"), None).await {
        Ok(ttf) => engine.set_font(&ttf).map_err(err)?,
        Err(e) => log::warn!("font: {e:?}"),
    }
    Ok(MapApp { inner: Rc::new(RefCell::new(Shared { engine, base, zero_copy, _instance: instance })), dpr })
}

#[wasm_bindgen]
impl MapApp {
    /// Call from requestAnimationFrame. Returns true if a frame was drawn.
    pub fn frame(&self, time_ms: f64) -> bool {
        let reqs = {
            let mut s = self.inner.borrow_mut();
            let drawn = s.engine.frame(time_ms);
            let reqs = s.engine.take_requests();
            (drawn, reqs)
        };
        for r in reqs.1 {
            spawn_fetch(self.inner.clone(), r);
        }
        reqs.0
    }

    pub fn resize(&mut self, w: u32, h: u32, dpr: f64) {
        self.dpr = dpr;
        self.inner.borrow_mut().engine.resize(w, h, dpr);
    }

    /// Coordinates in CSS pixels.
    pub fn pointer_down(&self, id: i32, x: f64, y: f64, button: u32, modifier: bool) {
        self.inner.borrow_mut().engine.pointer_down(id, x * self.dpr, y * self.dpr, button, modifier);
    }

    pub fn pointer_move(&self, id: i32, x: f64, y: f64) {
        self.inner.borrow_mut().engine.pointer_move(id, x * self.dpr, y * self.dpr);
    }

    pub fn pointer_up(&self, id: i32) {
        self.inner.borrow_mut().engine.pointer_up(id);
    }

    pub fn wheel(&self, dy: f64, x: f64, y: f64) {
        self.inner.borrow_mut().engine.wheel(dy, x * self.dpr, y * self.dpr);
    }

    pub fn set_option(&self, name: &str, value: f64) {
        self.inner.borrow_mut().engine.set_option(name, value);
    }

    pub fn fly_to(&self, lon: f64, lat: f64, distance: f64, tilt: f64, bearing: f64) {
        self.inner.borrow_mut().engine.fly_to(lon, lat, distance, tilt, bearing, 2200.0);
    }

    pub fn jump_to(&self, lon: f64, lat: f64, distance: f64, tilt: f64, bearing: f64) {
        self.inner.borrow_mut().engine.fly_to(lon, lat, distance, tilt, bearing, 1.0);
    }

    /// [lon, lat, elevation, slope_deg] under a CSS pixel, or empty.
    pub fn query(&self, x: f64, y: f64) -> Vec<f64> {
        self.inner.borrow().engine.query(x * self.dpr, y * self.dpr).map(|q| q.to_vec()).unwrap_or_default()
    }

    /// [lon, lat, distance, tilt_deg, bearing_deg] of the current camera.
    pub fn camera(&self) -> Vec<f64> {
        let s = self.inner.borrow();
        let c = &s.engine.camera;
        let ll = s.engine.local.local_to_lonlat([c.target.x, c.target.y]);
        vec![ll[0], ll[1], c.distance, c.tilt.to_degrees(), c.bearing.to_degrees()]
    }

    /// Render offscreen and read back pixels: returns RGBA8 (width*height*4).
    /// Works on WebGPU and WebGL2; used for golden-image tests.
    pub async fn capture(&self) -> Result<js_sys::Uint8Array, JsValue> {
        let scope = self.inner.borrow().engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let cap = self.inner.borrow_mut().engine.capture();
        if let Some(e) = scope.pop().await {
            return Err(err(format!("capture validation: {e}")));
        }
        for (buf, _) in &cap.bands {
            let done = Rc::new(std::cell::Cell::new(None::<bool>));
            let d2 = done.clone();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |r| d2.set(Some(r.is_ok())));
            loop {
                let _ = self.inner.borrow().engine.device().poll(wgpu::PollType::Poll);
                if let Some(ok) = done.get() {
                    if !ok {
                        return Err(err("map failed"));
                    }
                    break;
                }
                let p = js_sys::Promise::new(&mut |res, _| {
                    let _ = web_sys::window().unwrap().set_timeout_with_callback_and_timeout_and_arguments_0(&res, 5);
                });
                JsFuture::from(p).await?;
            }
        }
        let rgba = cap.to_rgba();
        for (buf, _) in &cap.bands {
            buf.unmap();
        }
        Ok(js_sys::Uint8Array::from(&rgba[..]))
    }

    pub fn stats(&self) -> String {
        self.inner.borrow().engine.stats()
    }

    pub fn backend(&self) -> String {
        self.inner.borrow().engine.backend().to_string()
    }

    pub fn attribution(&self) -> String {
        self.inner.borrow().engine.attribution()
    }
}
