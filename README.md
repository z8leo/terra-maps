# Alpine Map MVP: Rust 3D map engine in the browser (Innsbruck)

A 3D outdoor map: terrain, orthophotos, OSM trails, peaks and huts around
Innsbruck. The engine is written in Rust and runs in the browser through
WebAssembly. Every rendering and interaction decision lives in one
platform-agnostic core, so the same engine can later run in iOS, Android and
desktop shells.

![Innsbruck and the Nordkette](docs/screenshot-innsbruck.jpg)

| Winter mode (Axamer Lizum) | Hillshade + contours (Serles) | Slope angle (Patscherkofel) |
|---|---|---|
| ![](docs/winter-axamer-lizum.jpg) | ![](docs/hillshade-contours-serles.jpg) | ![](docs/slope-patscherkofel.jpg) |

**Nordkette in lidar detail.** Above the Hungerburg, the DEM comes from the
[Mapterhorn](https://mapterhorn.com) BEV 1 m airborne-laser DGM, sampled at 1.6 m.
Left: the previous ~10 m source. Right: Mapterhorn (`?place=seegrube&imagery=0`).

![Before/after: 10 m vs 1.6 m DEM](docs/lidar-before-after.jpg)

## Run it

```bash
# 1. data: downloads open data (cached in data-cache/) and bakes web/data/*.alpk  (~5 min first time)
cargo run --release -p alp-tiler -- web/data data-cache

# 2. engine -> wasm (adds the wasm32 target and installs the matching wasm-bindgen-cli automatically)
./build-web.sh

# 3. serve (any static server with HTTP Range support; a CDN or object store works the same way)
python3 -I tools/serve.py web 8080      # open http://localhost:8080
```

URL flags: `?webgl` forces the WebGL2 backend, `?slope`, `?contours`, `?winter`,
`?imagery=0` set the initial toggles, `?place=nordkette` (or `seegrube`) flies to a place, and
`?zerocopy` decodes images in the browser and copies them straight into GPU
textures (fastest on real GPUs).

Controls:
- Drag to pan; the ground point under the cursor stays under it.
- Right-drag or Shift+drag to rotate and tilt.
- Use the wheel to zoom towards the cursor.
- On touch screens: pinch to zoom, twist to rotate, and drag two fingers vertically to tilt.

## Architecture

```
crates/
  geo/     tile math, Web Mercator, Hilbert order, local metric frame   (shared)
  pack/    .alpk container + DEM / vector codecs                         (shared: tiler encodes, engine decodes)
  engine/  platform-agnostic core: camera & gestures, quadtree LOD, tile residency,
           wgpu renderer + WGSL shaders, labels, style, CPU height queries
  web/     thin web shell: canvas surface, HTTP range fetch, image decode, JS API
tools/
  tiler/   OSM + DEM + imagery -> baked packs
  serve.py dev server with Range support
web/       index.html + main.js (UI chrome only, forwards raw input)
```

**What the core owns, for consistency:** rendering with `wgpu` (WebGPU, WebGL2,
and later Metal, Vulkan and DX12), WGSL shaders, text rasterisation (fontdue)
and label placement, styling, camera physics and gesture interpretation.
Platform shells provide a surface, bytes and raw pointer events.

**Rendering:**
- **Terrain:** a screen-space-error quadtree (z8–z19). Nodes split up to 3 levels below the deepest DEM tile, so each node's 33×33 grid reaches the DEM's native sample spacing. All visible nodes are drawn in one instanced draw call. Heights, normals and imagery come from GPU texture arrays that act as resident tile slots with LRU eviction.
- **Fallbacks:** each node uses the deepest *loaded* ancestor tile, so there are never holes, just a coarser view while finer tiles stream in.
- **Edges:** DEM tiles are sampled at grid corners, so neighbouring tiles share exact edge heights. Skirts hide cracks between nodes at different LOD levels.
- **Lines:** draped trails and roads are screen-space quads expanded in the vertex shader. Their heights are baked at build time.
- **Shading:** hillshade, avalanche slope classes and contours are computed per fragment.
- **Labels:** CPU-side priority ordering, collision, and terrain occlusion via ray casts against the DEM.
- **Precision:** reversed-Z infinite projection, with camera-relative coordinates.

**Data formats:** see the `pack` crate docs.

| Pack | Content | Tiles | Size | Notes |
|---|---|---|---|---|
| `dem.alpk` | z8–11 over Tyrol, z12–13 Innsbruck, z14–16 Nordkette (1.6 m) | 1260 | 49.5 MB | 0.1 m quantised; about the same size as the lossless Terrarium WebP source (47.6 MB) |
| `imagery.alpk` | Sentinel-2 z8–11, basemap.at 30 cm z12–15, z16 Nordkette | 2543 | 40.9 MB | JPEG as delivered; no-data border tiles dropped |
| `vector.alpk` | OSM trails (SAC scale), tracks, roads, lifts, pistes, peaks, huts | 77 | 3.5 MB | 35.6k line features, clipped, densified and draped at build time |

- **One file per layer:** a header and directory, then tiles ordered from coarse to fine in Hilbert order. Each tile is one HTTP range request, so packs can be hosted on a CDN as-is, and the same file can serve as the offline copy.
- **Style table instead of baked styles:** the vector payload keeps a compact (class, sub) attribute per feature and the shader looks it up in a 1.5 KB style table. Switching summer/winter or filtering trail difficulty changes only that uniform, with no geometry rebuild.

## Testing

- **Unit tests:** `cargo test -p alp-geo -p alp-pack --features alp-pack/encode` covers tile math, the Hilbert curve, and container and codec round trips.
- **Golden-image test across backends:** `app.capture()` renders offscreen and reads pixels back through wgpu. Same view on WebGPU vs WebGL2 (headless Chrome, SwiftShader):
  - identical tile selection (162 nodes) and identical label placement;
  - mean pixel difference **0.01/255**, with 0.02% of pixels differing by more than 8, all along one line edge (WebGL's [-1, 1] vs WebGPU's [0, 1] depth range).
  - Reproduce with `node tools/capture.mjs "http://localhost:8080/?nopresent" out.png` (add `&webgl` for the other backend). This needs Playwright and Chromium.
- **Interaction test (scripted mouse):**
  - grab-pan keeps the grabbed ground point under the cursor to within about 10 m at 15 km distance;
  - wheel zoom keeps the point under the cursor fixed;
  - rotation pivots around the terrain point at the screen centre.

## Known limitations / next steps

- **Imagery:** JPEG decoded by the browser and uploaded as RGBA, with no mipmaps. Next: KTX2/Basis (ETC1S/UASTC), then transcode to ASTC/BC7 on download.
- **Vector geometry:** stored as raw quantised coordinates plus zstd. Next: meshopt encoding, dictionary-trained zstd, and lower-zoom generalised vector tiles (currently z12 only, culled beyond 30 km).
- **Main-thread work:** tile decode (zstd, normals) runs on the main thread. Next: web workers, plus OPFS for offline packs.
- **Draping mismatch:** lines are drawn with a distance-proportional depth bias instead of exact draping on the LOD mesh, so very thin ridges can show trails through them.
- **Map coverage:** Mercator only, no globe. The region is fixed to a 2×2 z8 block.
- **WASM size:** 4.5 MB (wgpu plus naga for WebGL). `wasm-opt -Oz` and dropping the WebGL backend once WebGPU is everywhere would shrink it a lot.
- **Headless Chrome with SwiftShader:** `mapAsync` breaks once a WebGPU canvas has been presented, which is why golden tests use `?nopresent`. This doesn't affect real browsers.

## Data & licences

- **Elevation:** [Mapterhorn](https://mapterhorn.com/attribution) terrain tiles. In Austria: BEV – Bundesamt für Eich- und Vermessungswesen, ALS-DGM 1 m (CC BY 4.0); elsewhere Copernicus GLO-30 and other open sources.
- **Imagery:**
  - © basemap.at (CC BY 4.0);
  - Sentinel-2 cloudless 2016 by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016, CC BY 4.0).
- **Map data:** © OpenStreetMap contributors (ODbL).
- **Font:** DejaVu Sans (Bitstream Vera licence).
