//! Region tiler: downloads open data for a region and bakes `.alpk` packs.
//!
//! Sources (all open data, attribution shown in the app):
//! - Elevation: Mapterhorn (Terrarium WebP; in Austria from the BEV 1 m
//!   airborne-laser DGM, CC BY 4.0).
//! - Imagery: basemap.at orthophoto (CC BY 4.0) near Innsbruck,
//!   EOX Sentinel-2 cloudless 2016 (CC BY 4.0) for the far field.
//! - Vectors: OpenStreetMap via Overpass (ODbL).
//!
//! Usage: alp-tiler [out_dir] [cache_dir]

mod osm;
mod sources;

use geo::TileId;
use pack::{Layer, PackMeta, PackWriter};
use sources::{Fetcher, Terrarium};
use std::path::PathBuf;

/// Far-field block: 2x2 tiles at z8 around Innsbruck (Tyrol, ~210 x 200 km).
pub const BLOCK_Z: u8 = 8;
pub const BLOCK: [(u32, u32); 4] = [(135, 89), (136, 89), (135, 90), (136, 90)];
/// High-detail area (lon/lat west, south, east, north): Innsbruck, Nordkette,
/// Patscherkofel, Axamer Lizum, Kalkkögel, Serles, Kühtai.
pub const INNER: [f64; 4] = [10.95, 47.08, 11.80, 47.42];
/// Highest-detail imagery core: city, Nordkette, Patscherkofel.
pub const CORE: [f64; 4] = [11.25, 47.20, 11.55, 47.33];
/// Lidar-detail area: Nordkette from Kemacher/Frau Hitt over Seegrube and
/// Hafelekar to the Rumer Spitze, down to the Hungerburg.
pub const NORDKETTE: [f64; 4] = [11.30, 47.28, 11.47, 47.33];

pub const DEM_FAR_ZOOMS: std::ops::RangeInclusive<u8> = 8..=11;
pub const DEM_NEAR_ZOOMS: std::ops::RangeInclusive<u8> = 12..=13;
/// z16 tiles with 257 samples = 1.6 m spacing (Mapterhorn z15 at 512 px).
pub const DEM_DETAIL_ZOOMS: std::ops::RangeInclusive<u8> = 14..=16;
pub const VECTOR_ZOOM: u8 = 12;

fn block_tiles(z: u8) -> Vec<TileId> {
    let d = z - BLOCK_Z;
    let n = 1u32 << d;
    let mut v = Vec::new();
    for &(bx, by) in &BLOCK {
        for y in 0..n {
            for x in 0..n {
                v.push(TileId::new(z, (bx << d) + x, (by << d) + y));
            }
        }
    }
    v
}

fn block_bounds() -> [f64; 4] {
    let a = TileId::new(BLOCK_Z, 135, 89).merc_bounds();
    let b = TileId::new(BLOCK_Z, 136, 90).merc_bounds();
    let sw = geo::merc_to_lonlat(a[0], b[1]);
    let ne = geo::merc_to_lonlat(b[2], a[3]);
    [sw[0], sw[1], ne[0], ne[1]]
}

fn build_tag() -> String {
    format!("alp-tiler {} (unix {})", env!("CARGO_PKG_VERSION"), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let out = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("web/data"));
    let cache = PathBuf::from(args.get(2).map(String::as_str).unwrap_or("data-cache"));
    std::fs::create_dir_all(&out)?;
    let fetcher = Fetcher::new(cache.clone());

    // ---------------- DEM ----------------
    let mut dem_targets: Vec<TileId> = DEM_FAR_ZOOMS.flat_map(block_tiles).collect();
    for z in DEM_NEAR_ZOOMS {
        dem_targets.extend(geo::tiles_in_bbox(INNER, z));
    }
    for z in DEM_DETAIL_ZOOMS {
        dem_targets.extend(geo::tiles_in_bbox(NORDKETTE, z));
    }
    eprintln!("DEM: {} target tiles", dem_targets.len());
    let terrarium = Terrarium::new(&fetcher, &dem_targets);
    let mut w = PackWriter::new(PackMeta {
        layer: Layer::Dem,
        format: "dem-dq-zstd".into(),
        min_zoom: 0,
        max_zoom: 0,
        bounds: block_bounds(),
        attribution: "Elevation: Mapterhorn (BEV ALS-DGM 1 m, CC BY 4.0; Copernicus GLO-30)".into(),
        build: build_tag(),
    });
    let mut raw_bytes = 0usize;
    for t in &dem_targets {
        let tile = terrarium.bake_dem_tile(t);
        let (lo, hi) = tile.min_max();
        let enc = pack::dem::encode(&tile);
        raw_bytes += terrarium.source_size(t);
        w.add(*t, enc, lo, hi);
    }
    let bytes = w.finish();
    eprintln!("DEM pack: {} tiles, {:.1} MB (Terrarium WebP source: {:.1} MB)", dem_targets.len(), mb(bytes.len()), mb(raw_bytes));
    std::fs::write(out.join("dem.alpk"), &bytes)?;

    // ---------------- Imagery ----------------
    let mut img_jobs: Vec<(TileId, String)> = Vec::new();
    for z in 8..=11u8 {
        for t in block_tiles(z) {
            img_jobs.push((t, sources::eox_url(&t)));
        }
    }
    for z in 12..=14u8 {
        for t in geo::tiles_in_bbox(INNER, z) {
            img_jobs.push((t, sources::basemap_url(&t)));
        }
    }
    for t in geo::tiles_in_bbox(CORE, 15) {
        img_jobs.push((t, sources::basemap_url(&t)));
    }
    for t in geo::tiles_in_bbox(NORDKETTE, 16) {
        img_jobs.push((t, sources::basemap_url(&t)));
    }
    eprintln!("Imagery: {} tiles", img_jobs.len());
    let urls: Vec<String> = img_jobs.iter().map(|(_, u)| u.clone()).collect();
    fetcher.prefetch(&urls, 6);
    let mut w = PackWriter::new(PackMeta {
        layer: Layer::Imagery,
        format: "jpeg".into(),
        min_zoom: 0,
        max_zoom: 0,
        bounds: block_bounds(),
        attribution: "Imagery: basemap.at (CC BY 4.0), Sentinel-2 cloudless 2016 by EOX (CC BY 4.0)".into(),
        build: build_tag(),
    });
    let (mut missing, mut nodata) = (0, 0);
    for (t, url) in &img_jobs {
        match fetcher.get(url) {
            Some(b) if b.len() > 200 && b.starts_with(&[0xFF, 0xD8]) => {
                // basemap.at fills areas outside Austria with white: drop such tiles so the
                // engine falls back to the (Sentinel-2) ancestor instead of drawing white
                if t.z >= 12 && white_fraction(&b) > 0.04 {
                    nodata += 1;
                    continue;
                }
                w.add(*t, b, 0.0, 0.0)
            }
            _ => missing += 1,
        }
    }
    let n = w.len();
    let bytes = w.finish();
    eprintln!("Imagery pack: {n} tiles ({missing} missing, {nodata} no-data), {:.1} MB", mb(bytes.len()));
    std::fs::write(out.join("imagery.alpk"), &bytes)?;

    // ---------------- Vectors ----------------
    let osm = osm::load(&fetcher, INNER)?;
    let tiles = osm::bake_tiles(&osm, &terrarium, VECTOR_ZOOM, INNER, NORDKETTE);
    let mut w = PackWriter::new(PackMeta {
        layer: Layer::Vector,
        format: "vec-baked-zstd".into(),
        min_zoom: 0,
        max_zoom: 0,
        bounds: INNER,
        attribution: "© OpenStreetMap contributors (ODbL)".into(),
        build: build_tag(),
    });
    let (mut nl, mut np) = (0, 0);
    for (t, vt) in tiles {
        nl += vt.lines.len();
        np += vt.points.len();
        w.add(t, pack::vector::encode(&vt), 0.0, 0.0);
    }
    let n = w.len();
    let bytes = w.finish();
    eprintln!("Vector pack: {n} tiles, {nl} lines, {np} points, {:.2} MB", mb(bytes.len()));
    std::fs::write(out.join("vector.alpk"), &bytes)?;
    Ok(())
}

/// Fraction of (near-)pure white pixels: no-data fill in orthophoto services.
fn white_fraction(jpeg: &[u8]) -> f64 {
    let Ok(img) = image::load_from_memory(jpeg) else { return 1.0 };
    let img = img.to_rgb8();
    let white = img.pixels().filter(|p| p[0] >= 252 && p[1] >= 252 && p[2] >= 252).count();
    white as f64 / (img.width() * img.height()).max(1) as f64
}

fn mb(n: usize) -> f64 {
    n as f64 / 1_048_576.0
}
