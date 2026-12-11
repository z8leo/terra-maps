//! OSM -> outdoor schema -> baked (clipped, densified, draped) vector tiles.

use crate::sources::{Fetcher, Terrarium};
use geo::TileId;
use pack::vector::{class, Feature, Line, Point, VectorTile};
use serde_json::Value;
use std::collections::BTreeMap;

pub struct OsmLine {
    pub feature: Feature,
    pub lonlat: Vec<[f64; 2]>,
}

pub struct OsmPoint {
    pub feature: Feature,
    pub lonlat: [f64; 2],
}

pub struct Osm {
    pub lines: Vec<OsmLine>,
    pub points: Vec<OsmPoint>,
}

pub fn load(fetcher: &Fetcher, bbox: [f64; 4]) -> Result<Osm, Box<dyn std::error::Error>> {
    let [w, s, e, n] = bbox;
    let bb = format!("{s},{w},{n},{e}");
    let q = format!(
        r#"[out:json][timeout:300][bbox:{bb}];
(
  way["highway"~"^(path|footway|bridleway|steps|track)$"];
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"];
  way["aerialway"];
  way["piste:type"];
  way["railway"~"^(rail|narrow_gauge|funicular|light_rail)$"];
  node["natural"~"^(peak|saddle)$"]["name"];
  nwr["tourism"~"^(alpine_hut|wilderness_hut)$"];
  node["place"~"^(city|town|village)$"];
);
out geom qt;"#
    );
    eprintln!("OSM: querying Overpass for {bb} (cached after first run)...");
    let key = format!("overpass_{}.json", bb.replace(',', "_"));
    let body = fetcher.post_cached("https://overpass-api.de/api/interpreter", &q, &key).ok_or("overpass failed")?;
    let v: Value = serde_json::from_slice(&body)?;
    let mut osm = Osm { lines: Vec::new(), points: Vec::new() };
    let els = v["elements"].as_array().ok_or("no elements")?;
    for el in els {
        let tags = &el["tags"];
        let tag = |k: &str| tags[k].as_str();
        let name = tag("name").map(str::to_owned);
        let ele = tag("ele").and_then(parse_ele);
        match el["type"].as_str() {
            Some("node") => {
                let ll = [el["lon"].as_f64().unwrap_or(0.0), el["lat"].as_f64().unwrap_or(0.0)];
                if let Some((c, sub)) = classify_point(tags) {
                    osm.points.push(OsmPoint { feature: Feature { class: c, sub, name, ele }, lonlat: ll });
                }
            }
            Some("way") => {
                let Some(geom) = el["geometry"].as_array() else { continue };
                let pts: Vec<[f64; 2]> = geom.iter().filter_map(|g| Some([g["lon"].as_f64()?, g["lat"].as_f64()?])).collect();
                if pts.len() < 2 {
                    continue;
                }
                if let Some((c, sub)) = classify_point(tags) {
                    // hut mapped as building outline -> centroid
                    let k = pts.len() as f64;
                    let c_ll = pts.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / k, a[1] + p[1] / k]);
                    osm.points.push(OsmPoint { feature: Feature { class: c, sub, name: name.clone(), ele }, lonlat: c_ll });
                    continue;
                }
                // one way can carry several features (summer track + winter piste)
                for (c, sub) in classify_line(tags) {
                    let keep_name = matches!(c, class::AERIALWAY | class::PISTE | class::ROAD);
                    osm.lines.push(OsmLine {
                        feature: Feature { class: c, sub, name: if keep_name { name.clone() } else { None }, ele: None },
                        lonlat: pts.clone(),
                    });
                }
            }
            Some("relation") => {
                if let (Some((c, sub)), Some(b)) = (classify_point(tags), el.get("bounds")) {
                    let ll = [
                        (b["minlon"].as_f64().unwrap_or(0.0) + b["maxlon"].as_f64().unwrap_or(0.0)) / 2.0,
                        (b["minlat"].as_f64().unwrap_or(0.0) + b["maxlat"].as_f64().unwrap_or(0.0)) / 2.0,
                    ];
                    osm.points.push(OsmPoint { feature: Feature { class: c, sub, name, ele }, lonlat: ll });
                }
            }
            _ => {}
        }
    }
    eprintln!("OSM: {} line features, {} point features", osm.lines.len(), osm.points.len());
    Ok(osm)
}

fn parse_ele(s: &str) -> Option<i32> {
    let s: String = s.chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ',').collect();
    s.replace(',', ".").parse::<f64>().ok().map(|v| v.round() as i32)
}

fn classify_point(tags: &Value) -> Option<(u8, u8)> {
    let tag = |k: &str| tags[k].as_str();
    match (tag("natural"), tag("tourism"), tag("place")) {
        (Some("peak"), ..) => Some((class::PEAK, 0)),
        (Some("saddle"), ..) => Some((class::SADDLE, 0)),
        (_, Some("alpine_hut"), _) => Some((class::HUT, 1)),
        (_, Some("wilderness_hut"), _) => Some((class::HUT, 2)),
        (.., Some("city")) => Some((class::PLACE, 1)),
        (.., Some("town")) => Some((class::PLACE, 2)),
        (.., Some("village")) => Some((class::PLACE, 3)),
        _ => None,
    }
}

fn classify_line(tags: &Value) -> Vec<(u8, u8)> {
    let tag = |k: &str| tags[k].as_str();
    let mut out = Vec::new();
    match tag("highway") {
        Some("path" | "footway" | "bridleway" | "steps") => {
            let sac = match tag("sac_scale") {
                Some("hiking") => 1,
                Some("mountain_hiking") => 2,
                Some("demanding_mountain_hiking") => 3,
                Some("alpine_hiking") => 4,
                Some("demanding_alpine_hiking") => 5,
                Some("difficult_alpine_hiking") => 6,
                _ => 0,
            };
            // urban sidewalks without any hiking tag are noise for this app
            if !(tag("highway") == Some("footway") && sac == 0) {
                out.push((class::PATH, sac));
            }
        }
        Some("track") => {
            let g = tag("tracktype").and_then(|t| t.strip_prefix("grade")).and_then(|g| g.parse().ok()).unwrap_or(0);
            out.push((class::TRACK, g));
        }
        Some("motorway" | "trunk") => out.push((class::ROAD, 1)),
        Some("primary") => out.push((class::ROAD, 2)),
        Some("secondary") => out.push((class::ROAD, 3)),
        Some("tertiary") => out.push((class::ROAD, 4)),
        _ => {}
    }
    if let Some(a) = tag("aerialway") {
        let sub = match a {
            "cable_car" | "gondola" | "mixed_lift" => 1,
            "chair_lift" => 2,
            "drag_lift" | "t-bar" | "j-bar" | "platter" | "rope_tow" | "magic_carpet" => 3,
            "station" | "pylon" | "goods" | "zip_line" => 0,
            _ => 4,
        };
        if sub > 0 {
            out.push((class::AERIALWAY, sub));
        }
    }
    match tag("piste:type") {
        Some("downhill") => {
            let d = match tag("piste:difficulty") {
                Some("novice" | "easy") => 1,
                Some("intermediate") => 2,
                Some("advanced") => 3,
                Some("expert" | "freeride" | "extreme") => 4,
                _ => 2,
            };
            out.push((class::PISTE, d));
        }
        Some("skitour") => out.push((class::SKITOUR, 0)),
        _ => {}
    }
    if let Some("rail" | "narrow_gauge" | "funicular" | "light_rail") = tag("railway") {
        out.push((class::RAILWAY, 0));
    }
    out
}

/// Liang-Barsky clip of segment a-b to the unit square at (tx, ty).
fn clip(a: [f64; 2], b: [f64; 2], tx: f64, ty: f64) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let d = [b[0] - a[0], b[1] - a[1]];
    for (p, q) in [(-d[0], a[0] - tx), (d[0], tx + 1.0 - a[0]), (-d[1], a[1] - ty), (d[1], ty + 1.0 - a[1])] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 < t1).then_some((t0, t1))
}

/// Clip to tiles at zoom `z`, densify to ~15 m and drape on the DEM.
pub fn bake_tiles(osm: &Osm, dem: &Terrarium, z: u8, bbox: [f64; 4], detail: [f64; 4]) -> BTreeMap<TileId, VectorTile> {
    let valid: std::collections::HashSet<TileId> = geo::tiles_in_bbox(bbox, z).into_iter().collect();
    let mut tiles: BTreeMap<TileId, VectorTile> = BTreeMap::new();
    // Highest DEM zoom used for draping (matches the deepest DEM tiles in the pack).
    // Inside the lidar-detail area, drape on the deepest DEM so trails sit on the 1.6 m terrain.
    let dem_z = *crate::DEM_NEAR_ZOOMS.end();
    let detail_z = *crate::DEM_DETAIL_ZOOMS.end();
    let [dx0, dy1] = geo::lonlat_to_tile_f(detail[0], detail[1], z);
    let [dx1, dy0] = geo::lonlat_to_tile_f(detail[2], detail[3], z);
    let lat0 = (bbox[1] + bbox[3]) / 2.0;
    let tile_m = geo::WORLD_SIZE * lat0.to_radians().cos() / (1u64 << z) as f64;
    let step = 15.0 / tile_m;
    let h_at = |p: [f64; 2]| {
        let zz = if p[0] >= dx0 && p[0] <= dx1 && p[1] >= dy0 && p[1] <= dy1 { detail_z } else { dem_z };
        let scale = (1u64 << (zz - z)) as f64 * 256.0;
        dem.sample(zz, p[0] * scale, p[1] * scale)
    };

    let mut feature_index: Vec<BTreeMap<TileId, u32>> = Vec::new();
    let mut add_feature = |tiles: &mut BTreeMap<TileId, VectorTile>, fi: usize, t: TileId, f: &Feature| -> u32 {
        if feature_index.len() <= fi {
            feature_index.resize(fi + 1, BTreeMap::new());
        }
        *feature_index[fi].entry(t).or_insert_with(|| {
            let vt = tiles.entry(t).or_default();
            vt.features.push(f.clone());
            (vt.features.len() - 1) as u32
        })
    };

    for (li, l) in osm.lines.iter().enumerate() {
        let pts: Vec<[f64; 2]> = l.lonlat.iter().map(|p| geo::lonlat_to_tile_f(p[0], p[1], z)).collect();
        // densify, then compute heights on the dense polyline (before clipping,
        // so lines spanning tiles get continuous heights)
        let mut dense = vec![pts[0]];
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let n = (len / step).ceil().max(1.0) as usize;
            for k in 1..=n {
                let t = k as f64 / n as f64;
                dense.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
        let mut hs: Vec<f32> = dense.iter().map(|p| h_at(*p)).collect();
        if l.feature.class == class::AERIALWAY {
            // cables run straight between stations, ~12 m above ground, never below terrain
            let mut cum = vec![0.0f64];
            for w in dense.windows(2) {
                cum.push(cum.last().unwrap() + ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt());
            }
            let total = cum.last().copied().unwrap_or(0.0).max(1e-12);
            let (h0, h1) = (hs[0] + 12.0, *hs.last().unwrap() + 12.0);
            for (i, h) in hs.iter_mut().enumerate() {
                let lin = h0 + (h1 - h0) * (cum[i] / total) as f32;
                *h = lin.max(*h + 8.0);
            }
        }
        // clip segment-wise and stitch runs per tile
        let mut open: BTreeMap<TileId, usize> = BTreeMap::new(); // tile -> index of open line
        for (si, w) in dense.windows(2).enumerate() {
            let (a, b) = (w[0], w[1]);
            let (ha, hb) = (hs[si], hs[si + 1]);
            let (x0, x1) = (a[0].min(b[0]).floor() as u32, a[0].max(b[0]).floor() as u32);
            let (y0, y1) = (a[1].min(b[1]).floor() as u32, a[1].max(b[1]).floor() as u32);
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    let t = TileId::new(z, tx, ty);
                    if !valid.contains(&t) {
                        continue;
                    }
                    let Some((t0, t1)) = clip(a, b, tx as f64, ty as f64) else { continue };
                    let at = |t: f64| {
                        [(a[0] + (b[0] - a[0]) * t - tx as f64) as f32, (a[1] + (b[1] - a[1]) * t - ty as f64) as f32, ha + (hb - ha) * t as f32]
                    };
                    let (ca, cb) = (at(t0), at(t1));
                    let fidx = add_feature(&mut tiles, li, t, &l.feature);
                    let vt = tiles.get_mut(&t).unwrap();
                    let cont = open.get(&t).copied().filter(|&i| {
                        let last = vt.lines[i].pts.last().unwrap();
                        (last[0] - ca[0]).abs() < 1e-6 && (last[1] - ca[1]).abs() < 1e-6
                    });
                    match cont {
                        Some(i) => vt.lines[i].pts.push(cb),
                        None => {
                            vt.lines.push(Line { feature: fidx, pts: vec![ca, cb] });
                            open.insert(t, vt.lines.len() - 1);
                        }
                    }
                }
            }
        }
    }
    feature_index.clear();
    for p in &osm.points {
        let [fx, fy] = geo::lonlat_to_tile_f(p.lonlat[0], p.lonlat[1], z);
        let t = TileId::new(z, fx.floor() as u32, fy.floor() as u32);
        if !valid.contains(&t) {
            continue;
        }
        let vt = tiles.entry(t).or_default();
        vt.features.push(p.feature.clone());
        let feature = (vt.features.len() - 1) as u32;
        vt.points.push(Point { feature, pos: [(fx - t.x as f64) as f32, (fy - t.y as f64) as f32, h_at([fx, fy])] });
    }
    tiles
}
