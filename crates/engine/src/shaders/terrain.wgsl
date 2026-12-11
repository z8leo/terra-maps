@group(1) @binding(0) var dem_tex: texture_2d_array<f32>;
@group(1) @binding(1) var nrm_tex: texture_2d_array<f32>;
@group(1) @binding(2) var img_tex: texture_2d_array<f32>;
@group(1) @binding(3) var samp: sampler;

struct VIn {
    @location(0) uvs: vec3<f32>,   // u, v (0..1, v south), skirt flag
    @location(1) rect: vec4<f32>,  // min_x, max_y, size_x, size_y (local m)
    @location(2) dem: vec4<f32>,   // uv offset, uv scale, layer
    @location(3) img: vec4<f32>,   // uv offset, uv scale, layer (-1 = none)
    @location(4) misc: vec4<f32>,  // skirt depth (m), node zoom, -, -
};

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) dem_uv: vec2<f32>,
    @location(1) img_uv: vec2<f32>,
    @location(2) rel: vec3<f32>,
    @location(3) @interpolate(flat) layers: vec2<f32>,
    @location(4) @interpolate(flat) zoom: f32,
};

const DEM_N: f32 = 257.0;

fn height_at(uv: vec2<f32>, layer: i32) -> f32 {
    let p = clamp(uv * (DEM_N - 1.0), vec2<f32>(0.0), vec2<f32>(DEM_N - 1.0));
    let i0 = vec2<i32>(floor(p));
    let i1 = min(i0 + vec2<i32>(1), vec2<i32>(i32(DEM_N) - 1));
    let f = p - floor(p);
    let a = textureLoad(dem_tex, i0, layer, 0).r;
    let b = textureLoad(dem_tex, vec2<i32>(i1.x, i0.y), layer, 0).r;
    let c = textureLoad(dem_tex, vec2<i32>(i0.x, i1.y), layer, 0).r;
    let d = textureLoad(dem_tex, i1, layer, 0).r;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

@vertex
fn vs(in: VIn) -> VOut {
    let dem_uv = in.dem.xy + in.uvs.xy * in.dem.z;
    var h = height_at(dem_uv, i32(in.dem.w)) * g.params2.x;
    h -= in.uvs.z * in.misc.x;
    let world = vec3<f32>(in.rect.x + in.uvs.x * in.rect.z, in.rect.y - in.uvs.y * in.rect.w, h);
    let rel = world - g.eye.xyz;
    var o: VOut;
    o.pos = g.view_proj * vec4<f32>(rel, 1.0);
    o.dem_uv = dem_uv;
    o.img_uv = in.img.xy + in.uvs.xy * in.img.z;
    o.rel = rel;
    o.layers = vec2<f32>(in.dem.w, in.img.w);
    o.zoom = in.misc.y;
    return o;
}

fn hypsometric(h: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.56, 0.66, 0.45);
    let c1 = vec3<f32>(0.74, 0.74, 0.55);
    let c2 = vec3<f32>(0.80, 0.77, 0.70);
    let c3 = vec3<f32>(0.95, 0.95, 0.97);
    if (h < 1200.0) { return mix(c0, c1, clamp((h - 500.0) / 700.0, 0.0, 1.0)); }
    if (h < 2200.0) { return mix(c1, c2, (h - 1200.0) / 1000.0); }
    return mix(c2, c3, clamp((h - 2200.0) / 800.0, 0.0, 1.0));
}

fn slope_color(deg: f32) -> vec4<f32> {
    // avalanche-terrain classes
    if (deg < 30.0) { return vec4<f32>(0.0); }
    if (deg < 35.0) { return vec4<f32>(1.0, 0.88, 0.15, 0.55); }
    if (deg < 40.0) { return vec4<f32>(1.0, 0.52, 0.08, 0.6); }
    if (deg < 45.0) { return vec4<f32>(0.9, 0.1, 0.1, 0.6); }
    return vec4<f32>(0.55, 0.2, 0.75, 0.6);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let dem_layer = i32(in.layers.x);
    let nuv = (in.dem_uv * (DEM_N - 1.0) + 0.5) / DEM_N;
    let ns = textureSample(nrm_tex, samp, nuv, dem_layer);
    let nxy = ns.xy * 2.0 - 1.0;
    let n = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
    let img = textureSample(img_tex, samp, in.img_uv, max(i32(in.layers.y), 0)).rgb;
    let h = height_at(in.dem_uv, dem_layer);

    let lambert = max(dot(n, g.sun.xyz), 0.0);
    let shade = g.sun.w + (1.0 - g.sun.w) * lambert * 1.35;
    var c: vec3<f32>;
    if (g.params.x > 0.5 && in.layers.y >= 0.0) {
        c = img * mix(1.0, shade, g.params.w * 0.45);
    } else {
        let steep = smoothstep(0.75, 0.6, n.z);
        let base = mix(hypsometric(h), vec3<f32>(0.72, 0.70, 0.68), steep * 0.6);
        c = base * mix(1.0, shade, g.params.w);
    }

    if (g.params.y > 0.5) {
        let deg = degrees(acos(clamp(n.z, 0.0, 1.0)));
        let s = slope_color(deg);
        c = mix(c, s.rgb, s.a);
    }

    if (g.params.z > 0.5) {
        // contour lines: 100 m (index every 500 m), anti-aliased via derivatives
        let w = max(fwidth(h), 1e-3);
        let d100 = abs(fract(h / 100.0 + 0.5) - 0.5) * 100.0 / w;
        let d500 = abs(fract(h / 500.0 + 0.5) - 0.5) * 500.0 / w;
        let line100 = 1.0 - smoothstep(0.4, 1.2, d100);
        let line500 = 1.0 - smoothstep(0.8, 1.8, d500);
        // fade minor contours where they'd be denser than ~4 px
        let density = clamp(100.0 / (w * 4.0), 0.0, 1.0);
        let ink = vec3<f32>(0.42, 0.26, 0.12);
        c = mix(c, ink, max(line100 * 0.45 * density, line500 * 0.7));
    }

    if (g.params2.y > 0.5) {
        let z = in.zoom;
        let k = vec3<f32>(fract(z * 0.37), fract(z * 0.61 + 0.3), fract(z * 0.83 + 0.6));
        c = mix(c, k, 0.35);
    }

    let dist = length(in.rel);
    c = apply_fog(c, dist, h);
    return vec4<f32>(c, 1.0);
}
