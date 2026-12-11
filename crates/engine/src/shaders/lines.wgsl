struct Style {
    color: array<vec4<f32>, 32>,
    casing: array<vec4<f32>, 32>,
    params: array<vec4<f32>, 32>,  // width px, casing px, max distance m, enabled
};
@group(0) @binding(1) var<uniform> style: Style;

struct VIn {
    @builtin(vertex_index) vi: u32,
    @location(0) p0: vec3<f32>,
    @location(1) p1: vec3<f32>,
    @location(2) sid: u32,
};

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) across: f32,
    @location(1) @interpolate(flat) widths: vec2<f32>,   // inner half width, outer half width (px)
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) casing: vec4<f32>,
};

fn hidden() -> VOut {
    var o: VOut;
    o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.across = 0.0;
    o.widths = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    o.casing = vec4<f32>(0.0);
    return o;
}

@vertex
fn vs(in: VIn) -> VOut {
    let corner = in.vi % 6u;
    var end = 0.0;
    var side = -1.0;
    switch corner {
        case 1u: { side = 1.0; }
        case 2u, 3u: { end = 1.0; }
        case 4u: { side = 1.0; }
        case 5u: { end = 1.0; side = 1.0; }
        default: {}
    }
    let sid = min(in.sid, 31u);
    let p = style.params[sid];
    var r0 = in.p0 - g.eye.xyz;
    var r1 = in.p1 - g.eye.xyz;
    let dist = length((r0 + r1) * 0.5);
    let fade = 1.0 - smoothstep(p.z * 0.6, p.z, dist);
    if (p.w < 0.5 || fade <= 0.001) { return hidden(); }
    // pull towards the camera: hides the residual mismatch between the exact
    // baked heights and the LOD terrain mesh. Screen-space LOD keeps the grid
    // spacing at ~1% of view distance, so the bias scales the same way.
    r0 = r0 * (1.0 - 0.01) - normalize(r0) * 6.0;
    r1 = r1 * (1.0 - 0.01) - normalize(r1) * 6.0;
    var a = g.view_proj * vec4<f32>(r0, 1.0);
    var b = g.view_proj * vec4<f32>(r1, 1.0);
    let near_w = 0.5;
    if (a.w < near_w && b.w < near_w) { return hidden(); }
    if (a.w < near_w) { a = mix(a, b, (near_w - a.w) / (b.w - a.w)); }
    if (b.w < near_w) { b = mix(b, a, (near_w - b.w) / (a.w - b.w)); }
    let half_vp = g.viewport.xy * 0.5;
    let sa = a.xy / a.w * half_vp;
    let sb = b.xy / b.w * half_vp;
    var dir = sb - sa;
    let len = length(dir);
    dir = select(vec2<f32>(1.0, 0.0), dir / len, len > 1e-4);
    let nrm = vec2<f32>(-dir.y, dir.x);
    let dpr = g.cam_up.w;
    // lines get a bit thinner far away
    let scale = mix(1.0, 0.6, clamp(dist / p.z, 0.0, 1.0));
    let inner = p.x * 0.5 * dpr * scale;
    let outer = inner + p.y * dpr * scale + 0.5;
    let base = select(a, b, end > 0.5);
    let s = select(sa, sb, end > 0.5);
    let sp = s + nrm * side * outer + dir * outer * select(-1.0, 1.0, end > 0.5);
    var o: VOut;
    o.pos = vec4<f32>(sp / half_vp * base.w, base.z, base.w);
    o.across = side * outer;
    o.widths = vec2<f32>(inner, outer);
    o.color = vec4<f32>(style.color[sid].rgb, style.color[sid].a * fade);
    o.casing = vec4<f32>(style.casing[sid].rgb, style.casing[sid].a * fade);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let d = abs(in.across);
    let inner_a = 1.0 - smoothstep(in.widths.x - 0.5, in.widths.x + 0.5, d);
    let outer_a = 1.0 - smoothstep(in.widths.y - 1.0, in.widths.y, d);
    let c = mix(in.casing, in.color, inner_a);
    let a = c.a * outer_a;
    return vec4<f32>(c.rgb * a, a);
}
