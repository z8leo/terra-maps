@group(1) @binding(0) var atlas: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct VIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) halo: vec4<f32>,
};

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) halo: vec4<f32>,
};

@vertex
fn vs(in: VIn) -> VOut {
    var o: VOut;
    o.pos = vec4<f32>(in.pos.x * g.viewport.z * 2.0 - 1.0, 1.0 - in.pos.y * g.viewport.w * 2.0, 0.0, 1.0);
    o.uv = in.uv;
    o.color = in.color;
    o.halo = in.halo;
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(atlas));
    let a = textureSample(atlas, samp, in.uv).r;
    var hl = 0.0;
    for (var i = 0; i < 8; i++) {
        let ang = f32(i) * 0.785398;
        let o = vec2<f32>(cos(ang), sin(ang)) * texel * 1.8;
        hl = max(hl, textureSample(atlas, samp, in.uv + o).r);
    }
    hl = clamp(hl * 1.6, 0.0, 1.0) * in.halo.a;
    let ta = a * in.color.a;
    let rgb = in.color.rgb * ta + in.halo.rgb * hl * (1.0 - ta);
    return vec4<f32>(rgb, ta + hl * (1.0 - ta));
}
