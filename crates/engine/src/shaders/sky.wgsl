struct VOut { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: VOut;
    o.pos = vec4<f32>(p, 0.0, 1.0);
    o.ndc = p;
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let t = g.cam_fwd.w;
    let dir = normalize(g.cam_fwd.xyz + g.cam_right.xyz * in.ndc.x * t * g.cam_right.w + g.cam_up.xyz * in.ndc.y * t);
    let e = max(dir.z, 0.0);
    let zenith = vec3<f32>(0.24, 0.45, 0.78);
    var c = mix(g.fog.rgb, zenith, pow(e, 0.45));
    // soft sun glow
    let s = max(dot(dir, g.sun.xyz), 0.0);
    c += vec3<f32>(1.0, 0.9, 0.7) * pow(s, 64.0) * 0.5;
    return vec4<f32>(c, 1.0);
}
