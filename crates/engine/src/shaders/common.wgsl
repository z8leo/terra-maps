struct Globals {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,        // xyz (local m), time (s)
    cam_fwd: vec4<f32>,    // xyz, tan(fov/2)
    cam_right: vec4<f32>,  // xyz, aspect
    cam_up: vec4<f32>,     // xyz, device pixel ratio
    viewport: vec4<f32>,   // w, h, 1/w, 1/h (physical px)
    sun: vec4<f32>,        // dir (towards sun), ambient
    fog: vec4<f32>,        // rgb, density (1/m)
    params: vec4<f32>,     // imagery on, slope overlay on, contours on, hillshade strength
    params2: vec4<f32>,    // exaggeration, debug lod, -, -
};
@group(0) @binding(0) var<uniform> g: Globals;

fn apply_fog(c: vec3<f32>, dist: f32, h: f32) -> vec3<f32> {
    // exponential distance fog, slightly thinner at altitude
    let density = g.fog.w * mix(1.0, 0.6, clamp((h - 500.0) / 3000.0, 0.0, 1.0));
    let f = 1.0 - exp(-pow(dist * density, 1.25));
    return mix(c, g.fog.rgb, clamp(f, 0.0, 1.0));
}
