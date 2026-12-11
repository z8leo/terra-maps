//! wgpu renderer: one code path for WebGPU, WebGL2, Metal, Vulkan, DX12.
//! Terrain is a single instanced draw over all selected quadtree nodes, reading
//! heights / normals / imagery from texture arrays (resident tile slots).

use crate::style::StyleTable;
use bytemuck::{Pod, Zeroable};
use pack::dem::DEM_N;
use wgpu::util::DeviceExt;

pub const GRID: u32 = 32;
pub const DEM_SLOTS: u32 = 192;
pub const IMG_SLOTS: u32 = 256;
pub const MAX_NODES: usize = 2048;
pub const MAX_GLYPHS: usize = 16_384;
pub const IMG_SIZE: u32 = 256;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub viewport: [f32; 4],
    pub sun: [f32; 4],
    pub fog: [f32; 4],
    pub params: [f32; 4],
    pub params2: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug)]
pub struct NodeInstance {
    pub rect: [f32; 4],
    pub dem: [f32; 4],
    pub img: [f32; 4],
    pub misc: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Segment {
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub style: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GlyphVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [u8; 4],
    pub halo: [u8; 4],
}

pub struct Capture {
    /// Row bands (some implementations cap mappable buffer size): (buffer, rows)
    pub bands: Vec<(wgpu::Buffer, u32)>,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    pub bgra: bool,
}

impl Capture {
    /// Tightly packed RGBA8 from the mapped buffer.
    /// Tightly packed RGBA8; all bands must be mapped.
    pub fn to_rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.width * self.height * 4) as usize);
        for (buf, rows) in &self.bands {
            let view = buf.get_mapped_range(..).expect("mapped");
            for row in view.chunks(self.bytes_per_row as usize).take(*rows as usize) {
                for px in row[..(self.width * 4) as usize].chunks_exact(4) {
                    if self.bgra {
                        out.extend_from_slice(&[px[2], px[1], px[0], 255]);
                    } else {
                        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                    }
                }
            }
        }
        out
    }
}

pub struct LineMesh {
    pub buf: wgpu::Buffer,
    pub count: u32,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub backend: String,
    depth: wgpu::TextureView,
    globals_buf: wgpu::Buffer,
    style_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    terrain_bg: wgpu::BindGroup,
    sky_pipe: wgpu::RenderPipeline,
    terrain_pipe: wgpu::RenderPipeline,
    line_pipe: wgpu::RenderPipeline,
    label_pipe: wgpu::RenderPipeline,
    grid_vb: wgpu::Buffer,
    grid_ib: wgpu::Buffer,
    grid_indices: u32,
    node_buf: wgpu::Buffer,
    glyph_buf: wgpu::Buffer,
    glyph_count: u32,
    atlas: wgpu::Texture,
    atlas_bg: wgpu::BindGroup,
    pub atlas_size: (u32, u32),
    dem_tex: wgpu::Texture,
    nrm_tex: wgpu::Texture,
    img_tex: wgpu::Texture,
}

fn shader(device: &wgpu::Device, name: &str, src: &str) -> wgpu::ShaderModule {
    let full = format!("{}\n{}", include_str!("shaders/common.wgsl"), src);
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(full.into()) })
}

fn array_texture(device: &wgpu::Device, label: &str, size: u32, layers: u32, format: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | extra,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    })
}

fn array_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn tex_entry(binding: u32, vis: wgpu::ShaderStages, filterable: bool, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: dim, multisampled: false },
        count: None,
    }
}

fn depth_state(write: bool, compare: wgpu::CompareFunction) -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState {
        format: DEPTH,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: Default::default(),
        bias: Default::default(),
    })
}

/// Terrain grid: (GRID+1)^2 vertices + 4 skirts. Vertex = (u, v, skirt).
fn grid_mesh() -> (Vec<[f32; 3]>, Vec<u32>) {
    let n = GRID + 1;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for y in 0..n {
        for x in 0..n {
            v.push([x as f32 / GRID as f32, y as f32 / GRID as f32, 0.0]);
        }
    }
    for y in 0..GRID {
        for x in 0..GRID {
            let i = y * n + x;
            idx.extend_from_slice(&[i, i + 1, i + n, i + 1, i + n + 1, i + n]);
        }
    }
    let edges: [Vec<u32>; 4] = [
        (0..n).collect(),
        (0..n).map(|x| GRID * n + x).collect(),
        (0..n).map(|y| y * n).collect(),
        (0..n).map(|y| y * n + GRID).collect(),
    ];
    for e in edges {
        let base = v.len() as u32;
        for &i in &e {
            let p = v[i as usize];
            v.push([p[0], p[1], 1.0]);
        }
        for k in 0..(e.len() as u32 - 1) {
            let (a, b) = (e[k as usize], e[k as usize + 1]);
            let (sa, sb) = (base + k, base + k + 1);
            idx.extend_from_slice(&[a, b, sa, sa, b, sb]);
        }
    }
    (v, idx)
}

impl Renderer {
    pub fn new(adapter: &wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, surface: wgpu::Surface<'static>, width: u32, height: u32) -> Self {
        let info = adapter.get_info();
        let backend = format!("{:?} ({})", info.backend, info.name);
        let caps = surface.get_capabilities(adapter);
        let format = caps.formats.iter().copied().find(|f| !f.has_srgb_suffix()).unwrap_or(caps.formats[0]);
        let mut config = surface.get_default_config(adapter, width.max(1), height.max(1)).expect("surface config");
        config.format = format;
        config.present_mode = wgpu::PresentMode::Fifo;
        config.alpha_mode = wgpu::CompositeAlphaMode::Opaque;
        surface.configure(&device, &config);
        let depth = Self::make_depth(&device, &config);

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let style_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("style"),
            size: std::mem::size_of::<StyleTable>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_all = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis_all,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("globals"), entries: &[uniform(0), uniform(1)] });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: style_buf.as_entire_binding() },
            ],
        });

        // Resident tile slots
        let dem_tex = array_texture(&device, "dem", DEM_N as u32, DEM_SLOTS, wgpu::TextureFormat::R32Float, wgpu::TextureUsages::empty());
        let nrm_tex = array_texture(&device, "normals", DEM_N as u32, DEM_SLOTS, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::empty());
        let img_tex = array_texture(&device, "imagery", IMG_SIZE, IMG_SLOTS, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let d2a = wgpu::TextureViewDimension::D2Array;
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain"),
            entries: &[
                tex_entry(0, vis_all, false, d2a),
                tex_entry(1, wgpu::ShaderStages::FRAGMENT, true, d2a),
                tex_entry(2, wgpu::ShaderStages::FRAGMENT, true, d2a),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let terrain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain"),
            layout: &terrain_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&array_view(&dem_tex)) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&array_view(&nrm_tex)) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&array_view(&img_tex)) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        // Label atlas
        let atlas_size = (1024u32, 1024u32);
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d { width: atlas_size.0, height: atlas_size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atlas"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atlas"),
            layout: &atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&atlas.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        // Pipelines
        let target = |blend: Option<wgpu::BlendState>| [Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })];
        let layout = |bgls: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: bgls, immediate_size: 0 })
        };
        let prim = |topology| wgpu::PrimitiveState { topology, cull_mode: None, ..Default::default() };

        let sky_sh = shader(&device, "sky", include_str!("shaders/sky.wgsl"));
        let sky_layout = layout(&[Some(&globals_bgl)]);
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState { module: &sky_sh, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: prim(wgpu::PrimitiveTopology::TriangleList),
            depth_stencil: depth_state(false, wgpu::CompareFunction::Always),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &sky_sh, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target(None) }),
            multiview_mask: None,
            cache: None,
        });

        let terrain_sh = shader(&device, "terrain", include_str!("shaders/terrain.wgsl"));
        let terrain_layout = layout(&[Some(&globals_bgl), Some(&terrain_bgl)]);
        let grid_attrs = wgpu::vertex_attr_array![0 => Float32x3];
        let node_attrs = wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4];
        let terrain_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain"),
            layout: Some(&terrain_layout),
            vertex: wgpu::VertexState {
                module: &terrain_sh,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &grid_attrs }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<NodeInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &node_attrs,
                    }),
                ],
            },
            primitive: prim(wgpu::PrimitiveTopology::TriangleList),
            depth_stencil: depth_state(true, wgpu::CompareFunction::Greater),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &terrain_sh, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target(None) }),
            multiview_mask: None,
            cache: None,
        });

        let premul = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let line_sh = shader(&device, "lines", include_str!("shaders/lines.wgsl"));
        let seg_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Uint32];
        let line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &line_sh,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Segment>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &seg_attrs,
                })],
            },
            primitive: prim(wgpu::PrimitiveTopology::TriangleList),
            depth_stencil: depth_state(false, wgpu::CompareFunction::GreaterEqual),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &line_sh, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target(premul) }),
            multiview_mask: None,
            cache: None,
        });

        let label_sh = shader(&device, "labels", include_str!("shaders/labels.wgsl"));
        let label_layout = layout(&[Some(&globals_bgl), Some(&atlas_bgl)]);
        let glyph_attrs = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4, 3 => Unorm8x4];
        let label_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("labels"),
            layout: Some(&label_layout),
            vertex: wgpu::VertexState {
                module: &label_sh,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GlyphVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &glyph_attrs,
                })],
            },
            primitive: prim(wgpu::PrimitiveTopology::TriangleList),
            depth_stencil: depth_state(false, wgpu::CompareFunction::Always),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &label_sh, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target(premul) }),
            multiview_mask: None,
            cache: None,
        });

        let (gv, gi) = grid_mesh();
        let grid_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grid vb"), contents: bytemuck::cast_slice(&gv), usage: wgpu::BufferUsages::VERTEX });
        let grid_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grid ib"), contents: bytemuck::cast_slice(&gi), usage: wgpu::BufferUsages::INDEX });
        let node_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nodes"),
            size: (MAX_NODES * std::mem::size_of::<NodeInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let glyph_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glyphs"),
            size: (MAX_GLYPHS * 6 * std::mem::size_of::<GlyphVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            surface,
            config,
            backend,
            depth,
            globals_buf,
            style_buf,
            globals_bg,
            terrain_bg,
            sky_pipe,
            terrain_pipe,
            line_pipe,
            label_pipe,
            grid_vb,
            grid_ib,
            grid_indices: gi.len() as u32,
            node_buf,
            glyph_buf,
            glyph_count: 0,
            atlas,
            atlas_bg,
            atlas_size,
            dem_tex,
            nrm_tex,
            img_tex,
        }
    }

    fn make_depth(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth"),
                size: wgpu::Extent3d { width: config.width, height: config.height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 || (w == self.config.width && h == self.config.height) {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        self.depth = Self::make_depth(&self.device, &self.config);
    }

    pub fn set_style(&self, s: &StyleTable) {
        self.queue.write_buffer(&self.style_buf, 0, bytemuck::bytes_of(s));
    }

    /// Upload heights + derived normals into a DEM slot.
    pub fn upload_dem(&self, slot: u32, heights: &[f32], texel_m: f32) {
        let n = DEM_N;
        let layer = |tex: &wgpu::Texture, data: &[u8], bpp: u32| {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: slot }, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n as u32 * bpp), rows_per_image: Some(n as u32) },
                wgpu::Extent3d { width: n as u32, height: n as u32, depth_or_array_layers: 1 },
            );
        };
        layer(&self.dem_tex, bytemuck::cast_slice(heights), 4);
        // normals baked on load: one filtered sample per fragment instead of 16 loads
        let mut nrm = vec![0u8; n * n * 4];
        let h = |x: usize, y: usize| heights[y.min(n - 1) * n + x.min(n - 1)];
        for y in 0..n {
            for x in 0..n {
                let (xl, xr) = (x.saturating_sub(1), (x + 1).min(n - 1));
                let (yu, yd) = (y.saturating_sub(1), (y + 1).min(n - 1));
                let dzdx = (h(xr, y) - h(xl, y)) / ((xr - xl) as f32 * texel_m);
                // rows run southwards; local y runs north
                let dzdy = (h(x, yu) - h(x, yd)) / ((yd - yu) as f32 * texel_m);
                let v = glam::Vec3::new(-dzdx, -dzdy, 1.0).normalize();
                let o = (y * n + x) * 4;
                nrm[o] = ((v.x * 0.5 + 0.5) * 255.0).round() as u8;
                nrm[o + 1] = ((v.y * 0.5 + 0.5) * 255.0).round() as u8;
                nrm[o + 2] = (v.z * 255.0).round() as u8;
                nrm[o + 3] = 255;
            }
        }
        layer(&self.nrm_tex, &nrm, 4);
    }

    pub fn upload_imagery_rgba(&self, slot: u32, rgba: &[u8], w: u32, h: u32) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.img_tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: slot }, aspect: wgpu::TextureAspect::All },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w.min(IMG_SIZE), height: h.min(IMG_SIZE), depth_or_array_layers: 1 },
        );
    }

    /// Browser-decoded image straight into the texture array (no wasm decode).
    #[cfg(target_arch = "wasm32")]
    pub fn upload_imagery_bitmap(&self, slot: u32, bitmap: web_sys::ImageBitmap) {
        let (w, h) = (bitmap.width().min(IMG_SIZE), bitmap.height().min(IMG_SIZE));
        self.queue.copy_external_image_to_texture(
            &wgpu::CopyExternalImageSourceInfo { source: wgpu::ExternalImageSource::ImageBitmap(bitmap), origin: wgpu::Origin2d::ZERO, flip_y: false },
            wgpu::CopyExternalImageDestInfo {
                texture: &self.img_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: slot },
                aspect: wgpu::TextureAspect::All,
                color_space: wgpu::PredefinedColorSpace::Srgb,
                premultiplied_alpha: false,
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    pub fn upload_atlas(&self, data: &[u8]) {
        let (w, h) = self.atlas_size;
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.atlas, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    pub fn set_glyphs(&mut self, verts: &[GlyphVertex]) {
        let n = verts.len().min(MAX_GLYPHS * 6);
        if n > 0 {
            self.queue.write_buffer(&self.glyph_buf, 0, bytemuck::cast_slice(&verts[..n]));
        }
        self.glyph_count = n as u32;
    }

    pub fn create_line_mesh(&self, segs: &[Segment]) -> Option<LineMesh> {
        if segs.is_empty() {
            return None;
        }
        // create + write (not mapped_at_creation): some implementations cap mapped buffer size
        let bytes: &[u8] = bytemuck::cast_slice(segs);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segments"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes);
        Some(LineMesh { buf, count: segs.len() as u32 })
    }

    fn upload_frame(&self, globals: &Globals, nodes: &[NodeInstance]) -> usize {
        self.queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(globals));
        let n = nodes.len().min(MAX_NODES);
        if n > 0 {
            self.queue.write_buffer(&self.node_buf, 0, bytemuck::cast_slice(&nodes[..n]));
        }
        n
    }

    fn encode(&self, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, depth: &wgpu::TextureView, fog: [f32; 4], n_nodes: usize, lines: &[&LineMesh]) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: fog[0] as f64, g: fog[1] as f64, b: fog[2] as f64, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.globals_bg, &[]);
        pass.set_pipeline(&self.sky_pipe);
        pass.draw(0..3, 0..1);
        if n_nodes > 0 {
            pass.set_pipeline(&self.terrain_pipe);
            pass.set_bind_group(1, &self.terrain_bg, &[]);
            pass.set_vertex_buffer(0, self.grid_vb.slice(..));
            pass.set_vertex_buffer(1, self.node_buf.slice(..));
            pass.set_index_buffer(self.grid_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.grid_indices, 0, 0..n_nodes as u32);
        }
        pass.set_pipeline(&self.line_pipe);
        for m in lines {
            pass.set_vertex_buffer(0, m.buf.slice(..));
            pass.draw(0..6, 0..m.count);
        }
        if self.glyph_count > 0 {
            pass.set_pipeline(&self.label_pipe);
            pass.set_bind_group(1, &self.atlas_bg, &[]);
            pass.set_vertex_buffer(0, self.glyph_buf.slice(..));
            pass.draw(0..self.glyph_count, 0..1);
        }
    }

    pub fn render(&mut self, globals: &Globals, nodes: &[NodeInstance], lines: &[&LineMesh]) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Err("surface lost; reconfigured".into());
            }
            other => return Err(format!("surface: {:?}", std::mem::discriminant(&other))),
        };
        let n = self.upload_frame(globals, nodes);
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, &view, &self.depth, globals.fog, n, lines);
        self.queue.submit([enc.finish()]);
        self.queue.present(frame);
        Ok(())
    }

    /// Render the current frame offscreen and copy it into a mappable buffer
    /// (screenshots, golden-image tests across backends).
    pub fn capture(&mut self, globals: &Globals, nodes: &[NodeInstance], lines: &[&LineMesh]) -> Capture {
        let (w, h) = (self.config.width, self.config.height);
        let format = self.config.format;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bpr = (w * 4).div_ceil(256) * 256;
        let band_rows = (512 * 1024 / bpr).max(1);
        let n = self.upload_frame(globals, nodes);
        let view = tex.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, &view, &self.depth, globals.fog, n, lines);
        let mut bands = Vec::new();
        let mut y = 0;
        while y < h {
            let rows = band_rows.min(h - y);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("capture"),
                size: (bpr * rows) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(rows) } },
                wgpu::Extent3d { width: w, height: rows, depth_or_array_layers: 1 },
            );
            bands.push((buffer, rows));
            y += rows;
        }
        self.queue.submit([enc.finish()]);
        let bgra = matches!(format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        Capture { bands, width: w, height: h, bytes_per_row: bpr, bgra }
    }
}
