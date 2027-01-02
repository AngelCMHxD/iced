use crate::core::alignment;
use crate::core::text::{Alignment, Paragraph as _};
use crate::core::{Point, Rectangle, Size, Transformation};
use crate::graphics::cache;
use crate::graphics::color;
use crate::graphics::text::cache::{self as text_cache, Cache as BufferCache};
use crate::graphics::text::{Editor, Paragraph, font_system, to_color};

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;
use std::collections::hash_map;
use std::mem;
use std::sync::atomic::{self, AtomicU64};
use std::sync::{self, Arc, RwLock};

pub use crate::graphics::Text;

const BLIT_SHADER: &str = r#"
struct VertexInput {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0)
var tex: texture_2d<f32>;

@group(0) @binding(1)
var samp: sampler;

@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(v.pos, 0.0, 1.0);
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BlitVertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

const COLOR_MODE: cryoglyph::ColorMode = if color::GAMMA_CORRECTION {
    cryoglyph::ColorMode::Accurate
} else {
    cryoglyph::ColorMode::Web
};

pub type Batch = Vec<Item>;

#[derive(Debug)]
pub enum Item {
    Group {
        transformation: Transformation,
        text: Vec<Text>,
    },
    Cached {
        transformation: Transformation,
        cache: Cache,
    },
}

#[derive(Debug, Clone)]
pub struct Cache {
    id: Id,
    group: cache::Group,
    text: Arc<[Text]>,
    version: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u64);

impl Cache {
    pub fn new(group: cache::Group, text: Vec<Text>) -> Option<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        if text.is_empty() {
            return None;
        }

        Some(Self {
            id: Id(NEXT_ID.fetch_add(1, atomic::Ordering::Relaxed)),
            group,
            text: Arc::from(text),
            version: 0,
        })
    }

    pub fn update(&mut self, text: Vec<Text>) {
        if self.text.is_empty() && text.is_empty() {
            return;
        }

        self.text = Arc::from(text);
        self.version += 1;
    }
}

struct Upload {
    renderer: cryoglyph::TextRenderer,
    buffer_cache: BufferCache,
    transformation: Transformation,
    version: usize,
    group_version: usize,
    text: sync::Weak<[Text]>,
    _atlas: sync::Weak<()>,
}

#[derive(Default)]
pub struct Storage {
    groups: FxHashMap<cache::Group, Group>,
    uploads: FxHashMap<Id, Upload>,
}

struct Group {
    atlas: cryoglyph::TextAtlas,
    version: usize,
    should_trim: bool,
    handle: Arc<()>, // Keeps track of active uploads
}

impl Storage {
    fn get(&self, cache: &Cache) -> Option<(&cryoglyph::TextAtlas, &Upload)> {
        if cache.text.is_empty() {
            return None;
        }

        self.groups
            .get(&cache.group)
            .map(|group| &group.atlas)
            .zip(self.uploads.get(&cache.id))
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: &cryoglyph::Viewport,
        encoder: &mut wgpu::CommandEncoder,
        format: wgpu::TextureFormat,
        state: &cryoglyph::Cache,
        swash_cache: &mut cryoglyph::SwashCache,
        cache: &Cache,
        new_transformation: Transformation,
        bounds: Rectangle,
    ) {
        let group_count = self.groups.len();

        let group = self.groups.entry(cache.group).or_insert_with(|| {
            log::debug!(
                "New text atlas: {:?} (total: {})",
                cache.group,
                group_count + 1
            );

            Group {
                atlas: cryoglyph::TextAtlas::with_color_mode(
                    device, queue, state, format, COLOR_MODE,
                ),
                version: 0,
                should_trim: false,
                handle: Arc::new(()),
            }
        });

        match self.uploads.entry(cache.id) {
            hash_map::Entry::Occupied(entry) => {
                let upload = entry.into_mut();

                if upload.version != cache.version
                    || upload.group_version != group.version
                    || upload.transformation != new_transformation
                {
                    if !cache.text.is_empty() {
                        let _ = prepare(
                            device,
                            queue,
                            viewport,
                            encoder,
                            &mut upload.renderer,
                            &mut group.atlas,
                            &mut upload.buffer_cache,
                            swash_cache,
                            &cache.text,
                            bounds,
                            new_transformation,
                        );
                    }

                    // Only trim if glyphs have changed
                    group.should_trim =
                        group.should_trim || upload.version != cache.version;

                    upload.text = Arc::downgrade(&cache.text);
                    upload.version = cache.version;
                    upload.group_version = group.version;
                    upload.transformation = new_transformation;

                    upload.buffer_cache.trim();
                }
            }
            hash_map::Entry::Vacant(entry) => {
                let mut renderer = cryoglyph::TextRenderer::new(
                    &mut group.atlas,
                    device,
                    wgpu::MultisampleState::default(),
                    None,
                );

                let mut buffer_cache = BufferCache::new();

                if !cache.text.is_empty() {
                    let _ = prepare(
                        device,
                        queue,
                        viewport,
                        encoder,
                        &mut renderer,
                        &mut group.atlas,
                        &mut buffer_cache,
                        swash_cache,
                        &cache.text,
                        bounds,
                        new_transformation,
                    );
                }

                let _ = entry.insert(Upload {
                    renderer,
                    buffer_cache,
                    transformation: new_transformation,
                    version: 0,
                    group_version: group.version,
                    text: Arc::downgrade(&cache.text),
                    _atlas: Arc::downgrade(&group.handle),
                });

                group.should_trim = cache.group.is_singleton();

                log::debug!(
                    "New text upload: {} (total: {})",
                    cache.id.0,
                    self.uploads.len()
                );
            }
        }
    }

    pub fn trim(&mut self) {
        self.uploads
            .retain(|_id, upload| upload.text.strong_count() > 0);

        self.groups.retain(|id, group| {
            let active_uploads = Arc::weak_count(&group.handle);

            if active_uploads == 0 {
                log::debug!("Dropping text atlas: {id:?}");

                return false;
            }

            if group.should_trim {
                log::trace!("Trimming text atlas: {id:?}");

                group.atlas.trim();
                group.should_trim = false;

                // We only need to worry about glyph fighting
                // when the atlas may be shared by multiple
                // uploads.
                if !id.is_singleton() {
                    log::debug!(
                        "Invalidating text atlas: {id:?} \
                        (uploads: {active_uploads})"
                    );

                    group.version += 1;
                }
            }

            true
        });
    }
}

pub struct Viewport(cryoglyph::Viewport);

impl Viewport {
    pub fn update(&mut self, queue: &wgpu::Queue, resolution: Size<u32>) {
        self.0.update(
            queue,
            cryoglyph::Resolution {
                width: resolution.width,
                height: resolution.height,
            },
        );
    }
}

#[derive(Clone)]
pub struct Pipeline {
    format: wgpu::TextureFormat,
    cache: cryoglyph::Cache,
    atlas: Arc<RwLock<cryoglyph::TextAtlas>>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
}

impl Pipeline {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let cache = cryoglyph::Cache::new(device);
        let atlas = cryoglyph::TextAtlas::with_color_mode(
            device, queue, &cache, format, COLOR_MODE,
        );

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iced_wgpu scaled text sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iced_wgpu scaled text bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float {
                                filterable: true,
                            },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(
                            wgpu::SamplerBindingType::Filtering,
                        ),
                        count: None,
                    },
                ],
            });

        let blit_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iced_wgpu scaled text blit shader"),
                source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
            });

        let blit_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iced_wgpu scaled text pipeline layout"),
                bind_group_layouts: &[&blit_bind_group_layout],
                immediate_size: 0,
            });

        let blit_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iced_wgpu scaled text blit pipeline"),
                layout: Some(&blit_layout),
                vertex: wgpu::VertexState {
                    module: &blit_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: mem::size_of::<BlitVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: mem::size_of::<[f32; 2]>() as u64,
                                shader_location: 1,
                            },
                        ],
                    }],
                    compilation_options:
                        wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &blit_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options:
                        wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        Pipeline {
            format,
            cache,
            atlas: Arc::new(RwLock::new(atlas)),
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
        }
    }

    pub fn create_viewport(&self, device: &wgpu::Device) -> Viewport {
        Viewport(cryoglyph::Viewport::new(device, &self.cache))
    }

    pub fn trim(&self) {
        self.atlas.write().expect("Write text atlas").trim();
    }
}

enum PreparedGroup {
    Direct(usize),
    Blit(usize),
    Empty,
}

struct ScratchLayer {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    viewport: cryoglyph::Viewport,
    tex_size: Size<u32>,
    vertex_buffer: wgpu::Buffer,
    idle_frames: u32,
}

impl ScratchLayer {
    fn new(
        device: &wgpu::Device,
        pipeline: &Pipeline,
        width: u32,
        height: u32,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_wgpu scaled text scratch"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: pipeline.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_wgpu scaled text bind group"),
            layout: &pipeline.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(
                        &pipeline.blit_sampler,
                    ),
                },
            ],
        });
        let viewport = cryoglyph::Viewport::new(device, &pipeline.cache);
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_wgpu scaled text quad vertices"),
            size: (mem::size_of::<BlitVertex>() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            _texture: texture,
            view,
            bind_group,
            viewport,
            tex_size: Size::new(width, height),
            vertex_buffer,
            idle_frames: 0,
        }
    }

    fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        pipeline: &Pipeline,
        req_w: u32,
        req_h: u32,
    ) {
        if self.tex_size.width >= req_w && self.tex_size.height >= req_h {
            self.idle_frames = 0;
            return;
        }
        let max_dim = device.limits().max_texture_dimension_2d.max(256);
        let new_w = req_w.next_multiple_of(128).clamp(128, max_dim);
        let new_h = req_h.next_multiple_of(128).clamp(128, max_dim);
        *self = Self::new(device, pipeline, new_w, new_h);
    }
}

pub struct State {
    renderers: Vec<cryoglyph::TextRenderer>,
    prepare_layer: usize,
    prepared_groups: Vec<PreparedGroup>,
    scratch_layers: Vec<ScratchLayer>,
    scratch_used: usize,
    swash_cache: cryoglyph::SwashCache,
    cache: BufferCache,
    storage: Storage,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    pub fn new() -> Self {
        Self {
            renderers: Vec::new(),
            prepare_layer: 0,
            prepared_groups: Vec::new(),
            scratch_layers: Vec::new(),
            scratch_used: 0,
            swash_cache: cryoglyph::SwashCache::new(),
            cache: BufferCache::new(),
            storage: Storage::default(),
        }
    }

    pub fn prepare(
        &mut self,
        pipeline: &Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: &Viewport,
        encoder: &mut wgpu::CommandEncoder,
        batch: &Batch,
        layer_bounds: Rectangle,
        layer_transformation: Transformation,
        screen_size: Size<u32>,
    ) {
        let mut atlas = pipeline.atlas.write().expect("Write to text atlas");
        let vp_scale = layer_transformation.scale_factor().max(0.01);

        for item in batch {
            match item {
                Item::Group {
                    transformation,
                    text,
                } => {
                    if self.renderers.len() <= self.prepare_layer {
                        self.renderers.push(cryoglyph::TextRenderer::new(
                            &mut atlas,
                            device,
                            wgpu::MultisampleState::default(),
                            None,
                        ));
                    }

                    let item_scale = transformation.scale_factor();
                    let use_gpu_scale = (item_scale - 1.0).abs() > 0.001
                        && item_scale > 0.01
                        && item_scale <= 2.5
                        && screen_size.width > 0
                        && screen_size.height > 0;

                    if use_gpu_scale {
                        let max_dim =
                            device.limits().max_texture_dimension_2d.min(4096);
                        let unscaled_layer =
                            layer_bounds * transformation.inverse();
                        let Some((ox, oy, sw, sh)) = compute_unscaled_phys_rect(
                            text,
                            unscaled_layer,
                            vp_scale,
                            max_dim,
                        ) else {
                            self.prepared_groups.push(PreparedGroup::Empty);
                            continue;
                        };

                        let renderer_idx = self.prepare_layer;
                        let renderer = &mut self.renderers[renderer_idx];
                        let scratch_idx = self.scratch_used;
                        if self.scratch_layers.len() <= scratch_idx {
                            let init_w = sw.next_multiple_of(128).clamp(128, max_dim);
                            let init_h = sh.next_multiple_of(128).clamp(128, max_dim);
                            self.scratch_layers.push(ScratchLayer::new(
                                device, pipeline, init_w, init_h,
                            ));
                        } else {
                            self.scratch_layers[scratch_idx]
                                .ensure_size(device, pipeline, sw, sh);
                        }
                        let scratch = &mut self.scratch_layers[scratch_idx];
                        scratch.viewport.update(
                            queue,
                            cryoglyph::Resolution {
                                width: scratch.tex_size.width,
                                height: scratch.tex_size.height,
                            },
                        );

                        let scratch_tx = Transformation::translate(
                            -(ox as f32),
                            -(oy as f32),
                        ) * Transformation::scale(vp_scale);
                        let scratch_bounds = Rectangle::new(
                            Point::ORIGIN,
                            Size::new(sw as f32, sh as f32),
                        );

                        let result = prepare(
                            device,
                            queue,
                            &scratch.viewport,
                            encoder,
                            renderer,
                            &mut atlas,
                            &mut self.cache,
                            &mut self.swash_cache,
                            text,
                            scratch_bounds,
                            scratch_tx,
                        );

                        match result {
                            Ok(()) => {
                                {
                                    let mut pass = encoder.begin_render_pass(
                                        &wgpu::RenderPassDescriptor {
                                            label: Some(
                                                "iced_wgpu scaled text scratch pass",
                                            ),
                                            color_attachments: &[Some(
                                                wgpu::RenderPassColorAttachment {
                                                    view: &scratch.view,
                                                    depth_slice: None,
                                                    resolve_target: None,
                                                    ops: wgpu::Operations {
                                                        load: wgpu::LoadOp::Clear(
                                                            wgpu::Color::TRANSPARENT,
                                                        ),
                                                        store:
                                                            wgpu::StoreOp::Store,
                                                    },
                                                },
                                            )],
                                            depth_stencil_attachment: None,
                                            timestamp_writes: None,
                                            occlusion_query_set: None,
                                            multiview_mask: None,
                                        },
                                    );
                                    pass.set_scissor_rect(0, 0, sw, sh);
                                    let _ = renderer.render(
                                        &atlas,
                                        &scratch.viewport,
                                        &mut pass,
                                    );
                                }

                                let final_tx = Transformation::scale(vp_scale)
                                    * *transformation;
                                let lx0 = ox as f32 / vp_scale;
                                let ly0 = oy as f32 / vp_scale;
                                let lx1 = (ox + sw as i32) as f32 / vp_scale;
                                let ly1 = (oy + sh as i32) as f32 / vp_scale;
                                let u1 = sw as f32 / scratch.tex_size.width as f32;
                                let v1 = sh as f32 / scratch.tex_size.height as f32;
                                let sw_f = screen_size.width as f32;
                                let sh_f = screen_size.height as f32;

                                let to_ndc = |lx: f32, ly: f32| -> [f32; 2] {
                                    let p = Point::new(lx, ly) * final_tx;
                                    [
                                        2.0 * p.x / sw_f - 1.0,
                                        1.0 - 2.0 * p.y / sh_f,
                                    ]
                                };

                                let verts = [
                                    BlitVertex {
                                        pos: to_ndc(lx0, ly0),
                                        uv: [0.0, 0.0],
                                    },
                                    BlitVertex {
                                        pos: to_ndc(lx1, ly0),
                                        uv: [u1, 0.0],
                                    },
                                    BlitVertex {
                                        pos: to_ndc(lx0, ly1),
                                        uv: [0.0, v1],
                                    },
                                    BlitVertex {
                                        pos: to_ndc(lx1, ly1),
                                        uv: [u1, v1],
                                    },
                                ];
                                queue.write_buffer(
                                    &scratch.vertex_buffer,
                                    0,
                                    bytemuck::cast_slice(&verts),
                                );

                                self.prepare_layer += 1;
                                self.scratch_used += 1;
                                self.prepared_groups
                                    .push(PreparedGroup::Blit(scratch_idx));
                            }
                            Err(cryoglyph::PrepareError::AtlasFull) => {
                                self.prepared_groups.push(PreparedGroup::Empty);
                            }
                        }
                    } else {
                        let renderer_idx = self.prepare_layer;
                        let renderer = &mut self.renderers[renderer_idx];
                        let result = prepare(
                            device,
                            queue,
                            &viewport.0,
                            encoder,
                            renderer,
                            &mut atlas,
                            &mut self.cache,
                            &mut self.swash_cache,
                            text,
                            layer_bounds * layer_transformation,
                            layer_transformation * *transformation,
                        );

                        match result {
                            Ok(()) => {
                                self.prepare_layer += 1;
                                self.prepared_groups
                                    .push(PreparedGroup::Direct(renderer_idx));
                            }
                            Err(cryoglyph::PrepareError::AtlasFull) => {
                                self.prepared_groups.push(PreparedGroup::Empty);
                            }
                        }
                    }
                }
                Item::Cached {
                    transformation,
                    cache,
                } => {
                    self.storage.prepare(
                        device,
                        queue,
                        &viewport.0,
                        encoder,
                        pipeline.format,
                        &pipeline.cache,
                        &mut self.swash_cache,
                        cache,
                        layer_transformation * *transformation,
                        layer_bounds * layer_transformation,
                    );
                }
            }
        }
    }

    pub fn render<'a>(
        &'a self,
        pipeline: &'a Pipeline,
        viewport: &'a Viewport,
        start: usize,
        batch: &'a Batch,
        bounds: Rectangle<u32>,
        render_pass: &mut wgpu::RenderPass<'a>,
    ) -> usize {
        let atlas = pipeline.atlas.read().expect("Read text atlas");
        let mut layer_count = 0;

        render_pass.set_scissor_rect(
            bounds.x,
            bounds.y,
            bounds.width,
            bounds.height,
        );

        for item in batch {
            match item {
                Item::Group { .. } => {
                    if let Some(prepared) =
                        self.prepared_groups.get(start + layer_count)
                    {
                        match *prepared {
                            PreparedGroup::Direct(r_idx) => {
                                let renderer = &self.renderers[r_idx];
                                renderer
                                    .render(&atlas, &viewport.0, render_pass)
                                    .expect("Render text");
                            }
                            PreparedGroup::Blit(s_idx) => {
                                let scratch = &self.scratch_layers[s_idx];
                                render_pass
                                    .set_pipeline(&pipeline.blit_pipeline);
                                render_pass.set_bind_group(
                                    0,
                                    &scratch.bind_group,
                                    &[],
                                );
                                render_pass.set_vertex_buffer(
                                    0,
                                    scratch.vertex_buffer.slice(..),
                                );
                                render_pass.draw(0..4, 0..1);
                            }
                            PreparedGroup::Empty => {}
                        }
                    }

                    layer_count += 1;
                }
                Item::Cached { cache, .. } => {
                    if let Some((atlas, upload)) = self.storage.get(cache) {
                        upload
                            .renderer
                            .render(atlas, &viewport.0, render_pass)
                            .expect("Render cached text");
                    }
                }
            }
        }

        layer_count
    }

    pub fn trim(&mut self) {
        self.cache.trim();
        self.storage.trim();

        for scratch in self.scratch_layers.iter_mut().skip(self.scratch_used) {
            scratch.idle_frames = scratch.idle_frames.saturating_add(1);
        }
        while self
            .scratch_layers
            .last()
            .is_some_and(|s| s.idle_frames > 120)
        {
            let _ = self.scratch_layers.pop();
        }

        self.prepare_layer = 0;
        self.scratch_used = 0;
        self.prepared_groups.clear();
    }
}

fn compute_unscaled_phys_rect(
    sections: &[Text],
    unscaled_layer_bounds: Rectangle,
    vp_scale: f32,
    max_dim: u32,
) -> Option<(i32, i32, u32, u32)> {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let mut include = |r: Rectangle| {
        if r.width > 0.0
            && r.height > 0.0
            && r.x.is_finite()
            && r.y.is_finite()
            && r.width.is_finite()
            && r.height.is_finite()
        {
            min_x = min_x.min(r.x);
            min_y = min_y.min(r.y);
            max_x = max_x.max(r.x + r.width);
            max_y = max_y.max(r.y + r.height);
        }
    };

    for section in sections {
        match section {
            Text::Paragraph {
                paragraph,
                position,
                clip_bounds,
                transformation,
                ..
            } => {
                if let Some(p) = paragraph.upgrade() {
                    let min_b = p.min_bounds();
                    let (bw, bh) = p.buffer().size();
                    let w = bw.unwrap_or(min_b.width).max(min_b.width);
                    let h = bh.unwrap_or(min_b.height).max(min_b.height);
                    let content =
                        Rectangle::new(*position, Size::new(w, h)) * *transformation;
                    let clip = *clip_bounds * *transformation;
                    if let Some(r) = content.intersection(&clip) {
                        include(r);
                    }
                }
            }
            Text::Editor {
                editor,
                position,
                clip_bounds,
                transformation,
                ..
            } => {
                if let Some(e) = editor.upgrade() {
                    let (bw, bh) = e.buffer().size();
                    let content = Rectangle::new(
                        *position,
                        Size::new(bw.unwrap_or(2048.0), bh.unwrap_or(2048.0)),
                    ) * *transformation;
                    let clip = *clip_bounds * *transformation;
                    if let Some(r) = content.intersection(&clip) {
                        include(r);
                    }
                }
            }
            Text::Cached {
                bounds,
                clip_bounds,
                ..
            } => {
                let w = bounds.width.min(4096.0);
                let h = bounds.height.min(4096.0);
                let approx = Rectangle::new(
                    Point::new(bounds.x - w, bounds.y - h),
                    Size::new(w * 2.0, h * 2.0),
                );
                if let Some(r) = approx.intersection(clip_bounds) {
                    include(r);
                }
            }
            Text::Raw {
                raw,
                transformation,
            } => {
                include(raw.clip_bounds * *transformation);
            }
        }
    }

    if !min_x.is_finite() || !min_y.is_finite() {
        return None;
    }

    // Pad slightly for ascenders, descenders, and color emoji overhang.
    let padded = Rectangle::new(
        Point::new(min_x - 16.0, min_y - 16.0),
        Size::new((max_x - min_x) + 32.0, (max_y - min_y) + 32.0),
    );
    let layer_clip = Rectangle::new(
        Point::new(
            unscaled_layer_bounds.x - 4.0,
            unscaled_layer_bounds.y - 4.0,
        ),
        Size::new(
            unscaled_layer_bounds.width + 8.0,
            unscaled_layer_bounds.height + 8.0,
        ),
    );
    let final_logical = padded.intersection(&layer_clip)?;

    let ox = (final_logical.x * vp_scale).floor() as i32;
    let oy = (final_logical.y * vp_scale).floor() as i32;
    let x1 = ((final_logical.x + final_logical.width) * vp_scale).ceil() as i32;
    let y1 = ((final_logical.y + final_logical.height) * vp_scale).ceil() as i32;
    let sw = (x1 - ox).max(0) as u32;
    let sh = (y1 - oy).max(0) as u32;
    if sw == 0 || sh == 0 || sw > max_dim || sh > max_dim {
        return None;
    }
    Some((ox, oy, sw, sh))
}

fn prepare(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    viewport: &cryoglyph::Viewport,
    encoder: &mut wgpu::CommandEncoder,
    renderer: &mut cryoglyph::TextRenderer,
    atlas: &mut cryoglyph::TextAtlas,
    buffer_cache: &mut BufferCache,
    swash_cache: &mut cryoglyph::SwashCache,
    sections: &[Text],
    layer_bounds: Rectangle,
    layer_transformation: Transformation,
) -> Result<(), cryoglyph::PrepareError> {
    let mut font_system = font_system().write().expect("Write font system");
    let font_system = font_system.raw();

    enum Allocation {
        Paragraph(Paragraph),
        Editor(Editor),
        Cache(text_cache::KeyHash),
        Raw(Arc<cryoglyph::Buffer>),
    }

    let allocations: Vec<_> = sections
        .iter()
        .map(|section| match section {
            Text::Paragraph { paragraph, .. } => {
                paragraph.upgrade().map(Allocation::Paragraph)
            }
            Text::Editor { editor, .. } => {
                editor.upgrade().map(Allocation::Editor)
            }
            Text::Cached {
                content,
                bounds,
                size,
                line_height,
                font,
                shaping,
                align_x,
                ..
            } => {
                let (key, _) = buffer_cache.allocate(
                    font_system,
                    text_cache::Key {
                        content,
                        size: f32::from(*size),
                        line_height: f32::from(*line_height),
                        font: *font,
                        align_x: *align_x,
                        bounds: Size {
                            width: bounds.width,
                            height: bounds.height,
                        },
                        shaping: *shaping,
                    },
                );

                Some(Allocation::Cache(key))
            }
            Text::Raw { raw, .. } => raw.buffer.upgrade().map(Allocation::Raw),
        })
        .collect();

    let text_areas = sections.iter().zip(allocations.iter()).filter_map(
        |(section, allocation)| {
            let (buffer, position, color, clip_bounds, transformation) =
                match section {
                    Text::Paragraph {
                        position,
                        color,
                        clip_bounds,
                        transformation,
                        ..
                    } => {
                        let Some(Allocation::Paragraph(paragraph)) = allocation
                        else {
                            return None;
                        };

                        (
                            paragraph.buffer(),
                            *position,
                            *color,
                            *clip_bounds,
                            *transformation,
                        )
                    }
                    Text::Editor {
                        position,
                        color,
                        clip_bounds,
                        transformation,
                        ..
                    } => {
                        let Some(Allocation::Editor(editor)) = allocation
                        else {
                            return None;
                        };

                        (
                            editor.buffer(),
                            *position,
                            *color,
                            *clip_bounds,
                            *transformation,
                        )
                    }
                    Text::Cached {
                        bounds,
                        align_x,
                        align_y,
                        color,
                        clip_bounds,
                        ..
                    } => {
                        let Some(Allocation::Cache(key)) = allocation else {
                            return None;
                        };

                        let entry =
                            buffer_cache.get(key).expect("Get cached buffer");

                        let mut position = bounds.position();

                        position.x = match align_x {
                            Alignment::Default
                            | Alignment::Left
                            | Alignment::Justified => position.x,
                            Alignment::Center => {
                                position.x - entry.min_bounds.width / 2.0
                            }
                            Alignment::Right => {
                                position.x - entry.min_bounds.width
                            }
                        };

                        position.y = match align_y {
                            alignment::Vertical::Top => position.y,
                            alignment::Vertical::Center => {
                                position.y - entry.min_bounds.height / 2.0
                            }
                            alignment::Vertical::Bottom => {
                                position.y - entry.min_bounds.height
                            }
                        };

                        (
                            &entry.buffer,
                            position,
                            *color,
                            *clip_bounds,
                            Transformation::IDENTITY,
                        )
                    }
                    Text::Raw {
                        raw,
                        transformation,
                    } => {
                        let Some(Allocation::Raw(buffer)) = allocation else {
                            return None;
                        };

                        (
                            buffer.as_ref(),
                            raw.position,
                            raw.color,
                            raw.clip_bounds,
                            *transformation,
                        )
                    }
                };

            let position = position * transformation * layer_transformation;

            let clip_bounds = layer_bounds.intersection(
                &(clip_bounds * transformation * layer_transformation),
            )?;

            Some(cryoglyph::TextArea {
                text: buffer.layout_runs(),
                left: position.x,
                top: position.y,
                scale: transformation.scale_factor()
                    * layer_transformation.scale_factor(),
                bounds: cryoglyph::TextBounds {
                    left: clip_bounds.x.round() as i32,
                    top: clip_bounds.y.round() as i32,
                    right: (clip_bounds.x + clip_bounds.width).round() as i32,
                    bottom: (clip_bounds.y + clip_bounds.height).round() as i32,
                },
                default_color: to_color(color),
            })
        },
    );

    renderer.prepare(
        device,
        queue,
        encoder,
        font_system,
        atlas,
        viewport,
        text_areas,
        swash_cache,
    )
}
