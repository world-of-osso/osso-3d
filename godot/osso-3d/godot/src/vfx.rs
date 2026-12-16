//! Godot submission for particle and ribbon VFX: pooled MultiMesh buffers,
//! per-batch mesh instances, and one dynamic triangle strip. Callers supply
//! materials, names and packed CPU data; this module owns Godot resources only.

use godot::{
    classes::{
        ArrayMesh, Mesh, MeshInstance3D, MultiMesh, MultiMeshInstance3D, Node3D, ShaderMaterial,
        geometry_instance_3d::ShadowCastingSetting,
        mesh::{ArrayFormat, ArrayType, PrimitiveType},
        multi_mesh::TransformFormat,
    },
    prelude::*,
};
use osso_3d::vfx::{
    INSTANCE_FLOATS, InstanceBuffer, StripVertex, pack_attributes, pack_positions, pad_to_capacity,
    padded_capacity, strip_bounds,
};

fn vector(v: glam::Vec3) -> Vector3 {
    Vector3::from_array(v.to_array())
}

/// A pooled meshless `MultiMesh`: the instances are input to a host effect,
/// never drawn by Godot. Accounting lives in [`InstanceBuffer`].
pub struct InstancePool {
    node: Gd<MultiMeshInstance3D>,
    material: Gd<ShaderMaterial>,
    multimesh: Gd<MultiMesh>,
    buffer: InstanceBuffer,
    cap: usize,
}

impl InstancePool {
    pub fn new(name: &str, material: &Gd<ShaderMaterial>, cap: usize) -> Self {
        let mut multimesh = MultiMesh::new_gd();
        multimesh.set_transform_format(TransformFormat::TRANSFORM_3D);
        multimesh.set_use_colors(true);
        multimesh.set_use_custom_data(true);
        let mut node = MultiMeshInstance3D::new_alloc();
        node.set_name(name);
        node.set_multimesh(&multimesh);
        node.set_material_override(material);
        node.set_cast_shadows_setting(ShadowCastingSetting::OFF);
        node.set_as_top_level(true);
        Self {
            node,
            material: material.clone(),
            multimesh,
            buffer: InstanceBuffer::new(),
            cap,
        }
    }

    pub fn node(&self) -> &Gd<MultiMeshInstance3D> {
        &self.node
    }

    pub fn material(&self) -> &Gd<ShaderMaterial> {
        &self.material
    }

    pub fn reserve(&mut self, capacity: usize) {
        self.buffer.reserve(capacity, self.cap);
    }

    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    pub fn count(&self) -> usize {
        self.buffer.count()
    }

    /// Instances drawn last frame.
    pub fn drawn(&self) -> usize {
        self.buffer.uploaded()
    }

    pub fn buffer(&self) -> &[f32] {
        &self.buffer.buffer()
    }

    /// Appends already-packed instances until the pool is full.
    pub fn push_packed(
        &mut self,
        packed: impl IntoIterator<Item = [f32; INSTANCE_FLOATS]>,
    ) -> usize {
        self.buffer.push_packed(packed)
    }

    pub fn begin_frame(&mut self) {
        self.buffer.begin_frame();
    }

    /// Uploads this frame's instances; an empty pool that was empty is left
    /// alone. `publish` receives the packed buffer and drawn count.
    pub fn end_frame(
        &mut self,
        mut publish: impl FnMut(&Gd<MultiMeshInstance3D>, &Gd<ShaderMaterial>, &[f32], usize),
    ) {
        if self.buffer.is_idle() {
            return;
        }
        let count = self.buffer.count();
        let allocation = self.buffer.allocation_for(count);
        if let Some(allocation) = allocation {
            self.multimesh.set_instance_count(allocation as i32);
        }
        self.multimesh.set_visible_instance_count(count as i32);
        self.buffer.finish_frame(allocation, count);
        publish(&self.node, &self.material, self.buffer.buffer(), count);
    }
}

/// One `MultiMeshInstance3D` per `(mesh, material)` batch, driven by caller
/// transforms and colours. Freed on drop.
pub struct MeshBatches {
    nodes: Vec<Gd<MultiMeshInstance3D>>,
}

impl MeshBatches {
    pub fn new(
        batches: &[(Gd<Mesh>, Gd<ShaderMaterial>)],
        name: &str,
        parent: &mut Gd<Node3D>,
    ) -> Self {
        let nodes = batches
            .iter()
            .map(|(mesh, material)| {
                let mut multimesh = MultiMesh::new_gd();
                multimesh.set_transform_format(TransformFormat::TRANSFORM_3D);
                multimesh.set_use_colors(true);
                multimesh.set_mesh(mesh);
                let mut node = MultiMeshInstance3D::new_alloc();
                node.set_name(name);
                node.set_as_top_level(true);
                node.set_multimesh(&multimesh);
                node.set_material_override(material);
                parent.add_child(&node);
                node
            })
            .collect();
        Self { nodes }
    }

    /// Sets each batch's instances from `transforms` and `colors` (RGBA, with
    /// alpha already faded by the caller). Returns the instance count.
    pub fn draw(&mut self, transforms: &[glam::Affine3A], colors: &[glam::Vec4]) -> usize {
        for node in &mut self.nodes {
            let mut mesh = node.get_multimesh().expect("mesh batch multimesh");
            mesh.set_instance_count(transforms.len() as i32);
            for (index, transform) in transforms.iter().enumerate() {
                let matrix = transform.matrix3;
                let translation = transform.translation;
                mesh.set_instance_transform(
                    index as i32,
                    Transform3D::new(
                        Basis::from_cols(
                            vector(matrix.x_axis),
                            vector(matrix.y_axis),
                            vector(matrix.z_axis),
                        ),
                        vector(translation),
                    ),
                );
                let color = colors[index];
                mesh.set_instance_color(
                    index as i32,
                    Color::from_rgba(color.x, color.y, color.z, color.w),
                );
            }
            mesh.set_visible_instance_count(transforms.len() as i32);
        }
        transforms.len()
    }
}

impl Drop for MeshBatches {
    fn drop(&mut self) {
        for node in self.nodes.drain(..) {
            if node.is_instance_valid() {
                node.free();
            }
        }
    }
}

/// One dynamic triangle strip on a shared `ArrayMesh`, grown only when its
/// triangle capacity is exhausted; otherwise updated in place.
pub struct DynamicStrip {
    meshes: Vec<Gd<MeshInstance3D>>,
    geometry: Gd<ArrayMesh>,
    capacity: usize,
    visible: bool,
}

impl DynamicStrip {
    /// Creates one top-level mesh instance per material, all sharing
    /// `geometry`, hidden until the first non-empty draw.
    pub fn new(
        parent: &Gd<Node3D>,
        geometry: Gd<ArrayMesh>,
        materials: &[Gd<ShaderMaterial>],
        name: &str,
    ) -> Self {
        let meshes = materials
            .iter()
            .map(|material| {
                let mut mesh = MeshInstance3D::new_alloc();
                mesh.set_name(name);
                mesh.set_mesh(&geometry);
                mesh.set_material_override(material);
                mesh.set_cast_shadows_setting(ShadowCastingSetting::OFF);
                parent.clone().add_child(&mesh);
                mesh.set_as_top_level(true);
                mesh.set_global_transform(Transform3D::IDENTITY);
                mesh.set_visible(false);
                mesh
            })
            .collect();
        Self {
            meshes,
            geometry,
            capacity: 0,
            visible: false,
        }
    }

    pub fn geometry(&self) -> &Gd<ArrayMesh> {
        &self.geometry
    }

    pub fn set_visible_only(&mut self, visible: bool) {
        if self.visible != visible {
            for mesh in &mut self.meshes {
                mesh.set_visible(visible);
            }
            self.visible = visible;
        }
    }

    /// Draws `vertices` (hidden when empty) and updates the strip's bounds.
    pub fn draw(&mut self, vertices: &[StripVertex]) {
        let has_geometry = !vertices.is_empty();
        if has_geometry {
            self.upload(vertices);
        }
        self.set_visible_only(has_geometry);
    }

    fn upload(&mut self, vertices: &[StripVertex]) {
        if vertices.is_empty() {
            return;
        }
        if vertices.len() > self.capacity {
            self.capacity = padded_capacity(vertices.len());
            let padded = pad_to_capacity(vertices, self.capacity);
            self.upload_padded(&padded);
        } else {
            let padded = pad_to_capacity(vertices, self.capacity);
            let positions = pack_positions(&padded);
            let attributes = pack_attributes(&padded);
            self.geometry.surface_update_vertex_region(
                0,
                0,
                &PackedByteArray::from(&positions[..]),
            );
            self.geometry.surface_update_attribute_region(
                0,
                0,
                &PackedByteArray::from(&attributes[..]),
            );
        }
        let bounds = strip_bounds(vertices);
        self.geometry.set_custom_aabb(Aabb::new(
            vector(bounds.min),
            vector(bounds.max - bounds.min),
        ));
    }

    fn upload_padded(&mut self, vertices: &[StripVertex]) {
        self.geometry.clear_surfaces();
        if vertices.is_empty() {
            return;
        }
        let positions: PackedVector3Array = vertices
            .iter()
            .map(|vertex| vector(vertex.position))
            .collect();
        let uvs: PackedVector2Array = vertices
            .iter()
            .map(|vertex| Vector2::from_array(vertex.uv.to_array()))
            .collect();
        let colors: PackedColorArray = vertices
            .iter()
            .map(|vertex| {
                Color::from_rgba(
                    vertex.color.x,
                    vertex.color.y,
                    vertex.color.z,
                    vertex.color.w,
                )
            })
            .collect();
        let mut arrays = VarArray::new();
        arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
        arrays.set(ArrayType::VERTEX.ord() as usize, &positions.to_variant());
        arrays.set(ArrayType::TEX_UV.ord() as usize, &uvs.to_variant());
        arrays.set(ArrayType::COLOR.ord() as usize, &colors.to_variant());
        self.geometry
            .add_surface_from_arrays_ex(PrimitiveType::TRIANGLES, &arrays)
            .flags(ArrayFormat::FLAG_USE_DYNAMIC_UPDATE)
            .done();
    }
}

/// Tracks a texture's RD handle, refreshed at most once per change signal.
/// The closure receives the lookup count to bump.
pub struct RdTexture {
    texture: Gd<godot::classes::Texture2D>,
    changed: Callable,
    dirty: std::rc::Rc<std::cell::Cell<bool>>,
    rd_texture: Rid,
}

impl RdTexture {
    pub fn new(mut texture: Gd<godot::classes::Texture2D>) -> Result<Self, String> {
        let dirty = std::rc::Rc::new(std::cell::Cell::new(true));
        let notified = std::rc::Rc::clone(&dirty);
        let changed = Callable::from_fn("rd_texture_changed", move |_| notified.set(true));
        let result = texture.connect("changed", &changed);
        if result != godot::global::Error::OK {
            return Err(format!("Cannot watch texture changes: {result:?}"));
        }
        Ok(Self {
            texture,
            changed,
            dirty,
            rd_texture: Rid::Invalid,
        })
    }

    /// Returns the RD handle, refreshing it (and counting via `on_lookup`)
    /// after a change.
    pub fn rd_texture(&mut self, mut on_lookup: impl FnMut()) -> Rid {
        if self.dirty.replace(false) {
            on_lookup();
            self.rd_texture = godot::classes::RenderingServer::singleton()
                .texture_get_rd_texture(self.texture.get_rid());
        }
        self.rd_texture
    }
}

impl Drop for RdTexture {
    fn drop(&mut self) {
        if self.texture.is_instance_valid() && self.texture.is_connected("changed", &self.changed) {
            self.texture.disconnect("changed", &self.changed);
        }
    }
}
