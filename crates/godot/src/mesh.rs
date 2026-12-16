//! Build one Godot `ArrayMesh` surface from a neutral
//! [`osso_3d::surface::Surface`]: stream presence and index width are the only
//! choices, so callers keep their format policies and pass plain streams.

use godot::{
    classes::{ArrayMesh, mesh},
    prelude::*,
};
use osso_3d::surface::Surface;

/// Packed vertex/UV arrays of a surface, shared by callers that bind extra
/// custom streams onto the same arrays.
pub fn packed_arrays(surface: &Surface) -> VarArray {
    let mut arrays = VarArray::new();
    arrays.resize(mesh::ArrayType::MAX.ord() as usize, &Variant::nil());
    let positions: Vec<Vector3> = surface
        .positions
        .iter()
        .map(|value| Vector3::from_array(value.to_array()))
        .collect();
    arrays.set(
        mesh::ArrayType::VERTEX.ord() as usize,
        &PackedVector3Array::from(positions.as_slice()).to_variant(),
    );
    let normals: Vec<Vector3> = surface
        .normals
        .iter()
        .map(|value| Vector3::from_array(value.to_array()))
        .collect();
    arrays.set(
        mesh::ArrayType::NORMAL.ord() as usize,
        &PackedVector3Array::from(normals.as_slice()).to_variant(),
    );
    arrays.set(
        mesh::ArrayType::TEX_UV.ord() as usize,
        &packed_vec2(&surface.uvs).to_variant(),
    );
    if !surface.uv2.is_empty() {
        arrays.set(
            mesh::ArrayType::TEX_UV2.ord() as usize,
            &packed_vec2(&surface.uv2).to_variant(),
        );
    }
    if let Some(colors) = &surface.colors {
        let colors: Vec<Color> = colors
            .iter()
            .map(|color| Color::from_rgba(color[0], color[1], color[2], color[3]))
            .collect();
        arrays.set(
            mesh::ArrayType::COLOR.ord() as usize,
            &PackedColorArray::from(colors.as_slice()).to_variant(),
        );
    }
    if !surface.bones.is_empty() {
        arrays.set(
            mesh::ArrayType::BONES.ord() as usize,
            &PackedInt32Array::from(surface.bones.as_slice()).to_variant(),
        );
    }
    if !surface.weights.is_empty() {
        arrays.set(
            mesh::ArrayType::WEIGHTS.ord() as usize,
            &PackedFloat32Array::from(surface.weights.as_slice()).to_variant(),
        );
    }
    let indices: Vec<i32> = surface.indices.iter().map(|&index| index as i32).collect();
    arrays.set(
        mesh::ArrayType::INDEX.ord() as usize,
        &PackedInt32Array::from(indices.as_slice()).to_variant(),
    );
    arrays
}

fn packed_vec2(values: &[glam::Vec2]) -> PackedVector2Array {
    let values: Vec<Vector2> = values
        .iter()
        .map(|value| Vector2::new(value.x, value.y))
        .collect();
    PackedVector2Array::from(values.as_slice())
}

/// One `ArrayMesh` holding `surface` as its only triangle surface. Counts
/// through `on_build` once per built mesh, so a host's rebuild accounting
/// stays at its own call sites.
pub fn build_mesh(surface: &Surface, on_build: impl FnOnce()) -> Gd<ArrayMesh> {
    on_build();
    let mut mesh = ArrayMesh::new_gd();
    mesh.add_surface_from_arrays(mesh::PrimitiveType::TRIANGLES, &packed_arrays(surface));
    mesh
}
