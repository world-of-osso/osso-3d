use godot::{
    builtin::math::ApproxEq,
    classes::{
        BoxShape3D, CapsuleShape3D, CollisionShape3D, ConcavePolygonShape3D, ConvexPolygonShape3D,
        Node3D, Shape3D, SphereShape3D, StaticBody3D,
    },
    prelude::*,
};
use osso_3d::collision::{Collider, Geometry, ValidatedCollision};
use std::collections::HashMap;

/// Attach one body per enabled shape. Resolve all filters, even disabled ones, before mutation.
pub fn build_authored_collision(
    root: &mut Gd<Node3D>,
    validated: &ValidatedCollision,
    mapping: &HashMap<&str, (u32, u32)>,
) -> Result<usize, String> {
    if !root.is_inside_tree() {
        return Err("authored collision requires an in-tree root".into());
    }
    let transform = root.get_global_transform();
    let basis = transform.basis;
    if !transform.is_finite()
        || basis.determinant() <= 0.0
        || !(basis.transposed() * basis).approx_eq(&Basis::IDENTITY)
    {
        return Err("authored collision requires a rigid root transform".into());
    }
    for shape in validated.shapes() {
        if !mapping.contains_key(shape.filter.as_str()) {
            return Err(format!(
                "actor {} shape {}: unmapped filter {:?}",
                shape.actor_id, shape.shape_id, shape.filter
            ));
        }
    }
    let mut count = 0;
    for shape in validated.shapes().iter().filter(|s| s.enabled) {
        let body = make_body(shape, mapping[shape.filter.as_str()]);
        root.add_child(&body);
        count += 1;
    }
    Ok(count)
}

fn make_body(shape: &Collider, (layer, mask): (u32, u32)) -> Gd<StaticBody3D> {
    let mut body = StaticBody3D::new_alloc();
    body.set_collision_layer(layer);
    body.set_collision_mask(mask);
    body.set_position(vector(shape.translation.to_array()));
    let [x, y, z, w] = shape.rotation.to_array();
    body.set_quaternion(Quaternion::new(x, y, z, w));
    for (key, value) in [
        ("actor_id", &shape.actor_id),
        ("shape_id", &shape.shape_id),
        ("material_id", &shape.material_id),
        ("filter", &shape.filter),
    ] {
        body.set_meta(key, &value.to_variant());
    }
    let mut child = CollisionShape3D::new_alloc();
    child.set_shape(&make_resource(&shape.geometry));
    body.add_child(&child);
    body
}

fn vector([x, y, z]: [f32; 3]) -> Vector3 {
    Vector3::new(x, y, z)
}

fn make_resource(geometry: &Geometry) -> Gd<Shape3D> {
    match geometry {
        Geometry::TriangleMesh {
            vertices,
            indices,
            backface_collision,
        } => {
            let faces: PackedVector3Array = indices
                .iter()
                .flatten()
                .map(|&i| vector(vertices[i as usize]))
                .collect();
            let mut shape = ConcavePolygonShape3D::new_gd();
            shape.set_faces(&faces);
            shape.set_backface_collision_enabled(*backface_collision);
            shape.upcast()
        }
        Geometry::ConvexHull { points } => {
            let points: PackedVector3Array = points.iter().copied().map(vector).collect();
            let mut shape = ConvexPolygonShape3D::new_gd();
            shape.set_points(&points);
            shape.upcast()
        }
        Geometry::Box { size } => {
            let mut shape = BoxShape3D::new_gd();
            shape.set_size(vector(*size));
            shape.upcast()
        }
        Geometry::Sphere { radius } => {
            let mut shape = SphereShape3D::new_gd();
            shape.set_radius(*radius);
            shape.upcast()
        }
        Geometry::Capsule { radius, height } => {
            let mut shape = CapsuleShape3D::new_gd();
            shape.set_radius(*radius);
            shape.set_height(*height);
            shape.upcast()
        }
    }
}
