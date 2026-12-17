//! Static authored collision v1. Only validated, scale-baked shapes cross the host boundary.
use glam::{Affine3A, Mat3, Quat, Vec3};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    version: u32,
    glb_sha256: String,
    unproved: Vec<String>,
    actors: Vec<Actor>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Actor {
    id: String,
    body: String,
    trs: Trs,
    shapes: Vec<Shape>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shape {
    id: String,
    enabled: bool,
    filter: String,
    material_id: String,
    trs: Trs,
    geometry: Geometry,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trs {
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
}

impl Trs {
    fn affine(&self) -> Result<Affine3A, String> {
        let translation = Vec3::from(self.translation);
        let rotation = Quat::from_array(self.rotation);
        let scale = Vec3::from(self.scale);
        if !translation.is_finite() || !rotation.is_normalized() || !positive(scale) {
            return Err(
                "trs requires finite translation, unit quaternion and positive scale".into(),
            );
        }
        Ok(Affine3A::from_scale_rotation_translation(
            scale,
            rotation.normalize(),
            translation,
        ))
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Geometry {
    TriangleMesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        backface_collision: bool,
    },
    ConvexHull {
        points: Vec<[f32; 3]>,
    },
    Box {
        size: [f32; 3],
    },
    Sphere {
        radius: f32,
    },
    Capsule {
        radius: f32,
        height: f32,
    },
}

#[derive(Debug)]
pub struct Collider {
    pub actor_id: String,
    pub shape_id: String,
    pub enabled: bool,
    pub filter: String,
    pub material_id: String,
    pub translation: Vec3,
    pub rotation: Quat,
    pub geometry: Geometry,
}

#[derive(Debug)]
pub struct ValidatedCollision(Vec<Collider>);

impl ValidatedCollision {
    pub fn shapes(&self) -> &[Collider] {
        &self.0
    }
}

/// Validate the entire sidecar, including disabled shapes, before any host mutation.
pub fn validate_collision(json: &[u8], glb: &[u8]) -> Result<ValidatedCollision, String> {
    let doc: Document = serde_json::from_slice(json).map_err(|e| format!("collision JSON: {e}"))?;
    if doc.version != 1 {
        return Err(format!("unsupported version {}", doc.version));
    }
    if !doc.unproved.is_empty() {
        return Err(format!("unproved: {:?}", doc.unproved));
    }
    if doc.glb_sha256 != format!("{:x}", Sha256::digest(glb)) {
        return Err("glb_sha256 mismatch".into());
    }
    let mut ids = HashSet::new();
    let mut colliders = Vec::new();
    for (index, actor) in doc.actors.into_iter().enumerate() {
        if actor.id.is_empty() || !ids.insert(actor.id.clone()) {
            return Err(format!("actors[{index}].id empty or duplicate"));
        }
        append_actor(actor, &mut colliders).map_err(|e| format!("actors[{index}].{e}"))?;
    }
    Ok(ValidatedCollision(colliders))
}

fn append_actor(actor: Actor, out: &mut Vec<Collider>) -> Result<(), String> {
    if actor.body != "static" {
        return Err(format!("body must be static, got {}", actor.body));
    }
    let parent = actor.trs.affine()?;
    let rigid =
        (actor.trs.scale == [1.0; 3]).then(|| Quat::from_array(actor.trs.rotation).normalize());
    let mut ids = HashSet::new();
    for (index, shape) in actor.shapes.into_iter().enumerate() {
        if shape.id.is_empty() || !ids.insert(shape.id.clone()) {
            return Err(format!("shapes[{index}].id empty or duplicate"));
        }
        let collider = bake_shape(&actor.id, parent, rigid, shape)
            .map_err(|e| format!("shapes[{index}].{e}"))?;
        out.push(collider);
    }
    Ok(())
}

fn positive(v: Vec3) -> bool {
    v.is_finite() && v.min_element() > 0.0
}

fn bake_shape(
    actor: &str,
    parent: Affine3A,
    rigid: Option<Quat>,
    mut shape: Shape,
) -> Result<Collider, String> {
    if shape.filter.is_empty() || shape.material_id.is_empty() {
        return Err("filter and material_id must be nonempty".into());
    }
    let transform = parent * shape.trs.affine()?;
    if !transform.is_finite() {
        return Err("trs composition overflow".into());
    }
    let linear = Mat3::from(transform.matrix3);
    let rotation = match &mut shape.geometry {
        Geometry::TriangleMesh {
            vertices, indices, ..
        } => {
            let rotation =
                if let Some(actor_rotation) = rigid.filter(|_| shape.trs.scale == [1.0; 3]) {
                    if vertices.iter().flatten().any(|v| !v.is_finite()) {
                        return Err("geometry contains nonfinite point".into());
                    }
                    (actor_rotation * Quat::from_array(shape.trs.rotation).normalize()).normalize()
                } else {
                    transform_points(linear, vertices)?;
                    Quat::IDENTITY
                };
            check_faces(vertices, indices)?;
            rotation
        }
        Geometry::ConvexHull { points } => {
            transform_points(linear, points)?;
            if !has_volume(points) {
                return Err("geometry.points must span a volume".into());
            }
            Quat::IDENTITY
        }
        primitive => bake_primitive(linear, primitive)?,
    };
    Ok(Collider {
        actor_id: actor.into(),
        shape_id: shape.id,
        enabled: shape.enabled,
        filter: shape.filter,
        material_id: shape.material_id,
        translation: transform.translation.into(),
        rotation,
        geometry: shape.geometry,
    })
}

fn transform_points(linear: Mat3, points: &mut [[f32; 3]]) -> Result<(), String> {
    for p in points {
        let v = linear * Vec3::from(*p);
        if !v.is_finite() {
            return Err("geometry contains nonfinite point".into());
        }
        *p = v.into();
    }
    Ok(())
}

fn check_faces(vertices: &[[f32; 3]], indices: &[[u32; 3]]) -> Result<(), String> {
    if indices.is_empty() {
        return Err("geometry.indices empty".into());
    }
    for (i, face) in indices.iter().enumerate() {
        if face.iter().any(|&v| v as usize >= vertices.len()) {
            return Err(format!("geometry.indices[{i}] out of bounds"));
        }
        let [a, b, c] = face.map(|v| Vec3::from(vertices[v as usize]).as_dvec3());
        if (b - a).cross(c - a) == glam::DVec3::ZERO {
            return Err(format!("geometry.indices[{i}] degenerate"));
        }
    }
    Ok(())
}

fn has_volume(points: &[[f32; 3]]) -> bool {
    if points.len() < 4 {
        return false;
    }
    let origin = Vec3::from(points[0]).as_dvec3();
    let mut offsets = points.iter().map(|&p| Vec3::from(p).as_dvec3() - origin);
    let Some(edge) = offsets.find(|&v| v != glam::DVec3::ZERO) else {
        return false;
    };
    let Some(normal) = offsets
        .by_ref()
        .map(|v| edge.cross(v))
        .find(|&n| n != glam::DVec3::ZERO)
    else {
        return false;
    };
    offsets.any(|v| normal.dot(v) != 0.0)
}

fn bake_primitive(linear: Mat3, primitive: &mut Geometry) -> Result<Quat, String> {
    let scale = Vec3::new(
        linear.x_axis.length(),
        linear.y_axis.length(),
        linear.z_axis.length(),
    );
    if !positive(scale) {
        return Err("trs invalid composed scale".into());
    }
    let basis = linear * Mat3::from_diagonal(scale.recip());
    const ROUNDING: f32 = 1e-5;
    if !(basis.transpose() * basis).abs_diff_eq(Mat3::IDENTITY, ROUNDING) {
        return Err("trs shear cannot represent primitive".into());
    }
    let uniform = scale.max_element() - scale.min_element() <= scale.max_element() * ROUNDING;
    let valid = match primitive {
        Geometry::Box { size } => {
            let scaled = Vec3::from(*size) * scale;
            *size = scaled.into();
            positive(scaled)
        }
        Geometry::Sphere { radius } => {
            *radius *= scale.x;
            uniform && radius.is_finite() && *radius > 0.0
        }
        Geometry::Capsule { radius, height } => {
            *radius *= scale.x;
            *height *= scale.x;
            uniform && positive(Vec3::new(*radius, *height, *radius)) && *height >= 2.0 * *radius
        }
        _ => unreachable!("mesh and hull use point transforms"),
    };
    if !valid {
        return Err("geometry invalid dimensions or unsupported scale".into());
    }
    Ok(Quat::from_mat3(&basis).normalize())
}
