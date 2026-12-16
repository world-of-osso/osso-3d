//! Runtime scene import, bounds and collision for a Godot host.

use glam::Vec3;
use godot::{
    classes::{
        Camera3D, CollisionShape3D, ConcavePolygonShape3D, GltfDocument, GltfState, MeshInstance3D,
        Node, Node3D, PhysicsDirectSpaceState3D, PhysicsRayQueryParameters3D, StaticBody3D,
    },
    global::Error,
    prelude::*,
};
use osso_3d::scene::{Bounds, triangle_vertices};
use std::path::Path;

mod authored;
pub use authored::build_authored_collision;
pub mod camera;
pub mod mesh;
pub mod pose_writer;
pub mod rebuild_guard;
pub mod sky;
pub mod vfx;

/// Load `path` at runtime via `GLTFDocument` and return the scene root.
/// Oversized meshes are hidden by `hide_oversized_meshes` once in-tree.
pub fn load_scene(path: &Path) -> Result<Gd<Node3D>, String> {
    // `GLTFDocument`/`GLTFState` are ref-counted resources: `new_gd()`, not `new_alloc()`.
    let mut document = GltfDocument::new_gd();
    let state = GltfState::new_gd();
    let path_text = path.to_string_lossy().into_owned();
    let append_error = document.append_from_file(&GString::from(path_text.as_str()), &state);
    if append_error != Error::OK {
        return Err(format!(
            "GLTFDocument append_from_file {path_text}: {append_error:?}"
        ));
    }
    let generated = document
        .generate_scene(&state)
        .ok_or_else(|| format!("GLTFDocument generate_scene {path_text} returned null"))?;
    let scene = generated
        .try_cast::<Node3D>()
        .map_err(|_| format!("GLTFDocument scene {path_text} is not a Node3D"))?;
    Ok(scene)
}

fn point(v: Vector3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// Depth-first mesh walk: hide oversized meshes, merge the rest into bounds.
/// Call only with `root` inside the tree, so global transforms are valid.
pub fn hide_oversized_meshes(
    root: &mut Gd<Node3D>,
    max_size: f32,
    mut on_hidden: impl FnMut(&Gd<MeshInstance3D>, Vector3),
) -> Option<Bounds> {
    let mut stack = vec![root.clone().upcast::<Node>()];
    let mut framed: Option<Bounds> = None;
    while let Some(node) = stack.pop() {
        // An embedded camera must not steal the view.
        if let Ok(mut camera) = node.clone().try_cast::<Camera3D>() {
            camera.set_current(false);
        }
        if let Ok(mut mesh) = node.clone().try_cast::<MeshInstance3D>()
            && let Some(mesh_resource) = mesh.get_mesh()
        {
            let aabb = mesh.get_global_transform() * mesh_resource.get_aabb();
            if aabb.size.length() > max_size {
                mesh.set_visible(false);
                on_hidden(&mesh, aabb.size);
            } else if mesh.is_visible() {
                let bounds = Bounds {
                    min: point(aabb.position),
                    max: point(aabb.position + aabb.size),
                };
                framed = Some(framed.map_or(bounds, |previous| previous.include(bounds)));
            }
        }
        for child in node.get_children().iter_shared() {
            stack.push(child);
        }
    }
    framed
}

pub fn raycast(
    space: &Gd<PhysicsDirectSpaceState3D>,
    from: Vector3,
    to: Vector3,
    layer: u32,
) -> Option<(Vector3, Vector3)> {
    let mut query = PhysicsRayQueryParameters3D::create(from, to)
        .expect("Godot could not allocate scene ray parameters");
    query.set_collision_mask(layer);
    let hit = space.clone().intersect_ray(&query);
    let position = hit.get("position")?.to::<Vector3>();
    let normal = hit.get("normal")?.to::<Vector3>();
    Some((position, normal))
}

/// Triangle faces of one mesh surface in mesh-local space, via Godot's vertex
/// and index arrays. Surfaces without usable arrays yield an empty list. The
/// index array, when present, indexes the vertex array; otherwise vertices
/// are already a triangle soup.
fn surface_faces(mesh: &Gd<godot::classes::Mesh>, surface: i32) -> Vec<Vector3> {
    let arrays = mesh.surface_get_arrays(surface);
    let Some(vertices) = arrays
        .get(godot::classes::mesh::ArrayType::VERTEX.ord() as usize)
        .and_then(|value| value.try_to::<PackedVector3Array>().ok())
    else {
        return Vec::new();
    };
    let indices = arrays
        .get(godot::classes::mesh::ArrayType::INDEX.ord() as usize)
        .and_then(|value| value.try_to::<PackedInt32Array>().ok());
    let indices = indices
        .as_ref()
        .map(PackedInt32Array::as_slice)
        .unwrap_or_default();
    triangle_vertices(vertices.as_slice(), indices)
}

/// Build the collision body for one visible mesh instance: a `StaticBody3D`
/// on the requested layer holding one concave shape per mesh surface. The body is a
/// sibling of the mesh instance (added under its parent) with the instance's
/// global transform, so the shapes stay in mesh-local space. Surfaces with no
/// faces are skipped; a mesh with none yields `None`. Hidden (oversized)
/// meshes never reach here.
fn build_mesh_collision(
    mesh_instance: &Gd<MeshInstance3D>,
    parent: &mut Gd<Node>,
    layer: u32,
) -> Option<Gd<StaticBody3D>> {
    let mesh = mesh_instance.get_mesh()?;
    let mut body = StaticBody3D::new_alloc();
    body.set_name(&format!("{}Collision", mesh_instance.get_name()));
    body.set_collision_layer(layer);
    body.set_collision_mask(0);
    let mut shapes = 0;
    for surface in 0..mesh.get_surface_count() {
        let faces: PackedVector3Array = surface_faces(&mesh, surface).into_iter().collect();
        if faces.is_empty() {
            continue;
        }
        let mut shape = ConcavePolygonShape3D::new_gd();
        // Rays hit faces from either side, for open surfaces.
        shape.set_backface_collision_enabled(true);
        shape.set_faces(&faces);
        let mut node = CollisionShape3D::new_alloc();
        node.set_shape(&shape);
        body.add_child(&node);
        shapes += 1;
    }
    if shapes == 0 {
        body.free();
        return None;
    }
    parent.add_child(&body);
    // Set the global transform only once in-tree: Godot converts it to the
    // local transform against the parent, so the shapes land exactly on the
    // mesh. Setting it before parenting kept the global transform as the
    // *local* one and displaced every body under a non-identity parent.
    body.set_global_transform(mesh_instance.get_global_transform());
    Some(body)
}

/// Add collision bodies for every visible, non-oversized mesh under `root`,
/// returning how many bodies were built. Call only with `root` in-tree.
/// Cameras and lights have no mesh and are skipped. Call after
/// `hide_oversized_meshes`, which hides the oversized meshes this skips.
pub fn build_collision(root: &mut Gd<Node3D>, layer: u32) -> usize {
    let mut stack = vec![root.clone().upcast::<Node>()];
    let mut built = 0;
    while let Some(node) = stack.pop() {
        for child in node.get_children().iter_shared() {
            stack.push(child.clone());
            let Ok(mesh) = child.clone().try_cast::<MeshInstance3D>() else {
                continue;
            };
            if !mesh.is_visible() {
                continue;
            }
            let mut parent = node.clone();
            if build_mesh_collision(&mesh, &mut parent, layer).is_some() {
                built += 1;
            }
        }
    }
    built
}
