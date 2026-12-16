use godot::{
    classes::{CollisionObject3D, Node3D, PhysicsDirectSpaceState3D, PhysicsRayQueryParameters3D},
    prelude::*,
};

/// Distance to the first visible collision body outside the viewer hierarchy.
pub fn raycast_solid(
    space: &mut Gd<PhysicsDirectSpaceState3D>,
    origin: Vector3,
    ray: Vector3,
    player: &Gd<Node3D>,
    passes: &[Rid],
    mask: u32,
) -> Option<f32> {
    let mut query = PhysicsRayQueryParameters3D::create(origin, origin + ray)
        .expect("Godot could not allocate camera ray parameters");
    query.set_collision_mask(mask);
    let mut excluded: Array<Rid> = passes.iter().copied().collect();
    if !excluded.is_empty() {
        query.set_exclude(&excluded);
    }
    loop {
        let hit = space.intersect_ray(&query);
        if hit.is_empty() {
            return None;
        }
        let body = hit
            .get("collider")
            .expect("Camera ray hit lacks collider")
            .to::<Gd<CollisionObject3D>>();
        let is_player = body.instance_id() == player.instance_id() || player.is_ancestor_of(&body);
        if !body.is_visible_in_tree() || is_player {
            excluded.push(body.get_rid());
            query.set_exclude(&excluded);
            continue;
        }
        let position = hit
            .get("position")
            .expect("Camera ray hit lacks position")
            .to::<Vector3>();
        return Some(origin.distance_to(position));
    }
}
