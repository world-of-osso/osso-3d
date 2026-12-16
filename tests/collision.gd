extends SceneTree

func _initialize() -> void:
    call_deferred("run")

func run() -> void:
    var result := GDExtensionManager.load_extension("res://target/debug/examples/collision_host.gdextension")
    if result != GDExtensionManager.LOAD_STATUS_OK:
        push_error("Cannot load physics fixture: %s" % result)
        quit(1)
        return
    var host: Node3D = ClassDB.instantiate("CollisionHost")
    host.position = Vector3(10, 2, 1)
    root.add_child(host)
    host.scale = Vector3(1, 2, 1)
    var invalid: String = host.call("attach", true)
    if not invalid.contains("rigid root") or host.get_child_count() != 0:
        push_error("Expected scaled root rejection, got %s" % invalid)
        quit(1)
        return
    host.scale = Vector3.ONE
    var failure: String = host.call("attach", false)
    if not failure.contains("unmapped filter") or host.get_child_count() != 0:
        push_error("Expected atomic filter failure, got %s" % failure)
        quit(1)
        return
    if host.call("attach", true) != "5" or host.get_child_count() != 5:
        push_error("Expected five enabled bodies")
        quit(1)
        return
    var body: StaticBody3D = host.get_child(0)
    var shapes := []
    for child in host.get_children():
        shapes.append(child.get_child(0).shape)
    var checks := [
        body.global_position == Vector3(10, 3, 1),
        body.get_meta("actor_id") == "fixture", body.get_meta("shape_id") == "b",
        body.get_meta("material_id") == "stone", body.get_meta("filter") == "solid",
        body.collision_layer == 8, body.collision_mask == 2,
        host.get_child(4).collision_layer == 16, host.get_child(4).collision_mask == 4,
        shapes[0] is BoxShape3D and shapes[0].size == Vector3(2, 4, 2),
        shapes[1] is SphereShape3D and shapes[1].radius == 1,
        shapes[2] is CapsuleShape3D and shapes[2].radius == 1 and shapes[2].height == 6,
        shapes[3] is ConcavePolygonShape3D and shapes[3].backface_collision and shapes[3].get_faces().size() == 3,
        shapes[4] is ConvexPolygonShape3D and shapes[4].points.size() == 4,
    ]
    await physics_frame
    await physics_frame
    var space := host.get_world_3d().direct_space_state
    var query := PhysicsRayQueryParameters3D.create(Vector3(10, 20, 1), Vector3(10, -2, 1), 8)
    var hit := space.intersect_ray(query)
    checks.append(hit.get("collider") == body and hit.position.is_equal_approx(Vector3(10, 5, 1)))
    query.collision_mask = 16
    checks.append(space.intersect_ray(query).is_empty())
    if checks.has(false):
        push_error("Failed collision checks: %s; hit %s" % [checks, hit])
        quit(1)
        return
    print("PASS authored collision: five shapes, atomic mapping, ray hit and miss")
    quit(0)
