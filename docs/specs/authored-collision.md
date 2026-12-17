# Authored collision v1

`osso-3d` validates static collision independently of rendering. `osso-3d-godot` attaches validated shapes to a scene root. See the [fixture](../../tests/collision.json) for the wire representation.

## What it must do

- [ ] A host explicitly selects `scene.collision.json` beside `scene.glb` instead of render collision. Missing or invalid data fails without substitution. Strict UTF-8 JSON; all listed fields are required, no unknown keys. Root: `version: 1`, `glb_sha256` (lowercase hex of the exact GLB bytes), `unproved` (JSON pointer strings), `actors` (array). Any unproved entry blocks the entire build. Producers must list unresolved selection, transforms, geometry, dimensions and filter identity rather than guess or omit them.
- [x] Each actor has `id`, `body: "static"`, `trs`, `shapes` (array). No dynamic conversion. Each shape has `id`, `enabled` (resolved boolean), `filter`, `material_id`, `trs`, `geometry`. IDs and filter are opaque nonempty strings. Actor IDs are unique; shape IDs are unique within an actor.
- [x] Metres, right-handed, +Y up, −Z forward, GLB scene local. `trs` has `translation` XYZ, `rotation` unit quaternion XYZW and `scale` positive XYZ, all finite f32. Compose rigid in-tree root × actor × shape, each T·R·S. For `triangle_mesh`, when both actor and shape source scales are exactly unit, keep vertices and indices unchanged and store the composed normalized rotation in the collider pose; any non-unit scale uses the full linear bake into vertices and identity pose rotation. Other geometry uses the existing bake. Primitive shear and nonuniform sphere/capsule scale are errors.
- [x] `geometry.kind`: `triangle_mesh` has `vertices` (XYZ triples), `indices` (zero-based u32 triples, clockwise front) and boolean `backface_collision`; `convex_hull` has `points` (XYZ triples spanning volume); `box` has full XYZ `size`; `sphere` has `radius`; +Y `capsule` has `radius` and total `height` including caps, at least the diameter. Primitives are centered and dimensions positive. Reject empty, degenerate or out-of-range triangles.
- [x] Resolve every `filter` through the host's `(layer u32, mask u32)` table before attaching anything. One static body and matching collision child per enabled shape. Preserve `actor_id`, `shape_id`, `filter`, `material_id` as body metadata. A query hits the known surface only on the selected layer.

## How it works

- [Test commands](../../README.md)

## Implementation inventory

- `crates/geometry/src/collision.rs`: `validate_collision(json, glb)`.
- `crates/godot/src/authored.rs`: `build_authored_collision(root, validated, mapping)`.

## Tests asserting this spec

- `crates/geometry/tests/authored.rs`: strict schema, geometry and transform round trip.
- `tests/collision.gd` and `crates/godot/examples/collision_host.rs`: headless physics fixture.

## Out of scope

Proving source semantics, choosing query policy and applying physical material properties belong to the producer or host, not this consumer.
