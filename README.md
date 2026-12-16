# Osso 3D

`osso-3d` provides CPU geometry, visible-surface queries, IK, affine pose interpolation, particle buffers, sky maps and asset loading interfaces. It requires neither Godot nor game data. The host supplies asset keys, readers, decoders, movement limits and rendering policy.

`osso-3d-godot` implements mesh and effect submission, rebuild counters, scene import, collision and pose writes using Godot 4.7. Use it as a library from one host GDExtension. The host selects the Godot ABI, owns the extension entry point and restarts after native changes. Keep both libraries and `addons/osso_3d` at the same Git revision.

## Named tests

```sh
python3 scripts/engine-build.py --test -p osso-3d --lib scene_bounds_span_offset_surfaces
python3 scripts/engine-build.py --test -p osso-3d-godot --lib snapshot_counts_all_work_and_keeps_only_the_first_site_until_reset
godot --headless --path . --script res://tests/render_addon.gd
```

The addon provides bloom, TAA and RCAS at `res://addons/osso_3d/`. Import it into the project before starting a client. The tests in `tests/` run independently of game scenes.

## Origin

Path-filtered history from `world-of-osso/game-engine` through `bfe2fe46f3be09bd41020515654866f22c39deeb`. The import retains the original file history for whole files, including the earlier paths of the surface, IK, sky, pose and postprocessing code. For functions split out of client modules, history begins with their extraction commits. The imported tree is `ae8d4953d8a643ab90d49da2e3b5f6be20ee7675`.
