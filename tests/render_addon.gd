extends SceneTree
## Load the shared effects without a game extension or a GPU.

func _initialize() -> void:
	for effect in ["bloom", "taa"]:
		var scene := load("res://addons/osso_3d/scenes/%s.tscn" % effect) as PackedScene
		if scene == null:
			quit(1)
			return
		var controller := scene.instantiate()
		if not controller.has_method("configure"):
			push_error("Missing configure on " + effect)
			controller.free()
			quit(1)
			return
		controller.free()
	var shader := load("res://addons/osso_3d/shaders/rcas.gdshader") as Shader
	if shader == null or shader.code.is_empty():
		quit(1)
		return
	print("Loaded bloom, TAA and RCAS")
	quit(0)
