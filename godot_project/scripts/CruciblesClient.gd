extends Node3D

## Crucibles_JAXMARL Godot 4.7 Forward+ Studio Live WebSocket Client
## Dynamically loads Blender 4.2 LTS PBR .glb models & RTX 5090 Cycles textures,
## renders with ACES Filmic, SSAO, Glow/Bloom & Procedural Twilight Sky, and streams
## 2-player Keyboard + Dual Joypad actions at 25Hz to the Pure-JAX bridge:
##   python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765

@export var server_url: String = "ws://127.0.0.1:8765"
@export var env_id: String = "sky_sumo_3d"
@export var step_hz: float = 25.0

var _ws := WebSocketPeer.new()
var _connected := false
var _accum := 0.0
var _elapsed := 0.0
var _stage_root: Node3D
var _p0_node: Node3D
var _p1_node: Node3D
var _prop_node: Node3D
var _arena_group: Node3D
var _clouds: Array[MeshInstance3D] = []
var _screenshot_path: String = ""
var _frames_rendered: int = 0
var _last_step_count: int = 0
@onready var _status: Label = $HUD/Banner/StatusLabel


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--screenshot="):
			_screenshot_path = arg.substr("--screenshot=".length())
		elif arg.begins_with("--env="):
			env_id = arg.substr("--env=".length())
		elif arg.begins_with("--url="):
			server_url = arg.substr("--url=".length())

	_stage_root = Node3D.new()
	add_child(_stage_root)
	_build_studio_stage(env_id)

	var err := _ws.connect_to_url(server_url)
	if err != OK:
		_status.text = "Offline Preview (%s) — Start `crucibles godot-serve --env %s` for live Pure-JAX sync!" % [env_id, env_id]


func _load_glb_node(rel_path: String, scale_factor: float = 1.25) -> Node3D:
	var abs_path := ProjectSettings.globalize_path(rel_path)
	if not FileAccess.file_exists(abs_path):
		return null
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(abs_path, state)
	if err != OK:
		return null
	var root := doc.generate_scene(state)
	if root is Node3D:
		root.scale = Vector3.ONE * scale_factor
		return root
	return null


func _load_texture(rel_path: String) -> Texture2D:
	var abs_path := ProjectSettings.globalize_path(rel_path)
	if not FileAccess.file_exists(abs_path):
		return null
	var img := Image.load_from_file(abs_path)
	if img == null or img.is_empty():
		return null
	return ImageTexture.create_from_image(img)


func _build_studio_stage(cur_env: String) -> void:
	for ch in _stage_root.get_children():
		ch.queue_free()
	_clouds.clear()

	_arena_group = Node3D.new()
	_stage_root.add_child(_arena_group)

	# Hexagonal Floating Titanium Dohyo Platform (or Stadium Turf)
	var is_soccer := cur_env == "robo_soccer_3d"
	var arena := MeshInstance3D.new()
	if is_soccer:
		var box := BoxMesh.new()
		box.size = Vector3(22.0, 0.6, 14.0)
		arena.mesh = box
		arena.position = Vector3(0, -0.3, 0)
	else:
		var cyl := CylinderMesh.new()
		cyl.top_radius = 7.6
		cyl.bottom_radius = 6.5
		cyl.height = 1.1
		cyl.radial_segments = 6
		arena.mesh = cyl
		arena.position = Vector3(0, -0.55, 0)

	var mat_a := StandardMaterial3D.new()
	if is_soccer:
		var tex := _load_texture("res://assets/textures/tex_soccer_turf.jpg")
		if tex != null:
			mat_a.albedo_texture = tex
		mat_a.metallic = 0.12
		mat_a.roughness = 0.70
	else:
		mat_a.albedo_color = Color(0.14, 0.19, 0.28)
		mat_a.metallic = 0.72
		mat_a.roughness = 0.26
	arena.material_override = mat_a
	_arena_group.add_child(arena)

	# Glowing Cyan Anti-Grav Rim + Flush Concentric Gold Dohyo Rings
	if not is_soccer:
		var rim := MeshInstance3D.new()
		var tor := TorusMesh.new()
		tor.inner_radius = 7.42
		tor.outer_radius = 7.68
		tor.rings = 6
		tor.ring_segments = 14
		rim.mesh = tor
		rim.rotation_degrees = Vector3(0, 30, 0)
		rim.position = Vector3(0, 0.04, 0)
		var mat_rim := StandardMaterial3D.new()
		mat_rim.albedo_color = Color(0.18, 0.88, 1.0)
		mat_rim.emission_enabled = true
		mat_rim.emission = Color(0.14, 0.84, 1.0)
		mat_rim.emission_energy_multiplier = 1.45
		rim.material_override = mat_rim
		_arena_group.add_child(rim)

		var mat_gold := StandardMaterial3D.new()
		mat_gold.albedo_color = Color(0.98, 0.78, 0.22)
		mat_gold.metallic = 0.88
		mat_gold.roughness = 0.18
		mat_gold.emission_enabled = true
		mat_gold.emission = Color(0.96, 0.72, 0.16)
		mat_gold.emission_energy_multiplier = 1.1
		for r_in in [4.6, 1.8]:
			var ring := MeshInstance3D.new()
			var rt := TorusMesh.new()
			rt.inner_radius = r_in
			rt.outer_radius = r_in + 0.12
			rt.rings = 48
			rt.ring_segments = 10
			ring.mesh = rt
			ring.position = Vector3(0, 0.02, 0)
			ring.material_override = mat_gold
			_arena_group.add_child(ring)

	# Floating Sunset Clouds & Distant Sky-Temple Monoliths
	var cloud_mat := StandardMaterial3D.new()
	cloud_mat.albedo_color = Color(0.98, 0.86, 0.76, 0.82)
	cloud_mat.roughness = 0.95
	cloud_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	for i in range(14):
		var ang := (float(i) / 14.0) * TAU
		var dist := 13.0 + float(i % 3) * 3.8
		var cl := MeshInstance3D.new()
		var sp := SphereMesh.new()
		sp.radius = 2.4
		sp.height = 1.6
		sp.radial_segments = 16
		sp.rings = 8
		cl.mesh = sp
		cl.scale = Vector3(1.6, 0.55, 1.2)
		cl.position = Vector3(cos(ang) * dist, -4.2 - float(i % 3) * 1.0, sin(ang) * dist)
		cl.material_override = cloud_mat
		_stage_root.add_child(cl)
		_clouds.append(cl)

	var pil_mat := StandardMaterial3D.new()
	pil_mat.albedo_color = Color(0.24, 0.30, 0.44)
	pil_mat.metallic = 0.62
	pil_mat.roughness = 0.34
	var cap_mat := StandardMaterial3D.new()
	cap_mat.albedo_color = Color(1.0, 0.80, 0.22)
	cap_mat.emission_enabled = true
	cap_mat.emission = Color(1.0, 0.72, 0.16)
	cap_mat.emission_energy_multiplier = 2.2
	for i in range(6):
		var ang := (float(i) / 6.0) * TAU + 0.35
		var pil := MeshInstance3D.new()
		var pc := CylinderMesh.new()
		pc.top_radius = 0.8
		pc.bottom_radius = 0.5
		pc.height = 6.5
		pc.radial_segments = 6
		pil.mesh = pc
		pil.position = Vector3(cos(ang) * 15.2, -2.5 + float(i % 2) * 1.8, sin(ang) * 15.2)
		pil.material_override = pil_mat
		_stage_root.add_child(pil)

		var orb := MeshInstance3D.new()
		var os := SphereMesh.new()
		os.radius = 0.42
		os.height = 0.84
		orb.mesh = os
		orb.position = pil.position + Vector3(0, 4.0, 0)
		orb.material_override = cap_mat
		_stage_root.add_child(orb)

	# Load Real Blender 4.2 PBR .glb Models!
	var p0_glb := "res://assets/models/rocket_car_p1.glb" if is_soccer else "res://assets/models/sumo_mech_p1.glb"
	var p1_glb := "res://assets/models/rocket_car_p2.glb" if is_soccer else "res://assets/models/sumo_mech_p2.glb"
	_p0_node = _load_glb_node(p0_glb, 1.45)
	if _p0_node == null:
		_p0_node = _make_fallback_agent(Color(0.13, 0.83, 0.93))
	_p1_node = _load_glb_node(p1_glb, 1.45)
	if _p1_node == null:
		_p1_node = _make_fallback_agent(Color(0.96, 0.25, 0.37))

	_p0_node.position = Vector3(-2.6, 0.0, 0.4)
	_p0_node.rotation_degrees = Vector3(0, 75, 0)
	_p1_node.position = Vector3(2.6, 0.0, -0.4)
	_p1_node.rotation_degrees = Vector3(0, -105, 0)
	_stage_root.add_child(_p0_node)
	_stage_root.add_child(_p1_node)

	# Optional Center Showcase Prop (Energy Sphere for soccer, Crystal Beacon preview on rim)
	_prop_node = _load_glb_node("res://assets/models/energy_sphere.glb" if is_soccer else "res://assets/models/crystal_beacon.glb", 1.15 if is_soccer else 0.95)
	if _prop_node != null:
		_prop_node.position = Vector3(0, 1.1, 0) if is_soccer else Vector3(0, 0.0, -5.6)
		_stage_root.add_child(_prop_node)


func _make_fallback_agent(col: Color) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	var cap := CapsuleMesh.new()
	cap.radius = 0.48
	cap.height = 1.25
	m.mesh = cap
	var mat := StandardMaterial3D.new()
	mat.albedo_color = col
	mat.metallic = 0.6
	mat.roughness = 0.25
	mat.emission_enabled = true
	mat.emission = col * 0.45
	m.material_override = mat
	return m


func _read_player_action(idx: int) -> int:
	var lx := 0.0
	var ly := 0.0
	var jump := false
	var act := false
	if idx == 0:
		if Input.is_action_pressed("p1_left"): lx -= 1.0
		if Input.is_action_pressed("p1_right"): lx += 1.0
		if Input.is_action_pressed("p1_up"): ly -= 1.0
		if Input.is_action_pressed("p1_down"): ly += 1.0
		act = Input.is_action_pressed("p1_action")
		jump = Input.is_key_pressed(KEY_SHIFT)
	else:
		if Input.is_action_pressed("p2_left"): lx -= 1.0
		if Input.is_action_pressed("p2_right"): lx += 1.0
		if Input.is_action_pressed("p2_up"): ly -= 1.0
		if Input.is_action_pressed("p2_down"): ly += 1.0
		act = Input.is_action_pressed("p2_action")
		jump = Input.is_key_pressed(KEY_CTRL)

	if Input.get_connected_joypads().size() > idx:
		var jx := Input.get_joy_axis(idx, JOY_AXIS_LEFT_X)
		var jy := Input.get_joy_axis(idx, JOY_AXIS_LEFT_Y)
		if abs(jx) > 0.25: lx = jx
		if abs(jy) > 0.25: ly = jy
		if Input.is_joy_button_pressed(idx, JOY_BUTTON_A): act = true
		if Input.is_joy_button_pressed(idx, JOY_BUTTON_RIGHT_SHOULDER): jump = true

	var mv := 0
	if abs(lx) > 0.2 or abs(ly) > 0.2:
		if abs(lx) >= abs(ly):
			mv = 4 if lx > 0 else 3
		else:
			mv = 2 if ly > 0 else 1
	return mv + (9 if jump else 0) + (18 if act else 0)


func _send_json(payload: Dictionary) -> void:
	_ws.send_text(JSON.stringify(payload))


func _process(delta: float) -> void:
	_elapsed += delta
	_frames_rendered += 1

	for i in range(_clouds.size()):
		_clouds[i].position.y += sin(_elapsed * 0.8 + float(i)) * 0.002
	if _prop_node != null:
		_prop_node.rotation.y += delta * 0.85

	# Hotkeys 1/2 switch live between Sky Sumo 3D & Robo Soccer 3D
	if Input.is_key_pressed(KEY_1) and env_id != "sky_sumo_3d":
		env_id = "sky_sumo_3d"
		_build_studio_stage(env_id)
		if _connected:
			_send_json({"cmd": "reset", "env_id": env_id, "seed": 42})
	elif Input.is_key_pressed(KEY_2) and env_id != "robo_soccer_3d":
		env_id = "robo_soccer_3d"
		_build_studio_stage(env_id)
		if _connected:
			_send_json({"cmd": "reset", "env_id": env_id, "seed": 42})

	_ws.poll()
	var st := _ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN:
		if not _connected:
			_connected = true
			_send_json({"cmd": "reset", "env_id": env_id, "seed": 42})
			_status.text = "LIVE Pure-JAX Sync | Env: %s | Blender PBR GLB | P1: WASD+Space / Pad0 | P2: Arrows+Enter / Pad1" % env_id
		while _ws.get_available_packet_count() > 0:
			var raw := _ws.get_packet().get_string_from_utf8()
			var msg = JSON.parse_string(raw)
			if typeof(msg) == TYPE_DICTIONARY and msg.get("ok", false) and msg.get("type") == "state":
				_apply_state(msg)
		_accum += delta
		if _accum >= 1.0 / step_hz:
			_accum = 0.0
			var a0 := _read_player_action(0)
			var a1 := _read_player_action(1)
			_send_json({"cmd": "step", "actions": [a0, a1]})
	elif st == WebSocketPeer.STATE_CLOSED and _connected:
		_connected = false
		_status.text = "Disconnected from JAX Bridge — running local PBR preview."

	# Automated screenshot capture for CI / QA verification (wait for live JAX sync if server is up)
	if _screenshot_path != "" and ((_connected and _last_step_count >= 5) or _frames_rendered >= 110):
		var img := get_viewport().get_texture().get_image()
		if img != null:
			img.save_png(_screenshot_path)
			print("[Godot 4.7 Studio] Saved screenshot -> ", _screenshot_path, " | connected=", _connected, " | step=", _last_step_count)
		get_tree().quit(0)


func _apply_state(msg: Dictionary) -> void:
	var s = msg.get("state", {})
	if typeof(s) != TYPE_DICTIONARY:
		return
	var pos = s.get("pos", null)
	if typeof(pos) == TYPE_ARRAY and pos.size() >= 2:
		_place_node(_p0_node, pos[0])
		_place_node(_p1_node, pos[1])
		_p0_node.look_at(_p1_node.position, Vector3.UP)
		_p1_node.look_at(_p0_node.position, Vector3.UP)
	_last_step_count = int(s.get("step_count", 0))
	var rews = msg.get("rewards", {})
	_status.text = "Godot 4.7 Forward+ LIVE | Env: %s | Step: %d | R0: %.2f | R1: %.2f | Joypads: %d | [1] Sumo  [2] Soccer" % [
		str(msg.get("env_id", env_id)),
		_last_step_count,
		float(rews.get("agent_0", 0.0)),
		float(rews.get("agent_1", 0.0)),
		Input.get_connected_joypads().size(),
	]


func _place_node(n: Node3D, coords) -> void:
	if n == null or typeof(coords) != TYPE_ARRAY or coords.size() < 2:
		return
	var x := float(coords[0])
	var y := float(coords[1])
	var z := float(coords[2]) if coords.size() >= 3 else 0.0
	n.position = Vector3(x, max(0.0, z), y)
