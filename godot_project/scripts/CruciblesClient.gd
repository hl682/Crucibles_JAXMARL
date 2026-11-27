extends Node3D

## Crucibles_JAXMARL Godot 4.3 Live WebSocket Client
## Streams 2-player Keyboard + Dual Joypad actions at 25Hz to the Pure-JAX bridge
## (`python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765`)
## and renders live 3D/2.5D agent positions, rewards, and episode resets.

@export var server_url: String = "ws://127.0.0.1:8765"
@export var env_id: String = "sky_sumo_3d"
@export var step_hz: float = 25.0

var _ws := WebSocketPeer.new()
var _connected := false
var _accum := 0.0
var _p0_mesh: MeshInstance3D
var _p1_mesh: MeshInstance3D
var _arena_mesh: MeshInstance3D
@onready var _status: Label = $HUD/StatusLabel


func _ready() -> void:
	_build_stage()
	var err := _ws.connect_to_url(server_url)
	if err != OK:
		_status.text = "Failed to open WebSocket (%s) — start `crucibles godot-serve`" % err


func _build_stage() -> void:
	_arena_mesh = MeshInstance3D.new()
	var cyl := CylinderMesh.new()
	cyl.top_radius = 7.6
	cyl.bottom_radius = 7.2
	cyl.height = 0.5
	_arena_mesh.mesh = cyl
	_arena_mesh.position = Vector3(0, -0.25, 0)
	var mat_a := StandardMaterial3D.new()
	mat_a.albedo_color = Color(0.11, 0.16, 0.24)
	_arena_mesh.material_override = mat_a
	add_child(_arena_mesh)

	_p0_mesh = _make_agent_mesh(Color(0.13, 0.83, 0.93))
	_p1_mesh = _make_agent_mesh(Color(0.96, 0.25, 0.37))
	add_child(_p0_mesh)
	add_child(_p1_mesh)


func _make_agent_mesh(col: Color) -> MeshInstance3D:
	var m := MeshInstance3D.new()
	var cap := CapsuleMesh.new()
	cap.radius = 0.45
	cap.height = 1.2
	m.mesh = cap
	var mat := StandardMaterial3D.new()
	mat.albedo_color = col
	mat.emission_enabled = true
	mat.emission = col * 0.35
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

	# Dual Joypad support (Gamepad 0 -> P1, Gamepad 1 -> P2)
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
	_ws.poll()
	var st := _ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN:
		if not _connected:
			_connected = true
			_send_json({"cmd": "reset", "env_id": env_id, "seed": 42})
			_status.text = "Connected to JAX Bridge | Env: %s | P1: WASD+Space / Pad0 | P2: Arrows+Enter / Pad1" % env_id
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
		_status.text = "Disconnected from JAX Bridge."


func _apply_state(msg: Dictionary) -> void:
	var s = msg.get("state", {})
	if typeof(s) != TYPE_DICTIONARY:
		return
	var pos = s.get("pos", null)
	if typeof(pos) == TYPE_ARRAY and pos.size() >= 2:
		_place_mesh(_p0_mesh, pos[0])
		_place_mesh(_p1_mesh, pos[1])
	var rews = msg.get("rewards", {})
	_status.text = "Env: %s | Step: %s | R0: %.2f | R1: %.2f | Joypads: %d" % [
		str(msg.get("env_id", env_id)),
		str(s.get("step_count", 0)),
		float(rews.get("agent_0", 0.0)),
		float(rews.get("agent_1", 0.0)),
		Input.get_connected_joypads().size(),
	]


func _place_mesh(m: MeshInstance3D, coords) -> void:
	if typeof(coords) != TYPE_ARRAY or coords.size() < 2:
		return
	var x := float(coords[0])
	var y := float(coords[1])
	var z := float(coords[2]) if coords.size() >= 3 else 0.0
	m.position = Vector3(x, z + 0.6, y)
