"""CPU-only adapter tests; no simulator, demonstrations or credentials."""

import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tactalent import runtime
from tactalent.benchmarks.touchmembench import adapter, blind, piano, profile
from tactalent.roboicl import observations, run, upstream
from tactalent.roboicl.benchmarks import binding


@pytest.fixture
def roots(monkeypatch, tmp_path):
    env = {"ASTRA_TOUCHMEM_ROOT": tmp_path / "bench",
           "UNIVTAC_COMPOSABLE_ROOT": tmp_path / "match",
           "ASTRA_COMPOSABLE_TACEX_ROOT": tmp_path / "other-tacex"}
    for key, path in env.items():
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    for root in (env["ASTRA_TOUCHMEM_ROOT"] / "third_party/TacEx", env["ASTRA_COMPOSABLE_TACEX_ROOT"]):
        for name in profile.TACEX_PACKAGES:
            package = root / "source" / name / name
            package.mkdir(parents=True)
            (package / "__init__.py").touch()
    monkeypatch.delenv("ASTRA_TOUCHMEM_TACEX_ROOT", raising=False)
    return {key: str(path) for key, path in env.items()}


def image(h, w):
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[h // 2, w // 2] = 93
    return rgb


def balls_obs():
    return {"state": np.r_[np.zeros(7), .04, .04, np.zeros(9), .4, 0., .1, 1., 0., 0., 0.],
            "target_class": np.array([0, 0, 1]),
            "tactile": {s: {"rgb": image(480, 640)} for s in ("left", "right")},
            "observation": {"head": {"rgb": object()}}, "info": {"success": True}}


def piano_obs():
    return {"state": object(), "tactile": {"index": {"rgb": image(240, 320)}}}


@pytest.mark.parametrize("task", profile.TASKS)
def test_local_routes_and_sensor_contract(roots, task):
    spec = binding("TouchMemBench", task)
    root, env = runtime.child_environment(
        profile.NAME, 3, task=task,
        environment=dict(roots, HTTPS_PROXY="blocked", all_proxy="blocked", ASTRA_API_KEY="unused"),
    )
    assert str(root) == spec["root"]
    assert env["GPU_ID"] == "3"
    assert not {"HTTPS_PROXY", "all_proxy", "ASTRA_API_KEY"} & env.keys()
    assert spec["tacex_root"] in env["PYTHONPATH"]
    assert (spec["root"] == roots["UNIVTAC_COMPOSABLE_ROOT"]) == (task == profile.MATCH)
    assert spec["native_dt"] == (1 / 240 if task == profile.PIANO else 1 / 120)
    assert spec["native_actions_per_command"] == 1
    if task == profile.BLIND:
        assert spec["cameras"] == []
        assert spec["task_module"] == "env.tasks.blind_pick_balls"
        obs = balls_obs()
        mode = "tactile_only"
    elif task == profile.PIANO:
        assert spec["cameras"] == ["head"]
        assert spec["task_module"] == "env.tasks.arm_shadow_piano"
        assert spec["native_action_limit"] == 5400
        obs = {**piano_obs(), "observation": {"head": {"rgb": image(640, 960)}}}
        mode = "vision_tactile"
    else:
        assert spec["cameras"] == ["head", "wrist"]
        obs = {
            "observation": {s: {"rgb": image(270, 480)} for s in spec["cameras"]},
            "tactile": {s + "_tactile": {"rgb": image(240, 320)} for s in ("left", "right")},
            "actor": object(), "metadata": object(),
        }
        mode = "vision_tactile"
    images = observations.native_images(obs, spec)
    adapter.check_frames(images, spec)
    contract = observations.input_contract(spec)
    assert contract["icl_mode"] == mode
    pads = ["tactile_index"] if task == profile.PIANO else ["tactile_left", "tactile_right"]
    assert contract["image_names"] == list(images) == [*spec["cameras"], *pads]
    canvas, layout = observations.panel(images, spec["cameras"], mode, spec)
    assert canvas.size in observations.allowed_panel_sizes(spec)
    assert [item["sensor"] for item in layout] == list(images)
    images[pads[-1]][:] = 0
    with pytest.raises(ValueError, match="blank"):
        adapter.check_frames(images, spec)


def test_no_unreviewed_live_or_extra_tasks(roots):
    assert len(profile.TASKS) == 8
    for task in ("can_empty_select", "play_piano", "blind_pick", "roughness_classify"):
        with pytest.raises(ValueError):
            profile.binding(task)
    args = NS(benchmark=profile.NAME, task="weight_classify", variant=None, backend="live")
    with pytest.raises(ValueError, match="supports smoke and direct"):
        run.preflight(args)
    with pytest.raises(ValueError, match="tactile_only"):
        observations.resolve_mode(profile.binding(profile.BLIND), "vision_tactile")


def test_policy_handoff_does_not_use_calibration_overrides(roots, tmp_path):
    for task, key in [("weight_classify", "weight_label"), ("hardness_classify", "hardness_label")]:
        cfg = NS()
        adapter.configure(cfg, {"decimation": 1, "skip_pre_move": True}, profile.binding(task), tmp_path, 0)
        assert getattr(cfg, key) == "random"
        assert not cfg.skip_pre_move and not cfg.save_frequency and not cfg.video_frequency
    cfg = NS(reference_class_key="random", distractor_class_key="random",
             identity_pair_schedule="random", compact_fixed_pair_scene=False)
    adapter.configure(cfg, {"decimation": 1, "task_cfg_overrides": {"reference_class_key": "fixed"}},
                      profile.binding(profile.MATCH), tmp_path, 0)
    assert cfg.reference_class_key == "random"

    class Native:
        def _choose_identity_pair(self):
            assert not self.cfg.compact_fixed_pair_scene
            return tuple(self.rng.choice(8, size=2, replace=False))

    cls = adapter.compact_scene(Native, cfg, 123)
    task = cls()
    cfg.seed = 123
    task.cfg, task.rng = cfg, np.random.default_rng(123)
    control = np.random.default_rng(123)
    assert task._choose_identity_pair() == tuple(control.choice(8, size=2, replace=False))
    assert task.rng.random() == control.random()
    cfg.seed = 124
    with pytest.raises(RuntimeError):
        task._choose_identity_pair()


def test_blind_gym_smoke_uses_two_tcp_commands_without_camera(roots, tmp_path, monkeypatch):
    spec = profile.binding(profile.BLIND)
    obs = balls_obs()
    actions = []
    task = NS(camera=None, cfg=NS(action_repeat=2, physics_dt=1 / 120), step_count=0,
              finger_ids=[7, 8], action_space=NS(low=[.3, -.45, .032, .008], high=[.7, .17, .65, .04]))

    def step(command):
        actions.append(command)
        task.step_count += 2
        return obs, 0., False, False, {"private": object()}

    task.step = step
    monkeypatch.setattr(adapter, "diagnostics", lambda *_: {})
    monkeypatch.setattr(upstream, "protocol_sha256", lambda *_: "offline")
    result = blind.probe(task, spec, obs, tmp_path, run.write)
    assert result["policy_physics_step_delta"] == 4
    np.testing.assert_allclose(actions, [[.4, 0, .1, .04], [.4, 0, .1002, .04]])
    assert sorted(p.name for p in tmp_path.glob("initial_*.png")) == [
        "initial_panel.png", "initial_tactile_left.png", "initial_tactile_right.png"]
    task.camera = object()
    with pytest.raises(RuntimeError, match="camera"):
        blind.probe(task, spec, obs, tmp_path, run.write)


def test_piano_requires_rgb_and_index_gel(roots):
    spec = profile.binding(profile.PIANO)
    with pytest.raises(ValueError, match="tactile sensors"):
        run.preflight(NS(benchmark=profile.NAME, task=profile.PIANO, variant=None, backend="smoke",
                         reference=None, evaluation_case=None, icl_mode="vision"))
    with pytest.raises(ValueError, match="ICL mode"):
        observations.resolve_mode(spec, "tactile_only")
    gel = image(240, 320)
    with pytest.raises(ValueError, match="sensors"):
        adapter.check_frames({"tactile_index": gel}, spec)
    with pytest.raises(ValueError, match="blank head"):
        adapter.check_frames({"head": np.zeros((640, 960, 3), np.uint8), "tactile_index": gel}, spec)
    with pytest.raises(ValueError, match="sensors"):
        adapter.check_frames({"head": image(640, 960), "tactile_left": gel, "tactile_right": gel}, spec)


def test_piano_loads_gel_profile_and_phrase_before_construction(roots, tmp_path, monkeypatch):
    spec = profile.binding(profile.PIANO)
    for source in profile.sources(spec):
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
    module_file, config = profile.sources(spec)[:2]
    module_file.write_text("class Task: pass\nclass TaskCfg: pass\n")
    base = "tactile: true\ntactile_image_width: 320\naction_repeat: 8\nepisode_seconds: 180\n"
    for var in ("SHADOW_HAND_USD", "PANDA_USD"):
        monkeypatch.delenv(var, raising=False)
    config.write_text(base + "tactile_sensor: digit\n")
    with pytest.raises(ValueError, match="GelSight"):
        profile.check_installation(spec)
    config.write_text(base + "tactile_sensor: gsmini\n")

    def make_sequence(count, pool, rng, holds):
        return NS(midi=tuple(rng.choice(pool, size=count)),
                  dynamics=tuple(rng.choice(("light", "heavy"), size=count)), holds=(holds,) * count)

    def construct(cfg, render_mode):
        assert render_mode == "rgb_array" and cfg.record_video
        assert cfg.tactile and cfg.tactile_sensor == "gsmini"
        assert cfg.piano_notes == [62, 60, 69, 65, 69, 62]
        assert cfg.piano_dynamics == ["heavy", "heavy", "light", "heavy", "heavy", "heavy"]
        assert cfg.piano_hold_seconds == [0.12] * 6
        seq = NS(midi=tuple(cfg.piano_notes), dynamics=tuple(cfg.piano_dynamics),
                 holds=tuple(cfg.piano_hold_seconds))
        return NS(sequence=seq, reset=lambda seed: (piano_obs(), {}), cfg=cfg)

    monkeypatch.setitem(sys.modules, "envs._piano_sequence", NS(make_sequence=make_sequence))
    monkeypatch.setattr(adapter, "launch", lambda _: object())
    module = NS(TaskCfg=lambda **kw: NS(**kw, physics_dt=1 / 240), Task=construct)
    monkeypatch.setattr(adapter, "native_module", lambda _: module)
    aimed = []
    monkeypatch.setattr(piano, "_aim_camera", aimed.append)
    _, task, _ = piano.create(tmp_path, spec, 1000000, "")
    assert aimed == [task]


@pytest.mark.parametrize("name", profile.TASKS)
def test_smoke_artifacts_are_not_formal_results(roots, tmp_path, monkeypatch, name):
    from tactalent.roboicl import calibration, controller, checkpoint
    from tactalent.utils import storage

    monkeypatch.setattr(storage, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "protocol_sha256", lambda spec: "offline")
    monkeypatch.setattr(upstream, "protocol_sha256", lambda spec: "offline")
    monkeypatch.setattr(adapter, "diagnostics", lambda *_: {})
    spec = profile.binding(name)
    args = NS(backend="smoke", output=tmp_path / name, seed=1000000, kit_args="")
    app = NS(close=lambda: None)
    task = NS(close=lambda: None, clean_cache=lambda **kw: None, step_count=30,
              eval_success=False, plan_success=True, take_action_cnt=0,
              instruction=profile.INSTRUCTION_FALLBACKS[name], check_early_stop=lambda: False,
              cfg=NS(step_lim=profile.TASKS[name], sim=NS(dt=1 / 120)))
    if name == profile.BLIND:
        task.camera, task.finger_ids = None, [7, 8]
        task.cfg.action_repeat, task.cfg.physics_dt = 2, 1 / 120
        task.action_space = NS(low=[.3, -.45, .032, .008], high=[.7, .17, .65, .04])

        def step(command):
            task.step_count += 2
            return balls_obs(), 0., False, False, {}

        task.step = step
        monkeypatch.setattr(blind, "create", lambda *_: (app, task, balls_obs()))
    elif name == profile.PIANO:
        task.cfg.action_repeat, task.cfg.physics_dt = 8, 1 / 240
        task.action_space = NS(low=[-.01, -.32, -.006, 0.], high=[.09, .26, .05, .5])
        task.sequence = NS(as_dict=lambda: {"midi": [62, 60, 69, 65, 69, 62]})
        task._action_state = lambda: [0., -.09, .03, .01]
        frames, commands = [], []

        def render():
            frames.append(task.step_count)
            return image(640, 960)

        def step(command):
            commands.append(command)
            task.step_count += 8
            return piano_obs(), 0., False, False, {"score": object()}

        task.render, task.step = render, step
        monkeypatch.setattr(piano, "create", lambda *_: (app, task, piano_obs()))
    else:
        state = dict(arm_joint_state=[0.] * 7, ee_joint_state=[.5], ee_pose=[.4, 0, .1, 1, 0, 0, 0])
        images = {c: image(270, 480) for c in spec["cameras"]}
        images.update({t: image(240, 320) for t in observations.TACTILE_NAMES})
        monkeypatch.setattr(run, "create", lambda *a, **k: (app, task))
        monkeypatch.setattr(run, "read", lambda *_: (state, images))
        monkeypatch.setattr(calibration, "verify", lambda *_: {})
        monkeypatch.setattr(checkpoint, "Checkpoints", lambda *_: NS(save=lambda: None, close=lambda _: None))

        def apply(qpos, command):
            task.step_count += 2
            task.take_action_cnt += 1
            return True

        monkeypatch.setattr(controller, "Controller", lambda *_: NS(
            fk_audit={}, last_result={}, tracking=controller.tracking_receipt,
            plan=lambda cmd: (None, None), apply=apply))

    assert run.run(args, spec, None) == 0
    result = json.loads((args.output / "result.json").read_text())
    assert result["status"] == "smoke_passed"
    assert result["native_success"] is None and result["formal_evaluation"] is False
    assert result["api_calls"] == 0
    assert result["policy_physics_step_delta"] == (16 if name == profile.PIANO else 4)
    if name == profile.PIANO:
        assert frames == [30, 38, 46]
        np.testing.assert_allclose(commands, [[0., -.09, .03, .01], [0., -.09, .0302, .01]])
        info = json.loads((args.output / "runtime.json").read_text())
        assert info["model_cameras"] == ["head"]
        assert info["model_images"] == ["head", "tactile_index"]
        assert info["control_frequency_hz"] == 30
        assert info["panel_size_wh"] == [960, 880]
        assert sorted(p.name for p in args.output.glob("initial_*.png")) == [
            "initial_head.png", "initial_panel.png", "initial_tactile_index.png"]
    assert result["commands"] == 2
    assert (args.output / "initial_panel.png").is_file()
    assert len(json.loads((args.output / "smoke_receipts.json").read_text())) == 2


def test_direct_admission(roots, monkeypatch):
    _, env = runtime.child_environment(
        profile.NAME, 2, task="weight_classify", backend="direct",
        environment=dict(roots, ASTRA_API_KEY="test-only", https_proxy="proxy",
                         HTTP_PROXY="proxy", ASTRA_API_PROXY_URL="proxy"),
    )
    assert env["ASTRA_API_KEY"] == "test-only" and env["ASTRA_NETWORK_MODE"] == "direct"
    assert not {"HTTP_PROXY", "https_proxy", "ASTRA_API_PROXY_URL"} & env.keys()
    args = NS(benchmark=profile.NAME, task="weight_classify", variant=None, backend="direct",
              reference=None, evaluation_case=None, seed=1000000, max_requests=0, dry_run=True)
    with pytest.raises(ValueError, match="positive"):
        run.preflight(args)
    args.max_requests = 2
    args.reference = "forbidden"
    with pytest.raises(ValueError, match="references"):
        run.preflight(args)
    args.reference, args.dry_run = None, False
    monkeypatch.delenv("ASTRA_API_KEY", raising=False)
    monkeypatch.setenv("ASTRA_API_ENDPOINT", "https://example.invalid/v1/responses")
    with pytest.raises(ValueError, match="KEY"):
        run.preflight(args)


@pytest.fixture
def responses(monkeypatch):
    import urllib.request
    from io import BytesIO

    for key in ("ASTRA_NETWORK_MODE", "ASTRA_HARNESS_CONFIG", "ASTRA_REASONING_EFFORT",
                "ASTRA_LOG_DIR", "ASTRA_ENDPOINT", "ASTRA_OMIT_MAX_OUTPUT_TOKENS",
                "ASTRA_DEMO_MANIFEST", "ASTRA_API_MODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASTRA_STREAM", "1")
    monkeypatch.setenv("ASTRA_API_KEY", "offline-only-key")
    monkeypatch.setenv("ASTRA_API_ENDPOINT", "https://example.invalid/v1/responses")
    wire = NS(payloads=[], rows=[])

    def respond(request, timeout):
        assert request.full_url == "https://example.invalid/v1/responses"
        payload = json.loads(request.data)
        wire.payloads.append(payload)
        rows = wire.rows.pop(0)
        call = dict(type="function_call", name="act", call_id=f"c{len(wire.payloads)}",
                    arguments=json.dumps(dict(actions=rows, execution_note="probe")))
        reply = dict(output=[call], status="completed", usage=dict(input_tokens=7, output_tokens=3))
        if len(wire.payloads) == 1:
            assert payload["stream"]
            event = dict(type="response.completed", response=reply)
            stream = BytesIO(("data: " + json.dumps(event) + "\n\n").encode())
            stream.headers = {"Content-Type": "text/event-stream"}
            return stream
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: NS(open=respond))
    return wire


@pytest.mark.parametrize("name", list(profile.TASKS) + ["invalid", "rejection", "terminal"])
def test_closed_loop(roots, tmp_path, monkeypatch, responses, name):
    from tactalent.roboicl import calibration, controller
    from tactalent.utils import storage

    monkeypatch.setattr(storage, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "protocol_sha256", lambda spec: "mock")
    from tactalent.benchmarks.touchmembench import direct

    monkeypatch.setattr(direct, "protocol_sha256", lambda spec: "mock")
    monkeypatch.setattr(adapter, "diagnostics", lambda *_: {})
    spec = profile.binding(name if name in profile.TASKS else "weight_classify")
    h = profile.HORIZONS[spec["task"]]
    args = NS(backend="direct", output=tmp_path / "out", seed=1000000, kit_args="", max_requests=2)
    app = NS(close=lambda: None)
    task = NS(close=lambda: None, clean_cache=lambda **kw: None, step_count=30,
              eval_success=False, plan_success=True, take_action_cnt=0, metadata={"private": 99},
              instruction=profile.INSTRUCTION_FALLBACKS[spec["task"]], check_early_stop=lambda: False,
              cfg=NS(step_lim=spec["native_action_limit"], sim=NS(dt=1 / 120)))
    executed = []
    if spec["standalone_gym"]:
        piano_task = name == profile.PIANO
        task.cfg.action_repeat = 8 if piano_task else 2
        task.cfg.physics_dt = spec["native_dt"]
        if piano_task:
            task.action_space = NS(low=[-.01, -.32, -.006, 0.], high=[.09, .26, .05, .5])
            task.sequence = NS(as_dict=lambda: dict(notes=["E4"], dynamics=["heavy"],
                                                    hold_seconds=[.12], private="secret"))
            task._action_state = lambda: [0., -.09, .03, .01]
            task.render = lambda: image(640, 960)
            gym, observe, row = piano, piano_obs, [0., -.09, .03, .01]
        else:
            task.camera, task.finger_ids = None, [7, 8]
            task.cfg.collect_all, task.cfg.target_class = False, "textured"
            task.action_space = NS(low=[.3, -.45, .032, .008], high=[.7, .17, .65, .04])
            gym, observe, row = blind, balls_obs, [.4, 0., .1, .04]

        def step(command):
            executed.append(command)
            done = len(executed) == h + 1
            task.step_count += 1 if done else task.cfg.action_repeat
            return observe(), 8., done, False, dict(success=piano_task, private=99)

        task.step = step
        monkeypatch.setattr(gym, "create", lambda *_: (app, task, observe()))
    else:
        def read(*args):
            state = dict(arm_joint_state=[0.] * 7, ee_joint_state=[.5], private=99,
                         ee_pose=[.4, 0, .1 + len(executed) * .0005, 1, 0, 0, 0])
            images = {c: image(270, 480) for c in spec["cameras"]}
            images.update({t: image(240, 320) for t in observations.TACTILE_NAMES})
            images["head"][:12, :12] = len(executed) * 10
            return state, images

        def apply(qpos, command):
            executed.append(command)
            task.step_count += 2
            task.take_action_cnt += 1
            task.eval_success = name == "terminal"
            return True

        def plan(command, limit):
            if name == "rejection" and len(responses.payloads) == 1:
                return None, {"reason": "IK rejected"}
            return [0.] * 8, None

        robot = NS(fk_audit={}, plan=plan, apply=apply, last_result={"private": 99},
                   tracking=controller.tracking_receipt)
        monkeypatch.setattr(run, "create", lambda *a, **k: (app, task))
        monkeypatch.setattr(run, "read", read)
        monkeypatch.setattr(calibration, "verify", lambda *_: dict(
            shape=[270, 480, 3], intrinsic_matrix=np.eye(3).tolist(),
            camera_to_environment=np.eye(4).tolist()))
        monkeypatch.setattr(controller, "Controller", lambda *_: robot)
        row = [0., 0., .001, 0., 0., 0., .5]
    responses.rows = [[row] * h, [row] * h]
    if name == "invalid":
        responses.rows[0][-1] = [.5] * 7
    assert run.run(args, spec, None) == 0
    result = json.loads((args.output / "result.json").read_text())
    assert not result["formal_evaluation"] and result["shots"] == 0
    requests = responses.payloads
    assert result["api_calls"] == len(requests) == (1 if name == "terminal" else 2)
    assert result["reported_tokens"] == 10 * len(requests)
    assert (args.output / "api_usage.json").exists()
    assert result["commands"] == len(executed)
    for payload in requests:
        assert "private" not in json.dumps(payload)
        assert "offline-only-key" not in json.dumps(payload)
        assert payload["tool_choice"]["name"] == "act" and not payload["store"]
        assert payload["model"] == "gpt-6-astra" and payload["reasoning"]["effort"] == "xhigh"
        actions = payload["tools"][0]["parameters"]["properties"]["actions"]
        assert actions["minItems"] == actions["maxItems"] == h
        assert actions["items"]["maxItems"] == len(row)
    if name == "terminal":
        assert result["native_success"] and len(executed) == 1
        return
    receipt = next(m for m in requests[1]["input"] if m.get("type") == "function_call_output")
    assert receipt["call_id"] == "c1"
    if name in ("invalid", "rejection"):
        assert len(executed) == h and json.loads(receipt["output"])["executed_steps"] == 0
        return
    assert json.loads(receipt["output"])["executed_steps"] == h
    assert f'"observation_step": {h}' in requests[1]["input"][-1]["content"][0]["text"]
    if spec["standalone_gym"]:
        assert len(executed) == h + 1 and result["native_success"] is piano_task
        assert result["policy_physics_step_delta"] == h * task.cfg.action_repeat + 1
        if piano_task:
            assert "E4" in json.dumps(requests[0]["input"])
        else:
            assert "head" not in json.dumps(requests[0]["input"])
    else:
        assert len(executed) == 2 * h
        assert executed[h]["ee_pose"][2] == pytest.approx(.1 + h * .0005 + .001)
        assert result["native_success"] is None and result["termination"] == "request_limit"
        assert result["policy_physics_step_delta"] == 4 * h
        assert (requests[0]["input"][-1]["content"][1]["image_url"]
                != requests[1]["input"][-1]["content"][1]["image_url"])


def test_direct_gym_bounds_and_feedback(roots, tmp_path, responses):
    from tactalent.benchmarks.touchmembench.direct import DirectModel

    space = NS(low=np.array([.3, -.45, .032, .008], np.float32),
               high=np.array([.7, .17, .65, .04], np.float32))
    spec = profile.binding(profile.BLIND)
    model = DirectModel(spec, tmp_path, 1, space=space)
    rows = [[.30, 0., .1, .04]] * profile.HORIZONS[profile.BLIND]
    assert len(model._convert_tensor(rows, {})) == len(rows)
    for bad in ([.2, 0., .1, .04], [.4, 0., .1, .05], [.4, np.nan, .1, .03],
                [.4, 0., .1, True], [.4] * 7):
        with pytest.raises(ValueError):
            model._convert_tensor([*rows[:-1], bad], {})
    images = observations.native_images(balls_obs(), spec)
    with pytest.raises(ValueError, match="robot observation"):
        model.update_native({"measured_pose": [0., np.inf, 0., 0.]}, images, 0, "goal", 12)
    assert not responses.payloads


def test_incomplete_response_dispatches_nothing(roots, tmp_path, monkeypatch, responses):
    import urllib.request
    from io import BytesIO
    from tactalent.benchmarks.touchmembench.direct import DirectModel
    from roboicl.policy.bounded_policy import RequestTransportError

    def interrupted(request, timeout):
        stream = BytesIO(b'data: {"type":"response.created"}\n\n')
        stream.headers = {"Content-Type": "text/event-stream"}
        return stream

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: NS(open=interrupted))
    spec = profile.binding(profile.BLIND)
    model = DirectModel(spec, tmp_path, 2, space=NS(
        low=[.30, -.45, .032, .008], high=[.70, .17, .65, .04]))
    images = observations.native_images(balls_obs(), spec)
    model.update_native({"measured_pose": [.4, 0., .1, .04]}, images, 0, "goal", 12)
    with pytest.raises(RequestTransportError):
        model.get_action()
    assert model.request_count == 1 and model.step == 0
    assert not model.pending and not model.ledger and not model.decisions
