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
    with pytest.raises(ValueError, match="smoke-only"):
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
