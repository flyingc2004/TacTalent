"""Local, single-process TouchMem-Bench environment handoff for TacTalent."""

import importlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import profile


def launch(kit_args):
    from isaaclab.app import AppLauncher

    class SingleGPU(AppLauncher):
        def _resolve_device_settings(self, args):
            super()._resolve_device_settings(args)
            # CUDA sees one UUID as cuda:0. Kit's Vulkan index is physical.
            args.update(active_gpu=int(os.environ["GPU_ID"]), physics_gpu=0, multi_gpu=False)

    return SingleGPU(dict(
        headless=True, enable_cameras=True, livestream=0, device="cuda:0", kit_args=kit_args
    )).app


def native_module(spec):
    module = importlib.import_module(spec["task_module"])
    expected = profile.sources(spec)[0]
    if Path(module.__file__).resolve() != expected.resolve():
        raise RuntimeError(f"Wrong environment loaded: {module.__file__}, expected {expected}")
    return module


def diagnostics(task, spec):
    paths = {}
    root = Path(spec["tacex_root"]) / "source"
    for name in profile.TACEX_PACKAGES:
        # Don't import an unused task registry merely to resolve its path.
        module = importlib.util.find_spec(name)
        if module is None or not module.origin:
            raise RuntimeError(f"Missing TacEx package: {name}")
        path = Path(module.origin).resolve()
        if not path.is_relative_to((root / name).resolve()):
            raise RuntimeError(f"Wrong {name} runtime: {path}")
        paths[name] = str(path)
    if spec["task"] == profile.PIANO:
        if task.cfg.tactile_sensor != "gsmini" or task.tactile.physics_backend != "uipc":
            raise RuntimeError("Piano must use the native GelSight Mini / UIPC backend")
        pads = {"index": task.tactile.sensor}
    elif spec["task"] == profile.BLIND:
        pads = {s.name: s for s in task.physics.sensors}
    else:
        pads = task._tactile_manager.tactiles
    counts = {key: len(sensor.attachment.attachment_points_idx) for key, sensor in pads.items()}
    if len(counts) != len(spec["tactile_fingers"]) or not all(counts.values()):
        raise RuntimeError(f"Missing fingertip attachments: {counts}")
    return dict(sensor_attachment_points=counts, loaded_packages=paths,
                gpu_id=int(os.environ["GPU_ID"]), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"])


def check_frames(images, spec):
    expected = set(spec["cameras"]) | {"tactile_" + finger for finger in spec["tactile_fingers"]}
    if set(images) != expected:
        raise ValueError("Unexpected TouchMem-Bench sensors")
    for name, image in images.items():
        w, h = spec["camera_size_wh" if name in spec["cameras"] else "tactile_size_wh"]
        shape = (h, w, 3)
        if image.dtype != np.uint8 or image.shape != shape or image.max() == image.min():
            raise ValueError(f"Invalid or blank {name} RGB: {image.shape}, {image.dtype}")


def probe_gym(task, spec, obs, output, write, read, **public):
    """Both standalone tasks accept absolute xyz plus a task-specific fourth target."""
    from PIL import Image
    from ...roboicl.observations import input_contract, panel
    from ...roboicl.upstream import protocol_sha256

    def observe(frame):
        pose, images = read(task, frame, spec)
        if pose.shape != (4,) or not np.isfinite(pose).all():
            raise ValueError("Invalid native Gym action state")
        check_frames(images, spec)
        return pose, images

    pose, images = observe(obs)
    contract = input_contract(spec)
    canvas, layout = panel(images, spec["cameras"], contract["icl_mode"], spec)
    canvas.save(output / "initial_panel.png")
    for name, image in images.items():
        Image.fromarray(image).save(output / f"initial_{name}.png")
    write(output / "runtime.json", dict(
        binding=spec, protocol_sha256=protocol_sha256(spec), icl_mode=contract["icl_mode"],
        model_images=list(images), model_cameras=spec["cameras"], model_tactile=True,
        input_contract=contract, image_layout=layout, panel_size_wh=list(canvas.size),
        native_source_sizes_wh={k: list(v.shape[1::-1]) for k, v in images.items()},
        action_repeat=task.cfg.action_repeat,
        control_frequency_hz=1 / (task.cfg.physics_dt * task.cfg.action_repeat),
        **public, **diagnostics(task, spec),
    ))
    receipts = []
    measured = "measured_wrist" if spec["task"] == profile.PIANO else "measured_tcp"
    for dz in (0.0, 0.0002):
        command = pose.copy()
        command[2] += dz
        if not task.action_space.low[2] <= command[2] <= task.action_space.high[2]:
            raise RuntimeError("Smoke target exceeds the native z range")
        command = np.clip(command, task.action_space.low, task.action_space.high)
        before = task.step_count
        obs, _, done, truncated, _ = task.step(command)
        steps = task.step_count - before
        if done or truncated or steps != task.cfg.action_repeat:
            raise RuntimeError("Gym smoke terminated early or changed physics cadence")
        pose, _ = observe(obs)
        receipts.append({"command": command, measured: pose[:3], "physics_step_delta": steps})
    write(output / "smoke_receipts.json", receipts)
    return dict(status="smoke_passed", termination="integration_check", commands=len(receipts),
                policy_native_action_delta=len(receipts),
                policy_physics_step_delta=sum(r["physics_step_delta"] for r in receipts))


def configure(cfg, settings, spec, output, seed):
    # Use the same pre-move handoff as serving, not gelsight.yml's collection
    # settings or the calibration YAML's fixed identity pair.
    cfg.skip_pre_move = cfg.save_pre_move = False
    cfg.save_frequency = cfg.video_frequency = 0
    cfg.reset_time_limit = float(settings.get("reset_time_limit", 600))
    cfg.decimation = settings["decimation"]
    cfg.render_frequency = settings.get("render_frequency", 0)
    cfg.random_texture = False
    cfg.save_dir = Path(output) / "native"
    name = spec["task"]
    if name == "weight_classify":
        cfg.weight_label = "random"
    elif name == "hardness_classify":
        cfg.hardness_label = "random"
    elif name == profile.MATCH:
        cfg.record_tactile_timeline = False
    elif name in profile.FORCE:
        from envs._force_task_utils import prepare_force_task_config

        prepare_force_task_config(cfg, settings, profile.sources(spec)[1], seed=seed)


def compact_scene(native, cfg, seed):
    # Select only the three active meshes, then consume exactly the original
    # native RNG draw at reset so left/right placement is unchanged.
    sampling = SimpleNamespace(
        seed=seed, compact_fixed_pair_scene=False,
        identity_pair_schedule=cfg.identity_pair_schedule,
        reference_class_key=cfg.reference_class_key, distractor_class_key=cfg.distractor_class_key,
    )

    def draw(rng):
        return native._choose_identity_pair(SimpleNamespace(cfg=sampling, rng=rng))

    pair = draw(np.random.default_rng(seed))
    cfg.compact_fixed_pair_scene = True
    cfg.reference_class_key, cfg.distractor_class_key = pair

    class Compact(native):
        __module__ = native.__module__

        def _choose_identity_pair(self):
            if self.cfg.seed != seed or draw(self.rng) != pair:
                raise RuntimeError("Compact scene differs from native seed draw")
            return pair

    return Compact


def attach_strap_start(task):
    """Reproduce the public open-jaw approach used before the policy starts."""
    from envs.tension_strap import TAB_LOCAL_Z
    from envs.utils.transforms import Pose
    from tactalent.robot.transforms import orientation_error

    native = task.pre_move

    def approach():
        native()
        arm = task._robot_manager
        center = np.asarray(task.base) + [0, 0, TAB_LOCAL_Z]
        q = np.array(arm.get_gripper_center_pose().q)
        for dz, tag in ((0.05, "above_strap"), (0, "approach_strap")):
            if not task.plan_success:
                raise RuntimeError("Strap pre-move failed")
            pose = arm.gripper_center_to_ee(Pose(center + [0, 0, dz], q))
            task.move(task.atom.move_to_pose(pose), tag=tag, delay=False,
                      time_dilation_factor=min(1.0, 0.5 * task.motion_speed_scale))
        actual = arm.get_gripper_center_pose()
        if not (task.plan_success and np.linalg.norm(actual.p - center) <= 0.005
                and orientation_error(actual.q, q) <= np.deg2rad(5)):
            raise RuntimeError("Strap pre-move did not reach the handle")

    task.pre_move = approach


def head_mount(task):
    # The strap constructor replaces the inherited camera with a computed
    # mount. Read the resulting authored config, not the base class AST.
    from scipy.spatial.transform import Rotation

    head = next(c for c in task.cfg.cameras if c.name == "head")
    if head.offset.convention != "opengl":
        raise ValueError("Unexpected head mount convention")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(np.array(head.offset.rot)[[1, 2, 3, 0]]).as_matrix()
    transform[:3, 3] = head.offset.pos
    w, h = head.width, head.height
    f = w * head.spawn.focal_length / head.spawn.horizontal_aperture
    return dict(intrinsic_matrix=[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
                camera_to_environment=transform.tolist(), shape=[h, w, 3])
