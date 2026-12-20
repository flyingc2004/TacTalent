"""Shadow Hand piano: one fixed RGB view and the index GelSight Mini."""

from contextlib import nullcontext
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import adapter, profile
from ...roboicl.observations import native_images


def _aim_camera(task):
    import torch

    if getattr(task, "camera", None) is None:
        raise RuntimeError("Piano requires the native scene camera")
    # Same fixed view as the served task, centred on the requested phrase.
    y = np.mean([task.layout[m - 21].position[1] for m in task.sequence.midi])
    eye = [-0.58, 0.85, 0.66]
    target = [0.12, float(y), 0.095]
    task.camera.set_world_poses_from_view(
        torch.tensor([eye], device=task.cfg.device),
        torch.tensor([target], device=task.cfg.device),
    )
    # Refresh the RTX buffers after changing the camera pose, without a policy step.
    task._before_render()
    for _ in range(3):
        task.sim.render()


def create(output, spec, seed, kit_args):
    app = adapter.launch(kit_args)
    task = None
    try:
        module = adapter.native_module(spec)
        from envs._piano_sequence import make_sequence

        # Match the CaP-X six-note recipe; native reset must use the same draw.
        phrase = make_sequence(count=6, pool=(60, 62, 64, 65, 67, 69, 71),
                               rng=np.random.default_rng(seed + 7331), holds=0.12)
        world = output / "native" / "world"
        world.parent.mkdir(parents=True, exist_ok=True)
        settings = profile.check_installation(spec)
        # The camera only exists with record_video=True. The standalone Gym
        # task does not start a video writer or record a demonstration.
        settings.update(device="cuda:0", record_video=True, tactile_workspace=str(world),
                        piano_seed=seed, piano_notes=list(phrase.midi),
                        piano_dynamics=list(phrase.dynamics), piano_hold_seconds=list(phrase.holds))
        if os.environ.get("SHADOW_HAND_USD"):
            settings["hand_usd"] = str(Path(os.environ["SHADOW_HAND_USD"]).resolve())
        cfg = module.TaskCfg(**settings)
        if cfg.physics_dt != spec["native_dt"] or cfg.action_repeat != 8:
            raise ValueError("Unexpected piano control cadence")
        arm_override = nullcontext()
        if os.environ.get("PANDA_USD"):
            arm = module.FRANKA_PANDA_HIGH_PD_CFG.copy()
            arm.spawn.usd_path = str(Path(os.environ["PANDA_USD"]).resolve())
            arm_override = patch.object(module, "FRANKA_PANDA_HIGH_PD_CFG", arm)
        with arm_override:
            task = module.Task(cfg, render_mode="rgb_array")
        obs, _ = task.reset(seed=seed)
        if task.sequence != phrase:
            raise RuntimeError("Piano reset changed the requested phrase")
        _aim_camera(task)
        return app, task, obs
    except Exception as exc:
        exc._roboicl_app, exc._roboicl_task = app, task
        raise


def read(task, obs, spec):
    # The raw Gym state also contains key angles and scorer progress. Only
    # expose measured wrist xyz and index flexion, plus the two native images.
    pose = np.asarray(task._action_state(), dtype=float)
    frame = {"observation": {"head": {"rgb": task.render()}}, "tactile": obs["tactile"]}
    return pose, native_images(frame, spec)


def probe(task, spec, obs, output, write):
    return adapter.probe_gym(task, spec, obs, output, write, read,
                             public_phrase=task.sequence.as_dict())
