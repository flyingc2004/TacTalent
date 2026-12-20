"""Blind box has native differential IK and no policy-view scene camera."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import adapter, profile
from ...roboicl.observations import native_images


def create(output, spec, seed, kit_args):
    app = adapter.launch(kit_args)
    task = None
    try:
        module = adapter.native_module(spec)
        settings = profile.check_installation(spec)
        settings.update(seed=seed, device="cuda:0", record_video=False,
                        workspace=str(output / "native" / "world"))
        cfg = module.TaskCfg(**settings)
        if cfg.action_repeat != 2 or cfg.physics_dt != spec["native_dt"]:
            raise ValueError("Unexpected blind task control cadence")
        # The standalone Gym task constructs SimulationCfg internally. Scope the
        # headless PhysX query setting to its module during construction only.
        sim = SimpleNamespace(**vars(module.sim_utils))
        sim.SimulationCfg = partial(sim.SimulationCfg, enable_scene_query_support=True)
        with patch.object(module, "sim_utils", sim):
            task = module.Task(cfg)
        obs, _ = task.reset(seed=seed)
        return app, task, obs
    except Exception as exc:
        exc._roboicl_app, exc._roboicl_task = app, task
        raise


def read(task, obs, spec):
    state = np.asarray(obs["state"])
    target = np.asarray(obs["target_class"])
    if state.shape != (25,) or target.shape != (3,) or not np.isfinite(state).all():
        raise ValueError("Invalid native blind observation")
    # qpos[9], qvel[9], TCP xyz, orientation wxyz. Never include the observer view.
    pose = np.r_[state[-7:-4], state[task.finger_ids[0]]].astype(float)
    return pose, native_images(obs, spec)


def probe(task, spec, obs, output, write):
    if task.camera is not None:
        raise RuntimeError("Blind smoke must not construct an observer camera")
    return adapter.probe_gym(task, spec, obs, output, write, read,
                             public_target_class=np.asarray(obs["target_class"]).copy())
