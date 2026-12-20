"""Reviewed TouchMem tasks. Importable without Isaac, CUDA or a benchmark checkout."""

import ast
import os
from pathlib import Path

import yaml

NAME = "TouchMemBench"
MATCH = "tactile_memory_match"
BLIND = "blind_pick_balls"
PIANO = "arm_shadow_piano"
GYM_TASKS = (BLIND, PIANO)
FORCE = ("bulb_tightening", "tension_strap")
TACEX_PACKAGES = ("tacex", "tacex_uipc", "tacex_assets", "tacex_tasks")
DEFAULT_ICL_MODE = "vision_tactile"
TACTILE_FIELD = "rgb"
TACTILE_SIZE_WH = ((320, 240),)

# Native command slots, not the number of high-level CaP-X calls. Force-task
# constructors replace TaskCfg.step_lim with policy seconds * 60 Hz.
TASKS = {
    "weight_classify": 300,
    "grasp_classify": 300,
    "hardness_classify": 300,
    MATCH: 500,
    "bulb_tightening": 10800,
    "tension_strap": 3600,
    BLIND: 14400,
    PIANO: 5400,
}
HORIZONS = {task: 5 for task in TASKS}
HORIZONS.update(grasp_classify=4, bulb_tightening=10, tension_strap=10, blind_pick_balls=10)
INSTRUCTION_FALLBACKS = {
    "weight_classify": "Place the light block on blue or the heavy block on yellow.",
    "grasp_classify": "Place the rough prism on orange or the smooth prism on green.",
    "hardness_classify": "Place the soft block on blue or the hard block on yellow.",
    MATCH: "Place the candidate matching the reference by touch on the pad.",
    "bulb_tightening": "Tighten the bulb to the required torque without damaging it.",
    "tension_strap": "Pull the strap to 12 N for 3 s, then 18 N for 3 s.",
    BLIND: "Retrieve the textured ball by touch and release it in the receiving tray.",
    PIANO: "Play the six requested notes with the index finger, observing dynamics, holds and releases.",
}
TASK_CONTEXTS = {name: {} for name in TASKS}
TASK_CONTEXT_SOURCE = {"source": "TouchMem-Bench public task instructions"}


def roots(task, env):
    if task not in TASKS:
        raise ValueError(f"Unsupported TouchMem-Bench task: {task}")
    key = "UNIVTAC_COMPOSABLE_ROOT" if task == MATCH else "ASTRA_TOUCHMEM_ROOT"
    if not env.get(key):
        raise ValueError(f"Set {key} for {task}")
    root = Path(env[key]).expanduser().resolve(strict=True)
    override = "ASTRA_COMPOSABLE_TACEX_ROOT" if task == MATCH else "ASTRA_TOUCHMEM_TACEX_ROOT"
    tacex = Path(env.get(override) or root / "third_party/TacEx").expanduser().resolve(strict=True)
    return root, tacex


def binding(task, variant=None):
    if variant is not None:
        raise ValueError("TouchMem-Bench does not support variants")
    root, tacex = roots(task, os.environ)
    config = task if task in (*FORCE, *GYM_TASKS) else "gelsight"
    if task == MATCH:
        config = "tactile_memory_match_composable_smoke"
    blind, piano = task == BLIND, task == PIANO
    control = {BLIND: "native_tcp_xyz_opening", PIANO: "native_wrist_xyz_index_flexion"}
    cameras = {BLIND: [], PIANO: ["head"]}
    return dict(
        benchmark=NAME, task=task, native_task=task, variant=None, root=str(root),
        tacex_root=str(tacex), task_config=config, sensor="gsmini",
        task_module=("env.tasks." if task in GYM_TASKS else "envs.") + task,
        standalone_gym=task in GYM_TASKS, cameras=cameras.get(task, ["head", "wrist"]),
        camera_size_wh=None if blind else [960, 640] if piano else [480, 270],
        control=control.get(task, "panda_qpos_ik"),
        tactile_fingers=["index"] if piano else ["left", "right"],
        tactile_size_wh=[640, 480] if blind else [320, 240],
        tactile_image="rgb_marker" if task in GYM_TASKS else "rgb",
        native_action_limit=TASKS[task], native_dt=1 / 240 if piano else 1 / 120,
        native_actions_per_command=1,
    )


def sources(spec):
    root = Path(spec["root"])
    files = [
        root / (spec["task_module"].replace(".", "/") + ".py"),
        root / "task_config" / (spec["task_config"] + ".yml"),
    ]
    if spec["task"] == PIANO:
        files.extend(root / "env/tasks" / name for name in (
            "shadow_piano.py", "single_finger_piano.py", "_index_tactile.py",
            "_uipc_keyboard.py", "_single_key_score.py",
        ))
        files.extend(root / "envs" / name for name in (
            "_piano.py", "_piano_sequence.py", "sensors/tactile.py",
        ))
    elif spec["task"] != BLIND:
        files.extend(root / "envs" / name for name in ("_base_task.py", "robot/robot.py"))
    if spec["task"] in FORCE:
        files.append(root / "envs/_force_task_utils.py")
    for name in TACEX_PACKAGES:
        files.append(Path(spec["tacex_root"]) / "source" / name / name / "__init__.py")
    return files


def check_installation(spec):
    files = sources(spec)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    classes = {n.name for n in ast.parse(files[0].read_text()).body if isinstance(n, ast.ClassDef)}
    if not {"Task", "TaskCfg"} <= classes:
        raise ValueError(f"Missing native task classes in {files[0]}")
    settings = yaml.safe_load(files[1].read_text())
    if spec["task"] == PIANO:
        if (settings.get("tactile") is not True or settings.get("tactile_sensor") != "gsmini"
                or settings.get("tactile_image_width") != spec["tactile_size_wh"][0]):
            raise ValueError("Piano requires the native GelSight Mini profile")
        if settings["action_repeat"] != 8 or settings["episode_seconds"] * 30 != TASKS[PIANO]:
            raise ValueError("Piano control cadence or time budget changed")
        for name in ("SHADOW_HAND_USD", "PANDA_USD"):
            if os.environ.get(name) and not Path(os.environ[name]).is_file():
                raise FileNotFoundError(f"Invalid local asset: {name}")
    elif spec["task"] == BLIND:
        if settings["episode_seconds"] * 60 != TASKS[BLIND]:
            raise ValueError("Blind task time budget changed")
        if settings["image_shape"] != [480, 640]:
            raise ValueError("Unexpected blind tactile resolution")
    elif settings["sensor_type"] != "gsmini" or settings["decimation"] != 1:
        raise ValueError("Expected gsmini and decimation=1")
    if spec["task"] in FORCE:
        params = settings["task_parameters"]
        for key in ("mesh_path", "calibration"):
            if params.get(key):
                (Path(spec["root"]) / params[key]).resolve(strict=True)
    return settings
