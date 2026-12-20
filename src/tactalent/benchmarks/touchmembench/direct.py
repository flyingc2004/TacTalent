"""Zero-demonstration TouchMem control using the pinned Responses act dialogue."""

import json
import os
from unittest.mock import patch

import numpy as np

from . import adapter, profile
from ...roboicl.benchmarks import horizon_for_task, task_prompt
from ...roboicl.calibration import message
from ...roboicl.observations import image_names, input_contract, resolve_mode
from ...roboicl.policy import Model, official
from ...roboicl.upstream import protocol_sha256
from roboicl.policy.head_camera_prompt import calibration_conventions


def contract(spec, max_requests):
    if type(max_requests) is not int or max_requests <= 0:
        raise ValueError("Direct control requires a positive --max-requests")
    return dict(model="gpt-6-astra", effort="xhigh", shots=0, max_requests=max_requests,
                predict_horizon=horizon_for_task(spec), execute_horizon=horizon_for_task(spec),
                action_width=4 if spec["standalone_gym"] else 7)


def gym_instruction(spec, task):
    if spec["task"] == profile.PIANO:
        phrase = task.sequence.as_dict()
        return profile.INSTRUCTION_FALLBACKS[profile.PIANO] + " " + json.dumps({
            key: phrase[key] for key in ("notes", "dynamics", "hold_seconds")
        })
    if spec["task"] == profile.BLIND:
        if task.cfg.collect_all:
            return "Retrieve all the balls using touch alone and release them into the bowl."
        return f"Find the {task.cfg.target_class} ball using touch alone and release it into the bowl."
    raise ValueError("Expected a standalone Gym task")


class DirectModel(Model):
    def __init__(self, spec, output, limit, *, space=None, calibration=None):
        self.spec = spec
        self.cameras = tuple(spec["cameras"])
        self.icl_mode = resolve_mode(spec)
        self.live_calibration = calibration
        self.space = space
        settings = contract(spec, limit)
        if spec["standalone_gym"] != (space is not None):
            raise ValueError("Wrong TouchMem action interface")
        if space is not None:
            bounds = np.array([space.low, space.high], float)
            if (bounds.shape != (2, 4) or not np.isfinite(bounds).all()
                    or np.any(bounds[0] >= bounds[1])):
                raise ValueError("Expected bounded native four-dimensional actions")
        elif calibration is None:
            raise ValueError("Panda requires verified live camera calibration")
        os.environ["ASTRA_NETWORK_MODE"] = "direct"
        os.environ.pop("ASTRA_ENDPOINT", None)
        os.environ.pop("ASTRA_OMIT_MAX_OUTPUT_TOKENS", None)
        with patch.object(official, "CAMERAS", self.cameras or image_names(spec)):
            self._configure(output, settings["predict_horizon"], 12, train_result_observations=False,
                            include_head_calibration=calibration is not None,
                            max_transport_attempts=1, max_output_tokens=8192,
                            ik_continuity_guard=space is None)
        self.max_requests = settings["max_requests"]
        self.prompt = self.base_prompt = self._instruction()

    def _instruction(self):
        cfg = self.dialogue_config
        rate = 30 if self.spec["task"] == profile.PIANO else 60
        text = (
            f"Control the robot using exactly one act call with {cfg.predict_horizon} rows "
            f"per turn at {rate} Hz. Use the latest LIVE sensor panel (image_layout gives "
            "sensor rectangles in pixels), measured state and executed-action receipt. "
            "A discarded suffix never executed. Gaps omit history. Adjust after each observation. "
            "Use execution_note for a brief intent. No other tools or code. "
        )
        if self.space is not None:
            if self.spec["task"] == profile.PIANO:
                text += ("Use the fixed scene camera and index tactile RGB. Each row is "
                         "[wrist_x,wrist_y,wrist_z,index_flexion] in native wrist coordinates "
                         "(metres) and radians. ")
            else:
                text += ("There is no scene camera. Use left and right tactile RGB. Each row is "
                         "[tcp_x,tcp_y,tcp_z,per_jaw_opening] in world metres. ")
            return text + (
                "Rows are absolute targets in the same coordinates as measured_pose. "
                f"Lower and upper limits: {np.array([self.space.low, self.space.high], float).round(8).tolist()}."
            )
        return text + (
            "Control a single Franka Panda. Read head, wrist, left and right tactile RGB. "
            "ee_pose is panda_hand in world metres and quaternion [w,x,y,z]. "
            "Each row is [dx,dy,dz,rx,ry,rz,gripper]. Add world translation in metres "
            "and left-multiply by the world rotation-vector increment in radians. "
            "Start from the latest measured pose and accumulate from the preceding target. "
            f"Per-step norms at most {cfg.max_translation_m} m and {cfg.max_rotation_rad} rad. "
            f"IK rejects joint jumps above {cfg.max_joint_increment_rad} rad. "
            "Gripper is an absolute opening from 0 closed to 1 open. ee_joint_state is the "
            "commanded opening, not measured contact. " + calibration_conventions()["text"]
        )

    def _initialize(self):
        content = [{"type": "input_text", "text": task_prompt(self.spec, self.archive[0]["instruction"])}]
        if self.live_calibration is not None:
            content.append(message(self.live_calibration, "TEST_RUNTIME"))
        self.messages = [{"role": "user", "content": content}]
        self._start_dialogue()

    def _tools(self):
        tools = super()._tools()
        if self.space is not None:
            tools[0]["description"] = "Submit [T,4] absolute targets and receive sensor feedback."
            row = tools[0]["parameters"]["properties"]["actions"]["items"]
            row["minItems"] = row["maxItems"] = 4
        return tools

    def _convert_tensor(self, rows, state):
        if self.space is None:
            return super()._convert_tensor(rows, state)
        if (not isinstance(rows, list) or len(rows) != self.dialogue_config.predict_horizon
                or any(not isinstance(row, list) or len(row) != 4
                       or any(type(x) not in (int, float) for x in row) for row in rows)):
            raise ValueError("Expected the declared horizon of four-number rows")
        targets = np.asarray(rows, dtype=np.asarray(self.space.low).dtype)
        if (not np.isfinite(targets).all() or (targets < self.space.low).any()
                or (targets > self.space.high).any()):
            raise ValueError("Action outside native bounds")
        return targets.tolist()

    def _observed_state_safety_hold(self, reason):
        return None

    def get_action(self):
        return self._get_action_once(allow_correction=True) or []

    def update_native(self, state, images, *args, **kwargs):
        adapter.check_frames(images, self.spec)
        expected = ({"measured_pose": 4} if self.space is not None else
                    {"arm_joint_state": 7, "ee_joint_state": 1, "ee_pose": 7})
        public = {}
        for key, size in expected.items():
            value = np.asarray(state[key], dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid robot observation: {key}")
            public[key] = value.tolist()
        super().update_native(public, images, *args, **kwargs)


def outcome(success, stopped, horizon):
    if not stopped:
        return dict(status="incomplete", termination="request_limit", native_success=None)
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError("Native terminal observation missing success verdict")
    reason = "native_success" if success else "native_horizon" if horizon else "native_early_stop"
    return dict(status="success" if success else "failed", termination=reason,
                native_success=bool(success))


def drive_gym(task, gym, obs, model, output, result, write):
    spec = model.spec
    if spec["task"] == profile.BLIND and task.camera is not None:
        raise RuntimeError("Unexpected observer camera for blind retrieval")
    if getattr(task, "_done", False):
        raise RuntimeError("Native reset left no executable Gym action")
    start = int(task.step_count)
    maximum = spec["native_action_limit"]
    repeat = task.cfg.action_repeat
    goal = gym_instruction(spec, task)
    pose, images = gym.read(task, obs, spec)
    model.update_native({"measured_pose": pose}, images, 0, goal, maximum)
    write(output / "runtime.json", dict(
        binding=spec, protocol_sha256=protocol_sha256(spec), input_contract=input_contract(spec),
        task_prompt=task_prompt(spec, goal), model_images=list(images), action_repeat=repeat,
        control_frequency_hz=1 / (task.cfg.physics_dt * repeat), max_commands=maximum,
        **contract(spec, model.max_requests), **adapter.diagnostics(task, spec),
    ))
    success = None
    done = truncated = False
    while not (done or truncated) and model.step < maximum and model.request_count < model.max_requests:
        for target in model.get_action():
            before = task.step_count
            obs, _, done, truncated, info = task.step(target)
            count = task.step_count - before
            if not 1 <= count <= repeat or (count != repeat and not (done or truncated)):
                raise RuntimeError("Unexpected native physics cadence")
            pose, images = gym.read(task, obs, spec)
            model.update_native({"measured_pose": pose}, images, model.step + 1, goal, maximum,
                                target, {"target_error": (np.asarray(target) - pose).tolist()})
            result.update(commands=model.step, native_steps=model.step,
                          policy_native_action_delta=model.step,
                          policy_physics_step_delta=int(task.step_count) - start)
            if done or truncated or model.step == maximum:
                success = info.get("success")
                break
        write(output / "progress.json", dict(status="running", commands=model.step,
                                             api_calls=model.request_count))
    model.finalize()
    horizon = truncated or model.step == maximum
    result.update(outcome(success, done or horizon, horizon))
