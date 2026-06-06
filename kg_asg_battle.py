import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
from tqdm import trange

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from metadrive.envs.real_data_envs.waymo_env import WaymoEnv

from advgen.adv_generator import AdvGenerator
from control_algo import available_controller_names, build_ego_controller
from live_monitor import LocalWebMonitor

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAMPLE_DATA_DIR = os.path.join(PROJECT_ROOT, "sample_data", "raw_scenes_5")


def _argv_has_flag(argv, flag):
    return any(arg == flag or arg.startswith(flag + "=") for arg in argv[1:])


def apply_default_advgen_args(argv):
    inserted = []
    if not _argv_has_flag(argv, "--collision_expert_enabled"):
        inserted.append("--collision_expert_enabled")
    if not _argv_has_flag(argv, "--opponent_selector"):
        inserted.extend(["--opponent_selector", "ttc"])
    if not _argv_has_flag(argv, "--num_adversaries"):
        inserted.extend(["--num_adversaries", "3"])
    if not _argv_has_flag(argv, "--primary_support_enabled"):
        inserted.append("--primary_support_enabled")
    if not _argv_has_flag(argv, "--primary_support_stage"):
        inserted.extend(["--primary_support_stage", "3"])
    if not _argv_has_flag(argv, "--support_roles_enabled"):
        inserted.append("--support_roles_enabled")
    if not _argv_has_flag(argv, "--support_no_collision_constraint"):
        inserted.append("--support_no_collision_constraint")
    if not _argv_has_flag(argv, "--primary_only_collision_constraint"):
        inserted.append("--primary_only_collision_constraint")
    if not _argv_has_flag(argv, "--primary_support_fallback_enabled"):
        inserted.append("--primary_support_fallback_enabled")
    if not _argv_has_flag(argv, "--support_interaction_objective_enabled"):
        inserted.append("--support_interaction_objective_enabled")
    if not _argv_has_flag(argv, "--cuda_visible_device_num"):
        inserted.extend(["--cuda_visible_device_num", "1"])
    if not _argv_has_flag(argv, "--collision_expert_device_map"):
        inserted.extend(["--collision_expert_device_map", "auto"])
    llama_python = os.environ.get("KG_ASG_COLLISION_EXPERT_PYTHON", "")
    if (not _argv_has_flag(argv, "--collision_expert_python_bin")) and os.path.exists(llama_python):
        inserted.extend(["--collision_expert_python_bin", llama_python])
    if inserted:
        return [argv[0], *inserted, *argv[1:]]
    return argv


def sync_adv_generator_args(adv_generator, args):
    if getattr(args, "opponent_selector", None) in (None, "", "default"):
        args.opponent_selector = "ttc"
    args.collision_expert_enabled = bool(getattr(args, "collision_expert_enabled", True))
    args.num_adversaries = int(np.clip(int(getattr(args, "num_adversaries", 3)), 1, 3))
    args.primary_support_enabled = bool(getattr(args, "primary_support_enabled", True))
    args.primary_support_stage = int(getattr(args, "primary_support_stage", 3))
    args.support_roles_enabled = bool(getattr(args, "support_roles_enabled", True))
    args.support_no_collision_constraint = bool(getattr(args, "support_no_collision_constraint", True))
    args.primary_only_collision_constraint = bool(getattr(args, "primary_only_collision_constraint", True))
    args.primary_support_fallback_enabled = bool(getattr(args, "primary_support_fallback_enabled", True))
    args.support_interaction_objective_enabled = bool(getattr(args, "support_interaction_objective_enabled", True))

    for name in (
        "opponent_selector",
        "collision_expert_enabled",
        "num_adversaries",
        "primary_support_enabled",
        "primary_support_stage",
        "support_roles_enabled",
        "support_no_collision_constraint",
        "primary_only_collision_constraint",
        "primary_support_fallback_enabled",
        "support_interaction_objective_enabled",
        "cuda_visible_device_num",
        "collision_expert_device_map",
        "collision_expert_python_bin",
        "support_primary_overlap_weight",
        "support_primary_corridor_margin_m",
        "controller_conditioned_rerank_enabled",
        "controller_conditioned_profile",
        "controller_conditioned_rerank_weight",
        "controller_conditioned_escape_weight",
        "controller_conditioned_timing_weight",
        "controller_conditioned_topk",
        "closed_loop_feedback_repair_distance",
        "closed_loop_feedback_repair_extra_steps",
        "closed_loop_feedback_repair_max_scale",
        "closed_loop_terminal_nudge_enabled",
        "closed_loop_terminal_nudge_max_offset",
        "closed_loop_terminal_nudge_max_ratio",
        "closed_loop_terminal_nudge_extra_steps",
        "closed_loop_support_blocker_enabled",
        "closed_loop_support_blocker_weight",
        "closed_loop_support_blocker_target_distance",
        "disable_rule_constraints",
        "disable_roadway_candidate_filter",
        "disable_roadway_acceptance_constraint",
        "disable_other_vehicle_collision_constraint",
        "disable_physical_repair_bounds",
    ):
        if hasattr(args, name):
            setattr(adv_generator.args, name, getattr(args, name))


def build_selector_tag(args):
    selector = getattr(args, "opponent_selector", "default")
    if bool(getattr(args, "collision_expert_enabled", False)):
        tag = f"{selector}_colexpert_top{int(getattr(args, 'collision_expert_topk', 3))}_n{int(getattr(args, 'num_adversaries', 1))}"
        if bool(getattr(args, "primary_support_enabled", False)):
            tag += f"_ps{int(getattr(args, 'primary_support_stage', 0))}"
        if bool(getattr(args, "support_interaction_objective_enabled", False)):
            tag += "_supportint"
        if bool(getattr(args, "controller_conditioned_rerank_enabled", False)):
            tag += f"_ctrl{getattr(args, 'controller_conditioned_profile', 'generic')}"
        return tag
    if selector == "ttc":
        return f"ttc_top{int(getattr(args, 'ttc_topk', 6))}"
    return f"{selector}_baseline_n{int(getattr(args, 'num_adversaries', 1))}"


def build_run_tag(args, ego_strategy):
    return f"battle_{ego_strategy}_{build_selector_tag(args)}"


def build_dashboard(args, ego_strategy):
    run_tag = build_run_tag(args, ego_strategy)
    run_dir = os.path.join(
        os.path.dirname(__file__),
        "logs",
        f"{run_tag}_seed{args.seed if hasattr(args, 'seed') else 0}_{int(time.time())}",
    )
    media_dir = os.path.join(os.path.dirname(__file__), "tmp", "temp_file", run_tag)
    monitor = LocalWebMonitor(
        title="KG-ASG Battle Monitor",
        run_name=f"kg-asg-battle-{ego_strategy}-{build_selector_tag(args)}",
        run_dir=run_dir,
        media_dir=media_dir,
        host=args.dashboard_host,
        port=args.dashboard_port,
        max_points=args.dashboard_max_points,
        enabled=not args.disable_dashboard,
    )
    if not args.disable_dashboard:
        monitor.update_meta(
            ego_strategy=ego_strategy,
            run_tag=run_tag,
            total_scenarios=args.num_scenarios,
            data_directory=args.data_directory,
            opponent_selector=getattr(args, "opponent_selector", "default"),
            selector_tag=build_selector_tag(args),
            num_adversaries=getattr(args, "num_adversaries", 1),
            collision_expert_enabled=getattr(args, "collision_expert_enabled", False),
            collision_expert_topk=getattr(args, "collision_expert_topk", 3),
            primary_support_enabled=getattr(args, "primary_support_enabled", False),
            primary_support_stage=getattr(args, "primary_support_stage", 0),
            support_interaction_objective_enabled=getattr(args, "support_interaction_objective_enabled", False),
            support_primary_overlap_weight=getattr(args, "support_primary_overlap_weight", None),
            support_primary_corridor_margin_m=getattr(args, "support_primary_corridor_margin_m", None),
            ttc_topk=getattr(args, "ttc_topk", 6),
            ttc_eps=getattr(args, "ttc_eps", 0.1),
            media_dir=media_dir,
            frame_interval=args.dashboard_frame_interval,
            media_root=media_dir,
            force=True,
        )
        monitor.add_event(f"Battle dashboard initialized for ego strategy '{ego_strategy}'.", force=True)
    return monitor


def maybe_capture_frame(monitor, surface, args, caption, scene_index, frame_index, force=False):
    if monitor is None or surface is None or args.dashboard_frame_interval <= 0:
        return
    monitor.save_pygame_surface(
        surface,
        "latest_battle_scene.png",
        caption=caption,
        max_side=args.dashboard_image_size,
        force=force,
        scene_index=scene_index,
        frame_index=frame_index,
    )


def build_env(args):
    return WaymoEnv(
        {
            "reactive_traffic": False,
            "use_render": False,
            "data_directory": args.data_directory,
            "num_scenarios": args.num_scenarios,
            "force_reuse_object_name": True,
            "sequential_seed": True,
            "vehicle_config": dict(
                show_navi_mark=False,
                show_dest_mark=False,
                random_agent_model=False,
                lidar=dict(num_lasers=240, distance=50, num_others=4, gaussian_noise=0.0, dropout_prob=0.0),
                side_detector=dict(num_lasers=30),
                lane_line_detector=dict(num_lasers=12),
            ),
        }
    )


def clip_action(env, action):
    clipped = np.asarray(action, dtype=np.float32).reshape(-1)
    if clipped.shape[0] != env.action_space.shape[0]:
        raise ValueError(f"Unexpected action shape {clipped.shape}, expected {(env.action_space.shape[0],)}")
    return np.clip(clipped, env.action_space.low, env.action_space.high)


def current_crash_flag(env):
    vehicle = env.vehicle
    return bool(getattr(vehicle, "ego_crash_flag", False) or getattr(vehicle, "crash_vehicle", False))


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def _as_position2d(obj):
    try:
        return np.asarray(getattr(obj, "position", None), dtype=np.float32).reshape(-1)[:2]
    except Exception:
        return None


def init_controller_trace(save_samples=False):
    return {
        "save_samples": bool(save_samples),
        "samples": [],
        "initial_position": None,
        "last_position": None,
        "max_abs_steering": 0.0,
        "min_throttle": 1.0,
        "max_speed_kmh": 0.0,
        "min_speed_kmh": float("inf"),
        "max_position_displacement_m": 0.0,
        "min_adv_distance_m": None,
    }


def update_controller_trace(trace, env, action, adv_names=None, step=0):
    if trace is None:
        return
    vehicle = env.vehicle
    action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
    ego_pos = _as_position2d(vehicle)
    if ego_pos is not None and ego_pos.shape[0] == 2:
        if trace["initial_position"] is None:
            trace["initial_position"] = ego_pos.tolist()
        trace["last_position"] = ego_pos.tolist()
        initial_pos = np.asarray(trace["initial_position"], dtype=np.float32)
        trace["max_position_displacement_m"] = max(
            float(trace["max_position_displacement_m"]),
            float(np.linalg.norm(ego_pos - initial_pos)),
        )

    if action_arr.size > 0:
        trace["max_abs_steering"] = max(float(trace["max_abs_steering"]), float(abs(action_arr[0])))
    if action_arr.size > 1:
        trace["min_throttle"] = min(float(trace["min_throttle"]), float(action_arr[1]))

    speed_kmh = getattr(vehicle, "speed_km_h", None)
    if speed_kmh is None:
        try:
            speed_kmh = float(np.linalg.norm(np.asarray(getattr(vehicle, "velocity", [0.0, 0.0]))[:2]) * 3.6)
        except Exception:
            speed_kmh = 0.0
    speed_kmh = float(speed_kmh)
    trace["max_speed_kmh"] = max(float(trace["max_speed_kmh"]), speed_kmh)
    trace["min_speed_kmh"] = min(float(trace["min_speed_kmh"]), speed_kmh)

    min_adv_distance = None
    if adv_names and ego_pos is not None and ego_pos.shape[0] == 2:
        try:
            names = [name for name in adv_names if name is not None]
            objects = env.engine.get_objects(names) if names else {}
            iterable = objects.values() if isinstance(objects, dict) else objects
            for obj in iterable:
                adv_pos = _as_position2d(obj)
                if adv_pos is None or adv_pos.shape[0] != 2:
                    continue
                distance = float(np.linalg.norm(ego_pos - adv_pos))
                min_adv_distance = distance if min_adv_distance is None else min(min_adv_distance, distance)
        except Exception:
            min_adv_distance = None
    if min_adv_distance is not None:
        previous = trace.get("min_adv_distance_m")
        trace["min_adv_distance_m"] = min_adv_distance if previous is None else min(float(previous), min_adv_distance)

    if trace.get("save_samples"):
        trace["samples"].append(
            {
                "step": int(step),
                "action": action_arr.tolist(),
                "speed_kmh": speed_kmh,
                "position": ego_pos.tolist() if ego_pos is not None and ego_pos.shape[0] == 2 else None,
                "min_adv_distance_m": min_adv_distance,
            }
        )


def finalize_controller_trace(trace):
    if trace is None:
        return {}
    min_speed = trace.get("min_speed_kmh")
    if min_speed == float("inf"):
        min_speed = None
    speed_drop = None
    if min_speed is not None:
        speed_drop = float(trace.get("max_speed_kmh", 0.0)) - float(min_speed)

    min_adv_distance = trace.get("min_adv_distance_m")
    max_abs_steering = float(trace.get("max_abs_steering", 0.0))
    min_throttle = float(trace.get("min_throttle", 1.0))
    max_displacement = float(trace.get("max_position_displacement_m", 0.0))
    escape_mode = "stable_follow_or_timing_escape"
    if min_adv_distance is not None and float(min_adv_distance) <= 5.0:
        escape_mode = "near_miss_escape"
    elif speed_drop is not None and speed_drop >= 8.0 and min_throttle <= -0.15:
        escape_mode = "early_brake_escape"
    elif max_abs_steering >= 0.55:
        escape_mode = "steering_escape"
    elif max_displacement >= 5.0:
        escape_mode = "large_position_change_escape"

    result = {
        "initial_position": trace.get("initial_position"),
        "last_position": trace.get("last_position"),
        "max_abs_steering": max_abs_steering,
        "min_throttle": min_throttle,
        "max_speed_kmh": float(trace.get("max_speed_kmh", 0.0)),
        "min_speed_kmh": float(min_speed) if min_speed is not None else None,
        "speed_drop_kmh": float(speed_drop) if speed_drop is not None else None,
        "max_position_displacement_m": max_displacement,
        "min_adv_distance_m": float(min_adv_distance) if min_adv_distance is not None else None,
        "escape_mode": escape_mode,
    }
    if trace.get("save_samples"):
        result["samples"] = trace.get("samples", [])
    return result


def controller_trace_to_feedback_trajectory(trace):
    samples = (trace or {}).get("samples") or []
    positions = []
    for sample in samples:
        position = (sample or {}).get("position")
        if position is None:
            continue
        arr = np.asarray(position, dtype=np.float32).reshape(-1)
        if arr.shape[0] >= 2 and np.all(np.isfinite(arr[:2])):
            positions.append(arr[:2])
    if len(positions) < 2:
        return None
    return np.asarray(positions, dtype=np.float32)


def result_min_adv_distance(result):
    trace = (result or {}).get("controller_trace") or {}
    value = trace.get("min_adv_distance_m")
    if value is None:
        return float("inf")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def summarize_adv_result_for_retry(result):
    trace = (result or {}).get("controller_trace") or {}
    generate_info = (result or {}).get("generate_info") or {}
    return {
        "crash": bool((result or {}).get("crash", False)),
        "route_completion": (result or {}).get("route_completion"),
        "episode_steps": (result or {}).get("episode_steps"),
        "compute_time": (result or {}).get("compute_time"),
        "adv_names": (result or {}).get("adv_names"),
        "min_adv_distance_m": trace.get("min_adv_distance_m"),
        "escape_mode": trace.get("escape_mode"),
        "accepted_adversary_count": generate_info.get("accepted_adversary_count"),
        "selected_adv_agent": generate_info.get("selected_adv_agent") or generate_info.get("opponent_track_id"),
        "selected_by_controller_rerank": bool(generate_info.get("selected_by_controller_rerank", False)),
        "closed_loop_feedback_used": bool(generate_info.get("closed_loop_feedback_used", False)),
    }


def choose_closed_loop_retry_result(first_result, retry_result):
    if bool(retry_result.get("crash", False)) and not bool(first_result.get("crash", False)):
        return "retry", retry_result
    if bool(first_result.get("crash", False)):
        return "first_pass", first_result
    if result_min_adv_distance(retry_result) < result_min_adv_distance(first_result):
        return "retry", retry_result
    return "first_pass", first_result


def closed_loop_result_is_better(candidate_result, incumbent_result):
    if bool(candidate_result.get("crash", False)) and not bool(incumbent_result.get("crash", False)):
        return True
    if bool(incumbent_result.get("crash", False)):
        return False
    return result_min_adv_distance(candidate_result) < result_min_adv_distance(incumbent_result)


def closed_loop_retry_profile_for_failure(args, failure_type, trace=None, retry_round=1):
    if not bool(getattr(args, "closed_loop_branch_retry_enabled", True)):
        return {"enabled": False, "name": "disabled", "failure_type": failure_type, "args": {}}

    failure_type = str(failure_type or "timing_or_controller_escape")
    retry_round = max(1, int(retry_round or 1))
    if retry_round == 1:
        return {
            "enabled": True,
            "name": "baseline_feedback",
            "failure_type": failure_type,
            "reason": "Preserve the proven first closed-loop retry before trying stronger failure-specific branches.",
            "round_index": int(retry_round),
            "trace_escape_mode": (trace or {}).get("escape_mode"),
            "trace_min_adv_distance_m": (trace or {}).get("min_adv_distance_m"),
            "args": {},
        }

    round_gain = min(0.04 * (retry_round - 1), 0.16)
    trace = trace or {}

    def profile(name, reason, values):
        return {
            "enabled": True,
            "name": name,
            "failure_type": failure_type,
            "reason": reason,
            "round_index": int(retry_round),
            "trace_escape_mode": trace.get("escape_mode"),
            "trace_min_adv_distance_m": trace.get("min_adv_distance_m"),
            "args": values,
        }

    if failure_type == "near_miss_escape":
        return profile(
            "near_miss_push",
            "Close miss: expand feedback repair and nudge the selected primary farther into the controller trace.",
            {
                "closed_loop_feedback_repair_distance": 12.0 + 1.0 * (retry_round > 2),
                "closed_loop_feedback_repair_extra_steps": 30 + 4 * (retry_round - 1),
                "closed_loop_feedback_repair_max_scale": min(1.65, 1.50 + round_gain),
                "controller_conditioned_rerank_weight": 0.18 + round_gain,
                "controller_conditioned_escape_weight": 0.10,
                "controller_conditioned_timing_weight": 0.16 + 0.5 * round_gain,
                "controller_conditioned_topk": 12,
                "closed_loop_terminal_nudge_enabled": True,
                "closed_loop_terminal_nudge_max_offset": 3.4,
                "closed_loop_terminal_nudge_max_ratio": min(1.05, 0.85 + round_gain),
                "closed_loop_terminal_nudge_extra_steps": 18 + 2 * (retry_round - 2),
            },
        )

    if failure_type == "steering_escape":
        return profile(
            "steering_trap",
            "Ego escaped laterally: emphasize escape-space suppression without relaxing primary-only collision constraints.",
            {
                "closed_loop_feedback_repair_distance": 11.0,
                "closed_loop_feedback_repair_extra_steps": 28 + 4 * (retry_round - 1),
                "closed_loop_feedback_repair_max_scale": min(1.55, 1.42 + round_gain),
                "controller_conditioned_rerank_weight": 0.20 + round_gain,
                "controller_conditioned_escape_weight": 0.26 + round_gain,
                "controller_conditioned_timing_weight": 0.08,
                "controller_conditioned_topk": 16 if retry_round < 4 else 0,
                "support_interaction_guidance_weight": 0.32,
                "closed_loop_terminal_nudge_enabled": True,
                "closed_loop_terminal_nudge_max_offset": 3.8,
                "closed_loop_terminal_nudge_max_ratio": min(1.10, 0.90 + round_gain),
                "closed_loop_terminal_nudge_extra_steps": 16 + 2 * (retry_round - 2),
            },
        )

    if failure_type in {"timing_or_controller_escape", "large_position_change_escape"}:
        return profile(
            "timing_sync",
            "Conflict happened at the wrong time: prioritize candidates aligned with the controller response window.",
            {
                "closed_loop_feedback_repair_distance": 9.5,
                "closed_loop_feedback_repair_extra_steps": 34 + 4 * (retry_round - 1),
                "closed_loop_feedback_repair_max_scale": min(1.45, 1.30 + round_gain),
                "controller_conditioned_rerank_weight": 0.18 + 0.5 * round_gain,
                "controller_conditioned_escape_weight": 0.10,
                "controller_conditioned_timing_weight": 0.28 + round_gain,
                "controller_conditioned_topk": 16 if retry_round < 4 else 0,
                "closed_loop_terminal_nudge_enabled": True,
                "closed_loop_terminal_nudge_max_offset": 3.2,
                "closed_loop_terminal_nudge_max_ratio": min(0.95, 0.75 + round_gain),
                "closed_loop_terminal_nudge_extra_steps": 22 + 2 * (retry_round - 2),
            },
        )

    if failure_type == "early_brake_escape":
        return profile(
            "brake_delay_pressure",
            "Ego braked out of the conflict: favor later pressure with enough closing speed to reduce comfortable braking margin.",
            {
                "closed_loop_feedback_repair_distance": 10.5,
                "closed_loop_feedback_repair_extra_steps": 30 + 4 * (retry_round - 1),
                "closed_loop_feedback_repair_max_scale": min(1.52, 1.38 + round_gain),
                "controller_conditioned_rerank_weight": 0.20 + round_gain,
                "controller_conditioned_escape_weight": 0.16,
                "controller_conditioned_timing_weight": 0.22 + 0.5 * round_gain,
                "controller_conditioned_topk": 16,
                "closed_loop_terminal_nudge_enabled": True,
                "closed_loop_terminal_nudge_max_offset": 3.2,
                "closed_loop_terminal_nudge_max_ratio": min(0.95, 0.78 + round_gain),
                "closed_loop_terminal_nudge_extra_steps": 18 + 2 * (retry_round - 2),
            },
        )

    if (
        failure_type == "weak_collision_proxy"
        or failure_type == "no_accepted_adversary"
        or failure_type.startswith("generator_rejected_")
    ):
        return profile(
            "candidate_recovery",
            "Generator had no strong accepted conflict: broaden controller rerank search before giving up.",
            {
                "closed_loop_feedback_repair_distance": 12.0,
                "closed_loop_feedback_repair_extra_steps": 32 + 4 * (retry_round - 1),
                "closed_loop_feedback_repair_max_scale": min(1.58, 1.42 + round_gain),
                "controller_conditioned_rerank_weight": 0.24 + round_gain,
                "controller_conditioned_escape_weight": 0.18,
                "controller_conditioned_timing_weight": 0.18,
                "controller_conditioned_topk": 0,
                "closed_loop_terminal_nudge_enabled": True,
                "closed_loop_terminal_nudge_max_offset": 3.6,
                "closed_loop_terminal_nudge_max_ratio": min(1.05, 0.82 + round_gain),
                "closed_loop_terminal_nudge_extra_steps": 18 + 2 * (retry_round - 2),
            },
        )

    return profile(
        "balanced_feedback",
        "Fallback branch: keep a moderate mix of repair, escape suppression, and timing fit.",
        {
            "closed_loop_feedback_repair_distance": 10.0,
            "closed_loop_feedback_repair_extra_steps": 24 + 4 * (retry_round - 1),
            "closed_loop_feedback_repair_max_scale": min(1.45, 1.35 + round_gain),
            "controller_conditioned_rerank_weight": 0.18,
            "controller_conditioned_escape_weight": 0.12,
            "controller_conditioned_timing_weight": 0.14,
            "controller_conditioned_topk": 12,
        },
    )


def apply_closed_loop_retry_profile(args, adv_generator, retry_profile):
    values = dict((retry_profile or {}).get("args") or {})
    if not values:
        return lambda: None

    targets = []
    for target in (args, getattr(adv_generator, "args", None)):
        if target is None:
            continue
        if any(id(target) == id(existing) for existing in targets):
            continue
        targets.append(target)

    originals = []
    for target in targets:
        for name, value in values.items():
            if not hasattr(target, name):
                continue
            originals.append((target, name, getattr(target, name)))
            setattr(target, name, value)

    def restore():
        for target, name, value in reversed(originals):
            setattr(target, name, value)

    return restore


def set_adversarial_renderer(env, adv_names):
    renderer = getattr(env.engine, "_top_down_renderer", None)
    if renderer is not None and hasattr(renderer, "set_adv"):
        renderer.set_adv(adv_names)


def generate_adversarial_traffic(env, adv_generator, args):
    if int(getattr(args, "num_adversaries", 1)) > 1:
        adv_generator.generate_multi(env)
        adv_names = list(getattr(adv_generator, "adv_agents", []))
        adv_trajs = list(getattr(adv_generator, "adv_trajs", []))
        env.engine.traffic_manager.set_adv_info(adv_names, adv_trajs)
    else:
        adv_generator.generate()
        adv_name = getattr(adv_generator, "adv_agent", getattr(adv_generator, "adv_name", None))
        adv_names = [adv_name] if adv_name is not None else []
        env.engine.traffic_manager.set_adv_info(adv_name, getattr(adv_generator, "adv_traj", []))
    set_adversarial_renderer(env, adv_names)
    return adv_names


def run_raw_round(env, controller, adv_generator, args, monitor, scenario_index, extra_args, start_frame_index=0):
    state = env.reset(force_seed=scenario_index - 1)
    controller.reset(env, initial_observation=state)
    adv_generator.before_episode(env)

    saved_frame_index = start_frame_index + 1
    surface = env.render(**extra_args)
    maybe_capture_frame(
        monitor,
        surface,
        args,
        caption=f"Scenario {scenario_index} raw scene",
        scene_index=scenario_index,
        frame_index=saved_frame_index,
        force=True,
    )

    info = {}
    ep_timestep = 0
    controller_trace = init_controller_trace(save_samples=bool(getattr(args, "save_controller_trace", False)))
    while True:
        adv_generator.log_AV_history()
        action = clip_action(env, controller.act(env, observation=state))
        state, reward, done, info = env.step(action)
        ep_timestep += 1
        update_controller_trace(controller_trace, env, action, step=ep_timestep)
        crash = current_crash_flag(env)
        surface = env.render(**extra_args, text={"Replay": "Controller Raw Scenario"})
        if monitor is not None and args.dashboard_frame_interval > 0 and (
            ep_timestep == 1 or ep_timestep % args.dashboard_frame_interval == 0 or crash
        ):
            saved_frame_index += 1
            maybe_capture_frame(
                monitor,
                surface,
                args,
                caption=f"Scenario {scenario_index} raw replay | step {ep_timestep}",
                scene_index=scenario_index,
                frame_index=saved_frame_index,
                force=crash,
            )
            monitor.update_summary(current_scenario=scenario_index, phase="replay_raw_scene", episode_step=ep_timestep)
        if done or crash:
            adv_generator.after_episode()
            return {
                "crash": crash,
                "route_completion": float(info.get("route_completion", 0.0)),
                "episode_steps": ep_timestep,
                "next_frame_index": saved_frame_index,
                "controller_trace": finalize_controller_trace(controller_trace),
            }


def run_adversarial_round(
    env,
    controller,
    adv_generator,
    args,
    monitor,
    scenario_index,
    extra_args,
    start_frame_index=0,
    closed_loop_feedback_traj=None,
    pass_label="first_pass",
):
    state = env.reset(force_seed=scenario_index - 1)
    controller.reset(env, initial_observation=state)
    env.vehicle.ego_crash_flag = False
    feedback_applied = False
    if closed_loop_feedback_traj is not None and hasattr(adv_generator, "set_closed_loop_feedback_ego_traj"):
        feedback_applied = bool(adv_generator.set_closed_loop_feedback_ego_traj(closed_loop_feedback_traj))
    elif hasattr(adv_generator, "clear_closed_loop_feedback_ego_traj"):
        adv_generator.clear_closed_loop_feedback_ego_traj()
    adv_generator.before_episode(env)

    t0 = time.time()
    adv_names = generate_adversarial_traffic(env, adv_generator, args)
    compute_time = time.time() - t0
    current_generate_info = dict(getattr(adv_generator, "last_generate_info", {}) or {})
    if hasattr(adv_generator, "clear_closed_loop_feedback_ego_traj"):
        adv_generator.clear_closed_loop_feedback_ego_traj()
    current_generate_info["closed_loop_feedback_used"] = bool(feedback_applied)
    current_generate_info["closed_loop_pass_label"] = str(pass_label)

    saved_frame_index = start_frame_index + 1
    surface = env.render(**extra_args)
    maybe_capture_frame(
        monitor,
        surface,
        args,
        caption=f"Scenario {scenario_index} adversarial scene",
        scene_index=scenario_index,
        frame_index=saved_frame_index,
        force=True,
    )

    info = {}
    ep_timestep = 0
    controller_trace = init_controller_trace(
        save_samples=bool(getattr(args, "save_controller_trace", False) or getattr(args, "closed_loop_retry_enabled", False))
    )
    while True:
        action = clip_action(env, controller.act(env, observation=state))
        state, reward, done, info = env.step(action)
        ep_timestep += 1
        update_controller_trace(controller_trace, env, action, adv_names=adv_names, step=ep_timestep)
        crash = current_crash_flag(env)
        surface = env.render(**extra_args, text={"Generate": "Controller Adversarial Scenario"})
        if monitor is not None and (
            (args.dashboard_frame_interval > 0 and (ep_timestep == 1 or ep_timestep % args.dashboard_frame_interval == 0))
            or crash
        ):
            saved_frame_index += 1
            maybe_capture_frame(
                monitor,
                surface,
                args,
                caption=f"Scenario {scenario_index} adversarial replay | step {ep_timestep}",
                scene_index=scenario_index,
                frame_index=saved_frame_index,
                force=crash,
            )
            monitor.update_summary(current_scenario=scenario_index, phase="run_adversarial_scene", episode_step=ep_timestep)
        if done or crash:
            adv_generator.after_episode()
            return {
                "crash": crash,
                "route_completion": float(info.get("route_completion", 0.0)),
                "episode_steps": ep_timestep,
                "compute_time": compute_time,
                "next_frame_index": saved_frame_index,
                "adv_names": adv_names,
                "generate_info": current_generate_info,
                "controller_trace": finalize_controller_trace(controller_trace),
                "closed_loop_pass_label": str(pass_label),
            }


def _positive_mask(record, key, default=1.0):
    value = record.get(key, default)
    if value is None:
        value = default
    return float(value) > 0


def _support_collision_violation(record):
    primary_id = str(record.get("primary_opponent_id") or "")
    supports = {str(item) for item in (record.get("support_opponent_ids") or [])}
    if not supports:
        return False
    for item in record.get("multi_adversary_sequence") or []:
        track_id = str((item or {}).get("planned_track_id") or "")
        if track_id not in supports:
            continue
        if bool((item or {}).get("accepted", False)) and bool((item or {}).get("ego_conflict", False)):
            return True
        if (
            track_id != primary_id
            and bool((item or {}).get("accepted", False))
            and float((item or {}).get("selected_collision_proxy", 0.0) or 0.0) > 0.0
        ):
            return True
    return False


def _multi_collision_violation(record):
    colliders = []
    for item in record.get("multi_adversary_sequence") or []:
        if not bool((item or {}).get("accepted", False)):
            continue
        if bool((item or {}).get("ego_conflict", False)) or float((item or {}).get("selected_collision_proxy", 0.0) or 0.0) > 0.0:
            colliders.append(str((item or {}).get("planned_track_id") or ""))
    return len(set(colliders)) > 1


def _distribution(values):
    counts = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    total = max(len(values), 1)
    return {key: {"count": count, "rate": float(count / total)} for key, count in sorted(counts.items())}


def _retry_profile_distribution(scene_records):
    stats = {}
    for record in scene_records:
        for summary in record.get("closed_loop_retry_summaries") or []:
            profile = (summary or {}).get("retry_profile") or {}
            name = str(profile.get("name") or "unknown")
            item = stats.setdefault(name, {"attempt_count": 0, "crash_count": 0})
            item["attempt_count"] += 1
            item["crash_count"] += int(bool((summary or {}).get("crash", False)))
    for item in stats.values():
        item["crash_rate"] = float(item["crash_count"] / max(item["attempt_count"], 1))
    return dict(sorted(stats.items()))


def classify_closed_loop_failure(raw_result, adv_result):
    if bool(adv_result.get("crash", False)):
        return "closed_loop_crash"
    if bool(raw_result.get("crash", False)):
        return "raw_crash_without_adv_crash"

    info = adv_result.get("generate_info") or {}
    trace = adv_result.get("controller_trace") or {}
    min_adv_distance = trace.get("min_adv_distance_m")
    speed_drop = trace.get("speed_drop_kmh")
    min_throttle = trace.get("min_throttle")
    max_abs_steering = float(trace.get("max_abs_steering", 0.0) or 0.0)
    sequence = info.get("multi_adversary_sequence") or []
    sequence_has_collision_proxy = any(
        bool((item or {}).get("collision_proxy_any", False))
        or float((item or {}).get("selected_collision_proxy", 0.0) or 0.0) > 0.0
        for item in sequence
    )

    if min_adv_distance is not None and float(min_adv_distance) <= 5.0:
        return "near_miss_escape"
    if speed_drop is not None and float(speed_drop) >= 8.0 and min_throttle is not None and float(min_throttle) <= -0.15:
        return "early_brake_escape"
    if max_abs_steering >= 0.55:
        return "steering_escape"
    if int(info.get("accepted_adversary_count", 0) or 0) <= 0:
        return "no_accepted_adversary"
    if not bool(info.get("collision_proxy_any", False) or sequence_has_collision_proxy):
        return "weak_collision_proxy"

    rejected_reasons = []
    for item in sequence:
        reason = (item or {}).get("rejected_reason")
        if reason:
            rejected_reasons.append(str(reason))
    if rejected_reasons:
        return f"generator_rejected_{rejected_reasons[0]}"
    return "timing_or_controller_escape"


def make_scene_record(scenario_index, ego_strategy, raw_result=None, adv_result=None, error=None):
    raw_result = raw_result or {}
    adv_result = adv_result or {}
    generate_info = adv_result.get("generate_info") or {}
    sequence = generate_info.get("multi_adversary_sequence") or []
    accepted_sequence = [item for item in sequence if bool((item or {}).get("accepted", False))]
    primary_sequence = [item for item in accepted_sequence if bool((item or {}).get("is_primary_role", False))]
    selected_sequence_item = (primary_sequence or accepted_sequence or sequence or [{}])[0] or {}

    def _generated_value(key, default=None):
        value = generate_info.get(key, None)
        if value is None:
            value = selected_sequence_item.get(key, default)
        return value

    collision_proxy_any = generate_info.get("collision_proxy_any")
    if collision_proxy_any is None:
        collision_proxy_any = any(
            bool((item or {}).get("collision_proxy_any", False))
            or float((item or {}).get("selected_collision_proxy", 0.0) or 0.0) > 0.0
            for item in sequence
        )
    collision_proxy_values = [
        float((item or {}).get("collision_proxy_max", (item or {}).get("selected_collision_proxy", 0.0)) or 0.0)
        for item in sequence
    ]
    failure_type = "runtime_error" if error is not None else classify_closed_loop_failure(raw_result, adv_result)
    return {
        "scene_index": int(scenario_index),
        "scene_seed": int(scenario_index - 1),
        "ego_strategy": ego_strategy,
        "runtime_error": str(error) if error is not None else None,
        "raw_crash": bool(raw_result.get("crash", False)),
        "adv_crash": bool(adv_result.get("crash", False)),
        "incremental_crash": bool(adv_result.get("crash", False) and not raw_result.get("crash", False)),
        "raw_route_completion": raw_result.get("route_completion"),
        "adv_route_completion": adv_result.get("route_completion"),
        "raw_episode_steps": raw_result.get("episode_steps"),
        "adv_episode_steps": adv_result.get("episode_steps"),
        "compute_time_sec": adv_result.get("compute_time"),
        "failure_type": failure_type,
        "raw_controller_trace": raw_result.get("controller_trace"),
        "controller_trace": adv_result.get("controller_trace"),
        "controller_escape_mode": (adv_result.get("controller_trace") or {}).get("escape_mode"),
        "adv_names": adv_result.get("adv_names"),
        "closed_loop_retry_attempted": bool(adv_result.get("closed_loop_retry_attempted", False)),
        "closed_loop_retry_success": bool(adv_result.get("closed_loop_retry_success", False)),
        "closed_loop_retry_selected_pass": adv_result.get("closed_loop_retry_selected_pass"),
        "closed_loop_retry_rounds_requested": adv_result.get("closed_loop_retry_rounds_requested"),
        "closed_loop_retry_rounds_completed": adv_result.get("closed_loop_retry_rounds_completed"),
        "closed_loop_retry_skipped_reason": adv_result.get("closed_loop_retry_skipped_reason"),
        "closed_loop_retry_branch_enabled": adv_result.get("closed_loop_retry_branch_enabled"),
        "closed_loop_retry_selected_profile": adv_result.get("closed_loop_retry_selected_profile"),
        "closed_loop_first_pass_summary": adv_result.get("closed_loop_first_pass_summary"),
        "closed_loop_retry_summary": adv_result.get("closed_loop_retry_summary"),
        "closed_loop_retry_summaries": adv_result.get("closed_loop_retry_summaries"),
        "selected_adv_agent": generate_info.get("selected_adv_agent") or generate_info.get("opponent_track_id") or selected_sequence_item.get("planned_track_id"),
        "selected_adv_traj_id": _generated_value("selected_adv_traj_id"),
        "selected_adv_min_distance": _generated_value("selected_adv_min_distance"),
        "selected_legality_mask": _generated_value("selected_legality_mask"),
        "selected_signal_mask": _generated_value("selected_signal_mask"),
        "selected_collision_proxy": _generated_value("selected_collision_proxy"),
        "selected_collision_any": _generated_value("selected_collision_any"),
        "collision_proxy_any": bool(collision_proxy_any),
        "collision_proxy_max": generate_info.get("collision_proxy_max", max(collision_proxy_values) if collision_proxy_values else None),
        "collision_expert_enabled": bool(generate_info.get("collision_expert_enabled")),
        "accepted_adv_agents": generate_info.get("accepted_adv_agents"),
        "accepted_adversary_count": generate_info.get("accepted_adversary_count"),
        "planned_adversary_count": generate_info.get("planned_adversary_count"),
        "multi_adversary_sequence": generate_info.get("multi_adversary_sequence"),
        "scene_planning_info": generate_info.get("scene_planning_info"),
        "primary_support_enabled": bool(generate_info.get("primary_support_enabled")),
        "primary_support_stage": generate_info.get("primary_support_stage"),
        "primary_opponent_id": generate_info.get("primary_opponent_id"),
        "support_opponent_ids": generate_info.get("support_opponent_ids"),
        "role_assignments": generate_info.get("role_assignments"),
        "target_collision_mode": generate_info.get("target_collision_mode"),
        "conflict_window_sec": generate_info.get("conflict_window_sec"),
        "primary_support_schema_valid": generate_info.get("primary_support_schema_valid"),
        "primary_support_fallback_used": generate_info.get("primary_support_fallback_used"),
        "primary_support_fallback_reason": generate_info.get("primary_support_fallback_reason"),
        "primary_promotion_info": generate_info.get("primary_promotion_info"),
        "primary_collision_occurred": generate_info.get("primary_collision_occurred"),
        "support_collision_occurred": generate_info.get("support_collision_occurred"),
        "multiple_collision_occurred": generate_info.get("multiple_collision_occurred"),
        "no_collision_near_miss_occurred": generate_info.get("no_collision_near_miss_occurred"),
        "reverted_support_count": generate_info.get("reverted_support_count"),
        "suppressed_support_count": generate_info.get("suppressed_support_count"),
        "suppressed_nonprimary_collision_count": generate_info.get("suppressed_nonprimary_collision_count"),
        "controller_conditioned_rerank_enabled": bool(
            generate_info.get("controller_conditioned_rerank_enabled")
            or any(bool((item or {}).get("controller_conditioned_rerank_enabled", False)) for item in sequence)
        ),
        "controller_conditioned_profile": generate_info.get("controller_conditioned_profile") or selected_sequence_item.get("controller_conditioned_profile"),
        "selected_by_controller_rerank": bool(
            generate_info.get("selected_by_controller_rerank", False)
            or any(bool((item or {}).get("selected_by_controller_rerank", False)) for item in accepted_sequence)
        ),
        "base_adv_traj_id_before_controller_rerank": _generated_value("base_adv_traj_id_before_controller_rerank"),
        "selected_controller_rerank_score": _generated_value("selected_controller_rerank_score"),
        "closed_loop_feedback_used": bool(
            generate_info.get("closed_loop_feedback_used")
            or any(bool((item or {}).get("closed_loop_feedback_av_reference", {}).get("applied", False)) for item in sequence)
        ),
    }


def summarize_strategy(args, ego_strategy, scene_records, failed_scenarios, time_cost):
    completed = max(len(scene_records), 1)
    attack_count = sum(1 for record in scene_records if bool(record.get("adv_crash", False)))
    raw_crash_count = sum(1 for record in scene_records if bool(record.get("raw_crash", False)))
    incremental_count = sum(1 for record in scene_records if bool(record.get("incremental_crash", False)))
    compute_times = [float(record["compute_time_sec"]) for record in scene_records if record.get("compute_time_sec") is not None]
    raw_routes = [float(record["raw_route_completion"]) for record in scene_records if record.get("raw_route_completion") is not None]
    adv_routes = [float(record["adv_route_completion"]) for record in scene_records if record.get("adv_route_completion") is not None]
    selected_min_distances = [
        float(record["selected_adv_min_distance"])
        for record in scene_records
        if record.get("selected_adv_min_distance") is not None
    ]
    selected_collision_proxies = [
        float(record["selected_collision_proxy"])
        for record in scene_records
        if record.get("selected_collision_proxy") is not None
    ]
    support_records = [record for record in scene_records if record.get("primary_support_enabled")]
    controller_rerank_records = [record for record in scene_records if record.get("controller_conditioned_rerank_enabled")]
    retry_records = [record for record in scene_records if record.get("closed_loop_retry_attempted")]
    retry_round_counts = [
        int(record.get("closed_loop_retry_rounds_completed") or 0)
        for record in retry_records
    ]
    return {
        "ego_strategy": ego_strategy,
        "num_scenarios_requested": int(args.num_scenarios),
        "num_records": int(len(scene_records)),
        "failed_scenario_count": int(failed_scenarios),
        "attack_count": int(attack_count),
        "attack_success_rate": float(attack_count / completed),
        "raw_crash_count": int(raw_crash_count),
        "raw_crash_rate": float(raw_crash_count / completed),
        "incremental_attack_count": int(incremental_count),
        "incremental_attack_success_rate": float(incremental_count / completed),
        "avg_compute_time_sec": float(np.mean(compute_times)) if compute_times else float(time_cost / completed),
        "avg_raw_route_completion": float(np.mean(raw_routes)) if raw_routes else None,
        "avg_adv_route_completion": float(np.mean(adv_routes)) if adv_routes else None,
        "generated_collision_proxy_rate": float(np.mean([bool(r.get("collision_proxy_any")) for r in scene_records])) if scene_records else 0.0,
        "selected_collision_any_rate": float(np.mean([bool(r.get("selected_collision_any")) for r in scene_records])) if scene_records else 0.0,
        "legality_pass_rate": float(np.mean([_positive_mask(r, "selected_legality_mask", 1.0) for r in scene_records])) if scene_records else 0.0,
        "signal_pass_rate": float(np.mean([_positive_mask(r, "selected_signal_mask", 1.0) for r in scene_records])) if scene_records else 0.0,
        "avg_selected_min_distance": float(np.mean(selected_min_distances)) if selected_min_distances else None,
        "avg_selected_collision_proxy": float(np.mean(selected_collision_proxies)) if selected_collision_proxies else None,
        "support_collision_violation_rate": float(np.mean([_support_collision_violation(r) for r in support_records])) if support_records else None,
        "multi_collision_violation_rate": float(np.mean([_multi_collision_violation(r) for r in support_records])) if support_records else None,
        "controller_rerank_selected_rate": float(np.mean([bool(r.get("selected_by_controller_rerank")) for r in controller_rerank_records])) if controller_rerank_records else None,
        "closed_loop_retry_attempt_rate": float(len(retry_records) / max(len(scene_records), 1)),
        "closed_loop_retry_success_rate": float(np.mean([bool(r.get("closed_loop_retry_success")) for r in retry_records])) if retry_records else None,
        "closed_loop_retry_avg_rounds_completed": float(np.mean(retry_round_counts)) if retry_round_counts else None,
        "closed_loop_feedback_used_rate": float(np.mean([bool(r.get("closed_loop_feedback_used")) for r in scene_records])) if scene_records else 0.0,
        "closed_loop_retry_profile_distribution": _retry_profile_distribution(scene_records),
        "failure_type_distribution": _distribution([record.get("failure_type") for record in scene_records]),
        "controller_escape_mode_distribution": _distribution(
            [record.get("controller_escape_mode") for record in scene_records if record.get("controller_escape_mode") is not None]
        ),
        "scene_records": scene_records,
    }


def run_strategy(args, adv_generator, ego_strategy):
    requested_profile = getattr(args, "requested_controller_conditioned_profile", getattr(args, "controller_conditioned_profile", "generic"))
    if bool(getattr(args, "controller_conditioned_rerank_enabled", False)):
        if str(requested_profile).lower() in ("", "generic", "auto", "match_ego", "all"):
            args.controller_conditioned_profile = ego_strategy
        else:
            args.controller_conditioned_profile = requested_profile
        if hasattr(adv_generator, "args"):
            adv_generator.args.controller_conditioned_profile = args.controller_conditioned_profile

    controller = build_ego_controller(ego_strategy, seed=args.seed)
    adv_generator.reset_runtime_state()
    monitor = build_dashboard(args, ego_strategy)
    env = build_env(args)
    extra_args = dict(mode="top_down", film_size=(2200, 2200))

    attack_cnt = 0
    raw_crash_cnt = 0
    incremental_attack_cnt = 0
    failed_scenarios = 0
    time_cost = 0.0
    raw_route_completion_total = 0.0
    adv_route_completion_total = 0.0
    completed_scenarios = 0
    scene_records = []

    if monitor is not None:
        monitor.set_status(f"Initializing battle for ego strategy '{ego_strategy}'", force=True)
        monitor.update_summary(
            ego_strategy=ego_strategy,
            current_scenario=0,
            total_scenarios=args.num_scenarios,
            attack_success_rate=0.0,
            incremental_attack_success_rate=0.0,
            raw_crash_rate=0.0,
            avg_compute_time_sec=0.0,
            avg_raw_route_completion=0.0,
            avg_adv_route_completion=0.0,
            phase="startup",
            force=True,
        )

    pbar = trange(args.num_scenarios, desc=f"{ego_strategy}")
    try:
        for i in pbar:
            scenario_index = i + 1
            if monitor is not None:
                monitor.set_status(
                    f"Strategy {ego_strategy}: scenario {scenario_index}/{args.num_scenarios} raw replay",
                    force=True,
                )
                monitor.update_summary(
                    ego_strategy=ego_strategy,
                    current_scenario=scenario_index,
                    total_scenarios=args.num_scenarios,
                    phase="replay_raw_scene",
                    attack_success_rate=round(attack_cnt / max(i, 1), 3) if i > 0 else 0.0,
                    incremental_attack_success_rate=round(incremental_attack_cnt / max(i, 1), 3) if i > 0 else 0.0,
                    raw_crash_rate=round(raw_crash_cnt / max(i, 1), 3) if i > 0 else 0.0,
                    avg_compute_time_sec=round(time_cost / max(i, 1), 3) if i > 0 else 0.0,
                    force=True,
                )

            try:
                raw_result = {}
                adv_result = {}
                raw_result = run_raw_round(
                    env,
                    controller,
                    adv_generator,
                    args,
                    monitor,
                    scenario_index,
                    extra_args,
                    start_frame_index=0,
                )
                raw_crash_cnt += int(raw_result["crash"])
                raw_route_completion_total += raw_result["route_completion"]

                if monitor is not None:
                    monitor.set_status(
                        f"Strategy {ego_strategy}: scenario {scenario_index}/{args.num_scenarios} adversarial replay",
                        force=True,
                    )

                adv_result = run_adversarial_round(
                    env,
                    controller,
                    adv_generator,
                    args,
                    monitor,
                    scenario_index,
                    extra_args,
                    start_frame_index=raw_result["next_frame_index"],
                )
                if (
                    bool(getattr(args, "closed_loop_retry_enabled", False))
                    and not bool(adv_result.get("crash", False))
                    and (bool(getattr(args, "closed_loop_retry_on_raw_crash", False)) or not bool(raw_result.get("crash", False)))
                ):
                    first_pass_result = adv_result
                    best_result = adv_result
                    best_pass_label = "first_pass"
                    best_retry_profile = None
                    current_result = adv_result
                    retry_summaries = []
                    retry_skipped_reason = None
                    max_retry_rounds = max(1, int(getattr(args, "closed_loop_retry_rounds", 1) or 1))
                    total_compute_time = float(first_pass_result.get("compute_time", 0.0) or 0.0)

                    for retry_round in range(1, max_retry_rounds + 1):
                        if bool(current_result.get("crash", False)):
                            break
                        feedback_traj = controller_trace_to_feedback_trajectory(current_result.get("controller_trace"))
                        if feedback_traj is None:
                            retry_skipped_reason = "missing_controller_trace_samples"
                            break
                        pass_label = f"closed_loop_feedback_retry_{retry_round}"
                        retry_input_failure_type = classify_closed_loop_failure(raw_result, current_result)
                        retry_profile = closed_loop_retry_profile_for_failure(
                            args,
                            retry_input_failure_type,
                            trace=current_result.get("controller_trace"),
                            retry_round=retry_round,
                        )
                        if monitor is not None:
                            monitor.set_status(
                                f"Strategy {ego_strategy}: scenario {scenario_index}/{args.num_scenarios} "
                                f"closed-loop retry {retry_round}/{max_retry_rounds} [{retry_profile.get('name')}]",
                                force=True,
                            )
                        restore_retry_profile = apply_closed_loop_retry_profile(args, adv_generator, retry_profile)
                        try:
                            retry_result = run_adversarial_round(
                                env,
                                controller,
                                adv_generator,
                                args,
                                monitor,
                                scenario_index,
                                extra_args,
                                start_frame_index=current_result["next_frame_index"],
                                closed_loop_feedback_traj=feedback_traj,
                                pass_label=pass_label,
                            )
                        finally:
                            restore_retry_profile()
                        retry_result["closed_loop_retry_input_failure_type"] = retry_input_failure_type
                        retry_result["closed_loop_retry_profile"] = retry_profile
                        total_compute_time += float(retry_result.get("compute_time", 0.0) or 0.0)
                        retry_summary = summarize_adv_result_for_retry(retry_result)
                        retry_summary["round_index"] = int(retry_round)
                        retry_summary["pass_label"] = pass_label
                        retry_summary["input_failure_type"] = retry_input_failure_type
                        retry_summary["retry_profile"] = retry_profile
                        retry_summaries.append(retry_summary)
                        if closed_loop_result_is_better(retry_result, best_result):
                            best_result = retry_result
                            best_pass_label = pass_label
                            best_retry_profile = retry_profile
                        current_result = retry_result
                        if bool(retry_result.get("crash", False)):
                            break

                    if retry_summaries:
                        selected_result = dict(best_result)
                        selected_result["compute_time"] = total_compute_time
                        selected_result["closed_loop_retry_attempted"] = True
                        selected_result["closed_loop_retry_success"] = bool(
                            any(bool(summary.get("crash", False)) for summary in retry_summaries)
                            and not bool(first_pass_result.get("crash", False))
                        )
                        selected_result["closed_loop_retry_selected_pass"] = best_pass_label
                        selected_result["closed_loop_retry_branch_enabled"] = bool(
                            getattr(args, "closed_loop_branch_retry_enabled", True)
                        )
                        selected_result["closed_loop_retry_selected_profile"] = (
                            best_retry_profile if best_pass_label != "first_pass" else None
                        )
                        selected_result["closed_loop_retry_rounds_requested"] = int(max_retry_rounds)
                        selected_result["closed_loop_retry_rounds_completed"] = int(len(retry_summaries))
                        selected_result["closed_loop_retry_skipped_reason"] = retry_skipped_reason
                        selected_result["closed_loop_first_pass_summary"] = summarize_adv_result_for_retry(first_pass_result)
                        selected_result["closed_loop_retry_summary"] = retry_summaries[-1]
                        selected_result["closed_loop_retry_summaries"] = retry_summaries
                        adv_result = selected_result
                    else:
                        adv_result = dict(adv_result)
                        adv_result["closed_loop_retry_attempted"] = False
                        adv_result["closed_loop_retry_branch_enabled"] = bool(
                            getattr(args, "closed_loop_branch_retry_enabled", True)
                        )
                        adv_result["closed_loop_retry_rounds_requested"] = int(max_retry_rounds)
                        adv_result["closed_loop_retry_rounds_completed"] = 0
                        adv_result["closed_loop_retry_skipped_reason"] = retry_skipped_reason or "no_retry_round_completed"
            except Exception as error:
                failed_scenarios += 1
                error_traceback = traceback.format_exc()
                scene_records.append(
                    make_scene_record(
                        scenario_index,
                        ego_strategy,
                        raw_result=raw_result if "raw_result" in locals() else {},
                        adv_result=adv_result if "adv_result" in locals() else {},
                        error=error_traceback,
                    )
                )
                completed_scenarios = len(scene_records)
                if monitor is not None:
                    monitor.add_event(
                        f"Scenario {scenario_index} failed for strategy '{ego_strategy}': {error}",
                        force=True,
                    )
                    monitor.update_summary(
                        ego_strategy=ego_strategy,
                        current_scenario=scenario_index,
                        failed_scenario_count=failed_scenarios,
                        phase="scenario_failed",
                        force=True,
                    )
                pbar.write(f"[{ego_strategy}] scenario {scenario_index} failed: {error}\n{error_traceback}")
                continue

            attack_cnt += int(adv_result["crash"])
            incremental_attack_cnt += int(adv_result["crash"] and not raw_result["crash"])
            time_cost += adv_result["compute_time"]
            adv_route_completion_total += adv_result["route_completion"]
            scene_records.append(make_scene_record(scenario_index, ego_strategy, raw_result=raw_result, adv_result=adv_result))
            completed_scenarios = len(scene_records)

            attack_success_rate = attack_cnt / max(completed_scenarios, 1)
            incremental_attack_success_rate = incremental_attack_cnt / max(completed_scenarios, 1)
            raw_crash_rate = raw_crash_cnt / max(completed_scenarios, 1)
            avg_compute_time = time_cost / max(completed_scenarios, 1)
            avg_raw_route_completion = raw_route_completion_total / max(completed_scenarios, 1)
            avg_adv_route_completion = adv_route_completion_total / max(completed_scenarios, 1)

            pbar.set_postfix(
                attack_success_rate=attack_success_rate,
                raw_crash_rate=raw_crash_rate,
                avg_compute_time=avg_compute_time,
            )

            if monitor is not None:
                monitor.append_series("attack_success_rate", scenario_index, attack_success_rate)
                monitor.append_series("incremental_attack_success_rate", scenario_index, incremental_attack_success_rate)
                monitor.append_series("raw_crash_rate", scenario_index, raw_crash_rate)
                monitor.append_series("avg_compute_time_sec", scenario_index, avg_compute_time)
                monitor.append_series("avg_raw_route_completion", scenario_index, avg_raw_route_completion)
                monitor.append_series("avg_adv_route_completion", scenario_index, avg_adv_route_completion, force=True)
                monitor.update_summary(
                    ego_strategy=ego_strategy,
                    current_scenario=scenario_index,
                    total_scenarios=args.num_scenarios,
                    phase="scenario_complete",
                    raw_result="crash" if raw_result["crash"] else "safe",
                    adv_result="crash" if adv_result["crash"] else "safe",
                    attack_count=attack_cnt,
                    raw_crash_count=raw_crash_cnt,
                    incremental_attack_count=incremental_attack_cnt,
                    failed_scenario_count=failed_scenarios,
                    attack_success_rate=round(attack_success_rate, 3),
                    incremental_attack_success_rate=round(incremental_attack_success_rate, 3),
                    raw_crash_rate=round(raw_crash_rate, 3),
                    avg_compute_time_sec=round(avg_compute_time, 3),
                    avg_raw_route_completion=round(avg_raw_route_completion, 3),
                    avg_adv_route_completion=round(avg_adv_route_completion, 3),
                    force=True,
                )
                monitor.add_event(
                    f"Scenario {scenario_index} complete | strategy={ego_strategy} | raw={'crash' if raw_result['crash'] else 'safe'} | "
                    f"adv={'crash' if adv_result['crash'] else 'safe'} | attack_success_rate={attack_success_rate:.3f}",
                    force=True,
                )
    finally:
        env.close()
        if monitor is not None:
            completed = max(len(scene_records), 1)
            monitor.set_status(f"Battle finished for ego strategy '{ego_strategy}'", force=True)
            monitor.update_summary(
                ego_strategy=ego_strategy,
                current_scenario=completed_scenarios,
                total_scenarios=args.num_scenarios,
                phase="finished",
                attack_count=attack_cnt,
                raw_crash_count=raw_crash_cnt,
                incremental_attack_count=incremental_attack_cnt,
                failed_scenario_count=failed_scenarios,
                attack_success_rate=round(attack_cnt / completed, 3),
                incremental_attack_success_rate=round(incremental_attack_cnt / completed, 3),
                raw_crash_rate=round(raw_crash_cnt / completed, 3),
                avg_compute_time_sec=round(time_cost / completed, 3),
                avg_raw_route_completion=round(raw_route_completion_total / completed, 3),
                avg_adv_route_completion=round(adv_route_completion_total / completed, 3),
                force=True,
            )
            monitor.add_event(f"Battle loop finished for strategy '{ego_strategy}'.", force=True)
            monitor.export_artifacts(force=True)
            monitor.close()
    return summarize_strategy(args, ego_strategy, scene_records, failed_scenarios, time_cost)


if __name__ == "__main__":
    if "--smoke_test" in sys.argv:
        data_dir = DEFAULT_SAMPLE_DATA_DIR
        model_path = os.path.join(PROJECT_ROOT, "advgen", "pretrained", "densetnt.bin")
        print("[KG-ASG smoke] entrypoint: kg_asg_battle.py")
        print(f"[KG-ASG smoke] controllers: {', '.join(available_controller_names())}")
        print(f"[KG-ASG smoke] sample_data: {data_dir} exists={os.path.isdir(data_dir)}")
        print(f"[KG-ASG smoke] DenseTNT weight: {model_path} exists={os.path.exists(model_path)}")
        print("[KG-ASG smoke] core imports are available; full battle requires DenseTNT weights.")
        sys.exit(0)

    sys.argv = apply_default_advgen_args(list(sys.argv))
    parser = argparse.ArgumentParser()
    parser.add_argument("--OV_traj_num", type=int, default=32)
    parser.add_argument("--AV_traj_num", type=int, default=1)
    parser.add_argument("--num_scenarios", type=int, default=500)
    parser.add_argument("--data_directory", default=DEFAULT_SAMPLE_DATA_DIR)
    parser.add_argument(
        "--ego_strategy",
        choices=("all",) + available_controller_names(),
        default="all",
        help="Choose one ego controller or run all available controllers sequentially.",
    )
    parser.add_argument("--disable_dashboard", action="store_true", help="Disable the local battle dashboard.")
    parser.add_argument("--dashboard_host", default="127.0.0.1", help="Host used by the local dashboard server.")
    parser.add_argument(
        "--dashboard_port",
        default=0,
        type=int,
        help="Port used by the local dashboard server. Use 0 for a random free port.",
    )
    parser.add_argument(
        "--dashboard_max_points",
        default=500,
        type=int,
        help="Maximum number of points kept for each dashboard curve.",
    )
    parser.add_argument(
        "--dashboard_frame_interval",
        default=10,
        type=int,
        help="Save one dashboard snapshot every N rendered steps. Set 0 to disable snapshots.",
    )
    parser.add_argument(
        "--dashboard_image_size",
        default=960,
        type=int,
        help="Maximum side length of saved dashboard snapshots.",
    )
    parser.add_argument(
        "--results_json",
        default=None,
        help="Optional path for closed-loop battle metrics and per-scene records.",
    )
    parser.add_argument(
        "--save_controller_trace",
        action="store_true",
        help="Store per-step ego action/position samples in the results JSON.",
    )
    parser.add_argument(
        "--closed_loop_retry_enabled",
        action="store_true",
        help="After a failed first adversarial pass, regenerate using the controller's actual ego trace as the AV reference.",
    )
    parser.add_argument(
        "--closed_loop_retry_rounds",
        type=int,
        default=1,
        help="Maximum closed-loop feedback retry rounds per failed adversarial scene.",
    )
    parser.add_argument(
        "--closed_loop_branch_retry_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use failure-type-specific retry profiles for near-miss, steering, braking, and timing escapes.",
    )
    parser.add_argument(
        "--closed_loop_retry_on_raw_crash",
        action="store_true",
        help="Also retry scenes where the raw controller already crashes without adversarial traffic.",
    )

    adv_generator = AdvGenerator(parser)
    args = parser.parse_args()
    args.requested_controller_conditioned_profile = getattr(args, "controller_conditioned_profile", "generic")
    sync_adv_generator_args(adv_generator, args)

    if args.ego_strategy == "all":
        strategy_names = available_controller_names()
    else:
        strategy_names = (args.ego_strategy,)

    strategy_summaries = {}
    for strategy_name in strategy_names:
        strategy_summaries[strategy_name] = run_strategy(args, adv_generator, strategy_name)

    if args.results_json:
        payload = {
            "run_type": "kg_asg_battle_closed_loop",
            "num_scenarios": int(args.num_scenarios),
            "data_directory": args.data_directory,
            "ego_strategy": args.ego_strategy,
            "opponent_selector": getattr(args, "opponent_selector", "default"),
            "selector_tag": build_selector_tag(args),
            "controller_conditioned_rerank_enabled": bool(getattr(args, "controller_conditioned_rerank_enabled", False)),
            "requested_controller_conditioned_profile": args.requested_controller_conditioned_profile,
            "closed_loop_retry_enabled": bool(getattr(args, "closed_loop_retry_enabled", False)),
            "closed_loop_retry_rounds": int(getattr(args, "closed_loop_retry_rounds", 1)),
            "closed_loop_branch_retry_enabled": bool(getattr(args, "closed_loop_branch_retry_enabled", True)),
            "strategies": strategy_summaries,
        }
        out_path = os.path.abspath(args.results_json)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(payload), f, indent=2)
        print(json.dumps({"results_json": out_path, "strategies": list(strategy_summaries.keys())}, indent=2))
