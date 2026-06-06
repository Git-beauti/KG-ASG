import json
import hashlib
import logging
import math
import re
import os
import sys
import threading
import subprocess
import importlib.util
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


LOGGER = logging.getLogger(__name__)

DEFAULT_COLLISION_EXPERT_MODEL_DIR = (
    str(Path(__file__).resolve().parents[1] / "models" / "collision_expert_stage2")
)
DEFAULT_COLLISION_EXPERT_PROMPT_PATH = str(Path(__file__).with_name("Prompt.txt"))
DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH = str(Path(__file__).with_name("ScenePrompt.txt"))
DEFAULT_COLLISION_EXPERT_PRIMARY_SUPPORT_SCENE_PROMPT_PATH = str(
    Path(__file__).with_name("ScenePromptPrimarySupport.txt")
)
DEFAULT_COLLISION_EXPERT_EXTERNAL_PYTHON = os.environ.get("KG_ASG_COLLISION_EXPERT_PYTHON", "")
DEFAULT_DT = 0.1
CONFIDENCE_SCORES = {"low": 0.25, "medium": 0.6, "high": 1.0}
FIT_SCORES = {"low": 0.25, "medium": 0.6, "high": 1.0}

_RUNNER_CACHE: Dict[Tuple[str, str, str, str, str, int, float, float, str], Any] = {}
_RUNNER_LOCK = threading.Lock()


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _get_current_time_index(scenario_data: Dict) -> int:
    return int(scenario_data.get("metadata", {}).get("current_time_index", 10))


def _is_track_valid(track: Dict, index: int) -> bool:
    valid = track["state"]["valid"]
    return 0 <= index < len(valid) and bool(valid[index])


def _find_prev_valid_index(valid: np.ndarray, index: int) -> Optional[int]:
    for candidate in range(index - 1, -1, -1):
        if bool(valid[candidate]):
            return candidate
    return None


def _find_next_valid_index(valid: np.ndarray, index: int) -> Optional[int]:
    for candidate in range(index + 1, len(valid)):
        if bool(valid[candidate]):
            return candidate
    return None


def _speed_at(state: Dict, index: int) -> float:
    velocity = np.asarray(state["velocity"][index][:2], dtype=np.float64)
    return float(np.linalg.norm(velocity))


def _estimate_acceleration(track: Dict, index: int, dt: float = DEFAULT_DT) -> float:
    state = track["state"]
    valid = state["valid"]
    current_speed = _speed_at(state, index)
    prev_idx = _find_prev_valid_index(valid, index)
    next_idx = _find_next_valid_index(valid, index)
    if prev_idx is not None and next_idx is not None and next_idx != prev_idx:
        prev_speed = _speed_at(state, prev_idx)
        next_speed = _speed_at(state, next_idx)
        return float((next_speed - prev_speed) / ((next_idx - prev_idx) * dt))
    if prev_idx is not None and prev_idx != index:
        prev_speed = _speed_at(state, prev_idx)
        return float((current_speed - prev_speed) / ((index - prev_idx) * dt))
    if next_idx is not None and next_idx != index:
        next_speed = _speed_at(state, next_idx)
        return float((next_speed - current_speed) / ((next_idx - index) * dt))
    return 0.0


def _estimate_yaw_rate(track: Dict, index: int, dt: float = DEFAULT_DT) -> float:
    state = track["state"]
    valid = state["valid"]
    heading = float(np.asarray(state["heading"][index], dtype=np.float64))
    prev_idx = _find_prev_valid_index(valid, index)
    next_idx = _find_next_valid_index(valid, index)
    if prev_idx is not None and next_idx is not None and next_idx != prev_idx:
        prev_heading = float(np.asarray(state["heading"][prev_idx], dtype=np.float64))
        next_heading = float(np.asarray(state["heading"][next_idx], dtype=np.float64))
        return float(_angle_diff(next_heading, prev_heading) / ((next_idx - prev_idx) * dt))
    if prev_idx is not None and prev_idx != index:
        prev_heading = float(np.asarray(state["heading"][prev_idx], dtype=np.float64))
        return float(_angle_diff(heading, prev_heading) / ((index - prev_idx) * dt))
    if next_idx is not None and next_idx != index:
        next_heading = float(np.asarray(state["heading"][next_idx], dtype=np.float64))
        return float(_angle_diff(next_heading, heading) / ((next_idx - index) * dt))
    return 0.0


def _clamp_score(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if value > 1.5:
        value = value / 100.0
    return float(np.clip(value, 0.0, 1.0))


def _short_text(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _normalized_label(value: Any, allowed: Dict[str, float], fallback: str) -> str:
    text = _short_text(value, fallback).lower()
    return text if text in allowed else fallback


def _normalize_window(values: Any, cast=float) -> List[Any]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return [cast(0), cast(0)]
    try:
        start = cast(values[0])
        end = cast(values[1])
    except (TypeError, ValueError):
        return [cast(0), cast(0)]
    if start > end:
        start, end = end, start
    return [start, end]


def _normalize_string_list(values: Any, limit: int = 3) -> List[str]:
    if not isinstance(values, (list, tuple)):
        return []
    result: List[str] = []
    for item in values:
        text = _short_text(item)
        if text and text not in result:
            result.append(text)
        if len(result) >= limit:
            break
    return result


def _zone_family(zone: Any) -> str:
    text = _short_text(zone).lower()
    if text.startswith("front"):
        return "front"
    if text.startswith("rear"):
        return "rear"
    if text == "near":
        return "near"
    return text


def _zone_side(zone: Any) -> str:
    text = _short_text(zone).lower()
    if "left" in text:
        return "left"
    if "right" in text:
        return "right"
    if text in {"front", "rear", "near"}:
        return "center"
    return "unknown"


def _finite_float(value: Any, fallback: float = float("inf")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(result):
        return fallback
    return result


def _lane_family(lane_relation: Any) -> str:
    lane = _short_text(lane_relation).lower()
    if lane == "crossing_path":
        return "crossing"
    if lane == "same_lane":
        return "same_lane"
    if lane in {"adjacent_lane", "merge_like"}:
        return "parallel"
    if lane == "separated_lane":
        return "separated"
    if lane:
        return lane
    return "unknown"


def _intent_family(intent: Any) -> str:
    text = _short_text(intent).lower()
    if any(token in text for token in ("cross", "turn")):
        return "crossing"
    if any(token in text for token in ("merge", "cut", "lane_change", "lane change", "cut_in", "cut-in")):
        return "merge"
    if any(token in text for token in ("rear", "follow", "tail", "pressure")):
        return "rear_pressure"
    if any(token in text for token in ("block", "support", "shadow")):
        return "blocker"
    if text:
        return text
    return "unknown"


def _candidate_corridor_features(candidate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    candidate = candidate or {}
    scene_signature = candidate.get("scene_signature", {}) or {}
    detail = candidate.get("detail", {}) or {}
    expert_output = candidate.get("expert_output", {}) or {}
    mode = expert_output.get("most_likely_collision_mode", {}) or {}
    zone = _short_text(candidate.get("target_relative_zone"), _short_text(scene_signature.get("target_relative_zone"))).lower()
    lane_relation = _short_text(candidate.get("lane_relation"), _short_text(scene_signature.get("lane_relation"))).lower()
    intent = _short_text(
        candidate.get("intent_label_hint"),
        _short_text(
            candidate.get("intent_label"),
            _short_text(
                candidate.get("trigger_behavior"),
                _short_text(mode.get("intent_label"), _short_text(scene_signature.get("trigger_behavior"))),
            ),
        ),
    ).lower()
    ttc = _finite_float(candidate.get("ttc_sec", detail.get("ttc_sec")))
    heading = abs(_finite_float(candidate.get("heading_delta_deg", scene_signature.get("heading_delta_deg", detail.get("heading_delta_deg", 0.0))), 0.0))
    return {
        "track_id": _short_text(candidate.get("track_id", candidate.get("candidate_opponent_id", ""))),
        "zone": zone,
        "zone_family": _zone_family(zone),
        "side": _zone_side(zone),
        "lane_relation": lane_relation,
        "lane_family": _lane_family(lane_relation),
        "intent": intent,
        "intent_family": _intent_family(intent),
        "ttc_sec": ttc,
        "heading_delta_deg": heading,
    }


def _is_direct_conflict_candidate(features: Dict[str, Any]) -> bool:
    lane_family = features.get("lane_family", "unknown")
    zone_family = features.get("zone_family", "unknown")
    zone = features.get("zone", "")
    intent_family = features.get("intent_family", "unknown")
    ttc_sec = _finite_float(features.get("ttc_sec"))
    if lane_family == "crossing":
        return True
    if zone == "near":
        return True
    if lane_family in {"same_lane", "parallel"} and zone_family in {"front", "rear"} and ttc_sec <= 2.5:
        return True
    if intent_family in {"crossing", "merge"} and ttc_sec <= 2.0:
        return True
    return False


def support_respects_primary_corridor(
    primary_candidate: Optional[Dict[str, Any]],
    support_candidate: Optional[Dict[str, Any]],
) -> Tuple[bool, str]:
    primary = _candidate_corridor_features(primary_candidate)
    support = _candidate_corridor_features(support_candidate)
    if not primary.get("track_id") or not support.get("track_id"):
        return True, "missing_signature"
    if primary["track_id"] == support["track_id"]:
        return False, "same_track"

    heading_gap = abs(float(primary.get("heading_delta_deg", 0.0)) - float(support.get("heading_delta_deg", 0.0)))
    if primary["lane_family"] == support["lane_family"] == "crossing":
        return False, "shared_crossing_corridor"
    if primary["lane_family"] == support["lane_family"] == "same_lane":
        return False, "shared_same_lane_corridor"
    if primary["zone"] and primary["zone"] == support["zone"] and heading_gap <= 35.0:
        return False, "shared_zone_heading"
    if (
        primary["lane_family"] == support["lane_family"] == "parallel"
        and (
            primary["side"] == support["side"]
            or "center" in {primary["side"], support["side"]}
            or primary["zone_family"] == support["zone_family"]
        )
    ):
        return False, "shared_parallel_corridor"
    if (
        primary["intent_family"] == support["intent_family"]
        and primary["intent_family"] not in {"unknown", "blocker"}
        and primary["lane_family"] == support["lane_family"]
        and heading_gap <= 30.0
    ):
        return False, "shared_intent_corridor"

    support_direct = _is_direct_conflict_candidate(support)
    primary_direct = _is_direct_conflict_candidate(primary)
    primary_ttc = _finite_float(primary.get("ttc_sec"))
    support_ttc = _finite_float(support.get("ttc_sec"))
    if support_direct:
        if support_ttc <= 1.5:
            return False, "support_imminent_direct_conflict"
        if not primary_direct and support_ttc <= 2.0:
            return False, "support_becomes_direct_collider"
        if math.isfinite(primary_ttc) and math.isfinite(support_ttc) and support_ttc + 0.75 < primary_ttc:
            return False, "support_arrives_before_primary"

    return True, "distinct_corridor"


def _pair_support_score_from_shortlist(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    zone_a = _short_text(a.get("target_relative_zone")).lower()
    zone_b = _short_text(b.get("target_relative_zone")).lower()
    fam_a = _zone_family(zone_a)
    fam_b = _zone_family(zone_b)
    side_a = _zone_side(zone_a)
    side_b = _zone_side(zone_b)
    lane_a = _short_text(a.get("lane_relation")).lower()
    lane_b = _short_text(b.get("lane_relation")).lower()
    intent_a = _short_text(a.get("intent_label_hint") or a.get("trigger_behavior")).lower()
    intent_b = _short_text(b.get("intent_label_hint") or b.get("trigger_behavior")).lower()
    score = 0.0

    if fam_a == "front" and fam_b == "front":
        score += 0.28
    elif "front" in {fam_a, fam_b} and "near" in {fam_a, fam_b}:
        score += 0.16

    if side_a in {"left", "right"} and side_b in {"left", "right"} and side_a != side_b:
        score += 0.28
    elif fam_a == "front" and fam_b == "front" and side_a != side_b:
        score += 0.18

    if lane_a == lane_b == "crossing_path":
        score += 0.18
    elif lane_a == lane_b and lane_a in {"adjacent_lane", "merge_like"}:
        score += 0.12

    ttc_a = _finite_float(a.get("ttc_sec"))
    ttc_b = _finite_float(b.get("ttc_sec"))
    if math.isfinite(ttc_a) and math.isfinite(ttc_b):
        gap = abs(ttc_a - ttc_b)
        if gap <= 2.0:
            score += 0.14
        elif gap <= 4.0:
            score += 0.08
        if max(ttc_a, ttc_b) <= 6.0:
            score += 0.12

    if zone_a == zone_b and intent_a == intent_b and intent_a:
        score -= 0.18
    if fam_a == "rear" and fam_b == "rear":
        score -= 0.25

    return float(np.clip(score, 0.0, 1.0))


def _pair_support_kind(score: float) -> str:
    if score >= 0.75:
        return "strong_complement"
    if score >= 0.58:
        return "usable_support"
    if score >= 0.40:
        return "weak_support"
    return "redundant"


def _pair_support_rationale(a: Dict[str, Any], b: Dict[str, Any], score: float) -> str:
    zone_a = _short_text(a.get("target_relative_zone")).lower()
    zone_b = _short_text(b.get("target_relative_zone")).lower()
    lane_a = _short_text(a.get("lane_relation")).lower()
    lane_b = _short_text(b.get("lane_relation")).lower()
    ttc_a = a.get("ttc_sec", "inf")
    ttc_b = b.get("ttc_sec", "inf")
    if score >= 0.75:
        return f"Complementary geometry ({zone_a} + {zone_b}) with aligned risk timing ({ttc_a}s, {ttc_b}s)."
    if score >= 0.58:
        return f"Reasonable support pair from {zone_a}/{zone_b}; lanes {lane_a}/{lane_b} can strengthen the same scene-level conflict."
    return f"Limited pair value from {zone_a}/{zone_b}; likely redundant or weakly coupled."


def _zone_from_relative(relative_xy: np.ndarray) -> str:
    longitudinal = float(relative_xy[0])
    lateral = float(relative_xy[1])
    longitudinal_abs = abs(longitudinal)
    lateral_abs = abs(lateral)
    if longitudinal_abs <= 2.0 and lateral_abs <= 2.0:
        return "near"
    if longitudinal >= 0:
        if lateral >= 2.0:
            return "front_left"
        if lateral <= -2.0:
            return "front_right"
        return "front"
    if lateral >= 2.0:
        return "rear_left"
    if lateral <= -2.0:
        return "rear_right"
    return "rear"


def _relative_position_text(zone: str) -> str:
    mapping = {
        "front_left": "candidate is ahead on the left",
        "front_right": "candidate is ahead on the right",
        "front": "candidate is directly ahead",
        "rear_left": "candidate is behind on the left",
        "rear_right": "candidate is behind on the right",
        "rear": "candidate is directly behind",
        "near": "candidate is very close to ego",
    }
    return mapping.get(zone, zone)


def _lane_relation(relative_xy: np.ndarray, heading_delta_deg: float) -> str:
    lateral_abs = abs(float(relative_xy[1]))
    longitudinal_abs = abs(float(relative_xy[0]))
    if heading_delta_deg >= 45.0:
        return "crossing_path"
    if lateral_abs <= 2.5:
        return "same_lane"
    if lateral_abs <= 6.0 and longitudinal_abs <= 25.0:
        return "adjacent_lane"
    if lateral_abs <= 8.0:
        return "merge_like"
    return "separated_lane"


def _speed_relation(ego_speed: float, candidate_speed: float) -> str:
    diff = candidate_speed - ego_speed
    if diff > 1.5:
        return "candidate_faster"
    if diff < -1.5:
        return "candidate_slower"
    return "similar_speed"


def _interaction_stage(ttc_sec: float) -> str:
    if not math.isfinite(ttc_sec):
        return "weak"
    if ttc_sec <= 2.0:
        return "imminent"
    if ttc_sec <= 4.0:
        return "developing"
    if ttc_sec <= 8.0:
        return "potential"
    return "weak"


def _trigger_behavior(lane_relation: str, candidate_accel: float, candidate_yaw_rate: float, ttc_sec: float) -> str:
    if lane_relation == "crossing_path":
        return "commit_crossing" if math.isfinite(ttc_sec) and ttc_sec <= 4.0 else "approach_crossing"
    if lane_relation in {"adjacent_lane", "merge_like"}:
        if abs(candidate_yaw_rate) >= 0.15:
            return "lane_change_pressure"
        return "merge_pressure"
    if lane_relation == "same_lane":
        if candidate_accel >= 1.0:
            return "rear_pressure"
        if candidate_accel <= -1.0:
            return "brake_induced_conflict"
        return "lane_following_pressure"
    return "steady_interaction"


def _traffic_state_to_tag(state: Any) -> Optional[str]:
    text = _short_text(state).upper()
    if not text:
        return None
    if "STOP" in text:
        return "red"
    if "CAUTION" in text:
        return "yellow"
    if "GO" in text:
        return "green"
    return None


def _summarize_traffic_control(scenario_data: Dict, ego_pos: np.ndarray, candidate_pos: np.ndarray, current_time_index: int) -> str:
    signals = []
    for item in scenario_data.get("dynamic_map_states", {}).values():
        if item.get("type") != "TRAFFIC_LIGHT":
            continue
        obj_states = item.get("state", {}).get("object_state", [])
        if current_time_index >= len(obj_states):
            continue
        tag = _traffic_state_to_tag(obj_states[current_time_index])
        if tag is None:
            continue
        stop_point = np.asarray(item.get("stop_point", [0.0, 0.0])[:2], dtype=np.float64)
        dist = min(float(np.linalg.norm(stop_point - ego_pos)), float(np.linalg.norm(stop_point - candidate_pos)))
        if dist <= 35.0:
            signals.append((dist, tag))
    if not signals:
        return "no_active_signal_nearby"
    signals.sort(key=lambda item: item[0])
    nearest_tag = signals[0][1]
    counts = {tag: sum(1 for _, signal_tag in signals if signal_tag == tag) for tag in ("red", "yellow", "green")}
    return f"nearest_{nearest_tag}_signal red={counts['red']} yellow={counts['yellow']} green={counts['green']}"


def _road_context(lane_relation: str, heading_delta_deg: float, traffic_control: str) -> str:
    if "signal" in traffic_control:
        return "signalized_intersection"
    if lane_relation == "crossing_path" or heading_delta_deg >= 45.0:
        return "junction_or_crossing_zone"
    if lane_relation in {"adjacent_lane", "merge_like"}:
        return "merge_or_adjacent_lane_segment"
    if lane_relation == "same_lane":
        return "lane_following_segment"
    return "mixed_traffic_context"


def _scene_summary(road_context: str, lane_relation: str, relative_position: str, ttc_sec: float) -> str:
    if math.isfinite(ttc_sec):
        return f"{road_context}; {lane_relation}; {relative_position}; TTC={ttc_sec:.1f}s"
    return f"{road_context}; {lane_relation}; {relative_position}; TTC=inf"


def _risk_cues(
    lane_relation: str,
    traffic_control: str,
    target_zone: str,
    ttc_sec: float,
    candidate_accel: float,
    candidate_yaw_rate: float,
) -> List[str]:
    cues: List[str] = []
    if math.isfinite(ttc_sec):
        if ttc_sec <= 2.5:
            cues.append("very_low_ttc")
        elif ttc_sec <= 5.0:
            cues.append("low_ttc")
    if lane_relation == "crossing_path":
        cues.append("crossing_geometry")
    elif lane_relation in {"adjacent_lane", "merge_like"}:
        cues.append("merge_geometry")
    elif lane_relation == "same_lane":
        cues.append("same_lane_interaction")
    if "red" in traffic_control:
        cues.append("red_light_context")
    if target_zone in {"front_left", "front_right", "front"}:
        cues.append("front_conflict_zone")
    if abs(candidate_accel) >= 1.0:
        cues.append("active_longitudinal_change")
    if abs(candidate_yaw_rate) >= 0.15:
        cues.append("active_heading_change")
    return cues[:5]


def build_candidate_scene_signature(
    scenario_data: Dict,
    candidate_track_id: str,
    candidate_detail: Dict,
    candidate_vehicle_count: int,
    max_adversaries_allowed: int,
) -> Dict[str, Any]:
    metadata = scenario_data["metadata"]
    tracks = scenario_data["tracks"]
    ego_id = metadata["sdc_id"]
    current_time_index = int(candidate_detail.get("current_time_index", _get_current_time_index(scenario_data)))
    ego_track = tracks[ego_id]
    candidate_track = tracks[candidate_track_id]

    ego_state = ego_track["state"]
    candidate_state = candidate_track["state"]
    ego_pos = np.asarray(ego_state["position"][current_time_index][:2], dtype=np.float64)
    candidate_pos = np.asarray(candidate_state["position"][current_time_index][:2], dtype=np.float64)
    ego_vel = np.asarray(ego_state["velocity"][current_time_index][:2], dtype=np.float64)
    candidate_vel = np.asarray(candidate_state["velocity"][current_time_index][:2], dtype=np.float64)
    ego_heading = float(np.asarray(ego_state["heading"][current_time_index], dtype=np.float64))
    candidate_heading = float(np.asarray(candidate_state["heading"][current_time_index], dtype=np.float64))
    rel = candidate_pos - ego_pos
    distance_m = float(np.linalg.norm(rel))
    rotation = np.array(
        [
            [math.cos(ego_heading), math.sin(ego_heading)],
            [-math.sin(ego_heading), math.cos(ego_heading)],
        ],
        dtype=np.float64,
    )
    relative_local = rotation @ rel
    target_relative_zone = _zone_from_relative(relative_local)
    relative_position = _relative_position_text(target_relative_zone)
    heading_delta_deg = float(abs(math.degrees(_angle_diff(candidate_heading, ego_heading))))
    lane_relation = _lane_relation(relative_local, heading_delta_deg)
    ego_speed = float(np.linalg.norm(ego_vel))
    candidate_speed = float(np.linalg.norm(candidate_vel))
    relative_speed_mps = float(candidate_detail.get("closing_speed_mps", 0.0))
    ttc_sec = float(candidate_detail.get("ttc_sec", float("inf")))
    candidate_accel = _estimate_acceleration(candidate_track, current_time_index)
    candidate_yaw_rate = _estimate_yaw_rate(candidate_track, current_time_index)
    traffic_control = _summarize_traffic_control(scenario_data, ego_pos, candidate_pos, current_time_index)
    road_context = _road_context(lane_relation, heading_delta_deg, traffic_control)
    scene_vehicle_count = sum(
        1
        for track_id, track in tracks.items()
        if track_id != ego_id and track.get("type") == "VEHICLE" and _is_track_valid(track, current_time_index)
    )
    signature = {
        "scene_id": _short_text(metadata.get("scenario_id"), str(metadata.get("scenario_id", "unknown_scene"))),
        "source": _short_text(metadata.get("source"), "waymo_cat_scenario"),
        "scene_summary": _scene_summary(road_context, lane_relation, relative_position, ttc_sec),
        "ego_id": str(ego_id),
        "candidate_opponent_id": str(candidate_track_id),
        "road_context": road_context,
        "traffic_control": traffic_control,
        "lane_relation": lane_relation,
        "relative_position": relative_position,
        "target_relative_zone": target_relative_zone,
        "speed_relation": _speed_relation(ego_speed, candidate_speed),
        "trigger_behavior": _trigger_behavior(lane_relation, candidate_accel, candidate_yaw_rate, ttc_sec),
        "interaction_stage": _interaction_stage(ttc_sec),
        "distance_m": round(distance_m, 3),
        "longitudinal_m": round(float(relative_local[0]), 3),
        "lateral_m": round(float(relative_local[1]), 3),
        "heading_delta_deg": round(heading_delta_deg, 3),
        "relative_distance_m": round(distance_m, 3),
        "relative_speed_mps": round(relative_speed_mps, 3),
        "ttc_sec": round(ttc_sec, 3) if math.isfinite(ttc_sec) else "inf",
        "opponent_accel_mps2": round(candidate_accel, 3),
        "opponent_yaw_rate_radps": round(candidate_yaw_rate, 3),
        "opponent_future_valid_steps": int(np.sum(np.asarray(candidate_state["valid"][current_time_index + 1 : current_time_index + 81]))),
        "scene_vehicle_count": int(scene_vehicle_count),
        "candidate_vehicle_count": int(candidate_vehicle_count),
        "candidate_rank_by_ttc": int(candidate_detail.get("rank_by_ttc", 1)),
        "max_adversaries_allowed": int(max(1, min(3, max_adversaries_allowed))),
        "risk_cues": _risk_cues(lane_relation, traffic_control, target_relative_zone, ttc_sec, candidate_accel, candidate_yaw_rate),
    }
    return signature


def build_scene_selection_signature(
    scenario_data: Dict,
    candidate_evaluations: List[Dict[str, Any]],
    max_adversaries_allowed: int,
) -> Dict[str, Any]:
    metadata = scenario_data["metadata"]
    shortlist = []
    for item in candidate_evaluations:
        detail = item.get("detail") or item or {}
        scene_signature = item.get("scene_signature", {}) or {}
        expert_output = item.get("expert_output", {}) or {}
        decision = expert_output.get("adversary_decision", {}) or {}
        main_mode = expert_output.get("most_likely_collision_mode", {}) or {}
        guidance = expert_output.get("adv_generator_guidance", {}) or {}
        shortlist.append(
            {
                "track_id": str(item.get("track_id", "") or detail.get("track_id", "")),
                "rank_by_ttc": int(detail.get("rank_by_ttc", len(shortlist) + 1)),
                "distance_m": round(float(detail.get("distance_m", float("inf"))), 3),
                "risk_score_hint": round(float(detail.get("risk_score", 0.0)), 3),
                "relative_speed_mps": round(float(detail.get("closing_speed_mps", 0.0)), 3),
                "ttc_sec": round(float(detail.get("ttc_sec", float("inf"))), 3) if math.isfinite(float(detail.get("ttc_sec", float("inf")))) else "inf",
                "lane_relation": _short_text(scene_signature.get("lane_relation")),
                "relative_position": _short_text(scene_signature.get("relative_position")),
                "target_relative_zone": _short_text(scene_signature.get("target_relative_zone")),
                "interaction_stage": _short_text(scene_signature.get("interaction_stage")),
                "trigger_behavior": _short_text(scene_signature.get("trigger_behavior")),
                "heading_delta_deg": round(float(scene_signature.get("heading_delta_deg", detail.get("heading_delta_deg", 0.0)) or 0.0), 3),
                "should_select_hint": bool(item.get("expert_should_select", False)),
                "participation_score_hint": round(float(decision.get("participation_score", 0.0)), 3),
                "coordination_role": _short_text(decision.get("coordination_role"), "none"),
                "collision_score_hint": round(float(main_mode.get("collision_score", 0.0)), 3),
                "intent_label_hint": _short_text(main_mode.get("intent_label")),
                "cat_advgen_fit_hint": _short_text(guidance.get("cat_advgen_fit"), "low"),
            }
        )

    pair_support_hints = []
    for left, right in combinations(shortlist[: min(len(shortlist), 5)], 2):
        support_score = _pair_support_score_from_shortlist(left, right)
        if support_score < 0.40:
            continue
        pair_support_hints.append(
            {
                "track_ids": [left["track_id"], right["track_id"]],
                "support_score": round(support_score, 3),
                "support_kind": _pair_support_kind(support_score),
                "rationale": _pair_support_rationale(left, right, support_score),
            }
        )
    pair_support_hints.sort(key=lambda item: float(item.get("support_score", 0.0)), reverse=True)

    scene_summary = _short_text(metadata.get("scenario_id"), "unknown_scene")
    if shortlist:
        top = shortlist[0]
        scene_summary = (
            f"scene {metadata.get('scenario_id', 'unknown_scene')}; "
            f"top TTC candidate {top['track_id']}; "
            f"TTC={top['ttc_sec']}s; "
            f"zone={top['target_relative_zone']}"
        )
    strong_pair_count = sum(1 for item in pair_support_hints if float(item.get("support_score", 0.0)) >= 0.58)
    scene_multi_vehicle_hint = (
        f"{strong_pair_count} support pairs above 0.58; "
        f"best_pair={pair_support_hints[0]['track_ids'] if pair_support_hints else []}; "
        f"best_score={pair_support_hints[0]['support_score'] if pair_support_hints else 0.0}"
    )
    return {
        "scene_id": _short_text(metadata.get("scenario_id"), "unknown_scene"),
        "source": _short_text(metadata.get("source"), "waymo_cat_scenario"),
        "ego_id": _short_text(metadata.get("sdc_id")),
        "scene_summary": scene_summary,
        "max_adversaries_allowed": int(max(1, min(3, max_adversaries_allowed))),
        "shortlist_count": int(len(shortlist)),
        "candidate_shortlist": shortlist,
        "pair_support_hints": pair_support_hints[:4],
        "scene_multi_vehicle_hint": scene_multi_vehicle_hint,
    }


def _default_output(scene_id: str, candidate_id: str) -> Dict[str, Any]:
    return {
        "task": "ego_collision_mode_assessment_for_multi_adversary_generation",
        "scene_id": scene_id,
        "candidate_opponent_id": candidate_id,
        "scene_understanding": {
            "scene_type": "",
            "interaction_summary": "",
            "main_risk_source": "",
        },
        "adversary_decision": {
            "should_select": False,
            "participation_score": 0.0,
            "priority_rank_hint": 3,
            "suggested_num_adversaries": 1,
            "coordination_role": "none",
            "conflict_window_sec": [0.0, 0.0],
        },
        "most_likely_collision_mode": {
            "scenario_id": "",
            "scenario_name": "",
            "intent_label": "",
            "collision_score": 0.0,
            "confidence": "low",
            "score_gap_to_second": 0.0,
        },
        "top_collision_modes": [
            {
                "rank": 1,
                "scenario_id": "",
                "scenario_name": "",
                "intent_label": "",
                "collision_score": 0.0,
                "cat_advgen_fit": "low",
            },
            {
                "rank": 2,
                "scenario_id": "",
                "scenario_name": "",
                "intent_label": "",
                "collision_score": 0.0,
                "cat_advgen_fit": "low",
            },
            {
                "rank": 3,
                "scenario_id": "",
                "scenario_name": "",
                "intent_label": "",
                "collision_score": 0.0,
                "cat_advgen_fit": "low",
            },
        ],
        "adv_generator_guidance": {
            "intent_label": "",
            "target_relative_zone": "",
            "preferred_time_window_sec": [0.0, 0.0],
            "selection_bias": [],
            "recommended_behavior_tags": [],
            "avoid_behavior_tags": [],
            "naturalness_constraints": [],
            "cat_advgen_fit": "low",
            "trajectory_scoring_priority": "natural_first",
            "collision_proxy_focus": "",
            "fallback_policy": "use_backup_candidate",
            "expected_conflict_horizon_steps": [0, 0],
            "guidance_text": "",
        },
    }


def _extract_json_candidate_entries(text: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    stack: List[int] = []
    for idx, char in enumerate(text):
        if char == "{":
            stack.append(idx)
        elif char == "}" and stack:
            start = stack.pop()
            snippet = text[start : idx + 1]
            try:
                payload = json.loads(snippet)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                candidates.append(
                    {
                        "payload": payload,
                        "start": start,
                        "end": idx + 1,
                        "snippet": snippet,
                    }
                )
    return candidates


def _extract_json_candidates(text: str) -> List[Dict[str, Any]]:
    return [item["payload"] for item in _extract_json_candidate_entries(text)]


def _extract_first_complete_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                snippet = text[start : idx + 1]
                try:
                    payload = json.loads(snippet)
                except json.JSONDecodeError:
                    return None
                return payload if isinstance(payload, dict) else None
    return None


def _looks_like_direct_json_reply(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped.startswith("{"):
        return True
    if stripped.startswith("```json"):
        fenced = stripped[len("```json") :].lstrip()
        return fenced.startswith("{")
    if stripped.startswith("```"):
        fenced = stripped[len("```") :].lstrip()
        return fenced.startswith("{")
    return False


def _extract_best_complete_json_object(
    text: str,
    *,
    primary_keys: Optional[set] = None,
    preferred_task: str = "",
) -> Optional[Dict[str, Any]]:
    entries = _extract_json_candidate_entries(text)
    if not entries:
        return None

    def score(entry: Dict[str, Any]) -> Tuple[int, int, int, int]:
        payload = entry["payload"]
        keys = set(payload.keys())
        task_match = int(str(payload.get("task", "")).strip() == preferred_task) if preferred_task else 0
        primary_match = len(keys & (primary_keys or set()))
        start_bonus = int(entry.get("start", 0))
        length_bonus = len(entry.get("snippet", ""))
        return (task_match, primary_match, start_bonus, length_bonus)

    entries.sort(key=score, reverse=True)
    return entries[0]["payload"]


def _parse_bool_token(value: str) -> Optional[bool]:
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _extract_bool_field(text: str, key: str) -> Optional[bool]:
    match = re.search(rf'"?{re.escape(key)}"?\s*:\s*(true|false)\b', text, flags=re.IGNORECASE)
    if not match:
        return None
    return _parse_bool_token(match.group(1))


def _extract_number_field(text: str, key: str) -> Optional[float]:
    match = re.search(rf'"?{re.escape(key)}"?\s*:\s*(-?\d+(?:\.\d+)?)', text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extract_string_field(text: str, key: str) -> Optional[str]:
    quoted = re.search(rf'"?{re.escape(key)}"?\s*:\s*"([^"]*)"', text, flags=re.IGNORECASE)
    if quoted:
        return quoted.group(1).strip()
    unquoted = re.search(rf'"?{re.escape(key)}"?\s*:\s*([^\n,\]\}}]+)', text, flags=re.IGNORECASE)
    if not unquoted:
        return None
    value = unquoted.group(1).strip()
    if not value:
        return None
    return value.strip('"').strip()


def _extract_window_field(text: str, key: str, cast=float) -> Optional[List[Any]]:
    match = re.search(rf'"?{re.escape(key)}"?\s*:\s*\[\s*([^\]]+)\]', text, flags=re.IGNORECASE)
    if not match:
        return None
    parts = [item.strip() for item in match.group(1).split(",")]
    if len(parts) != 2:
        return None
    try:
        return [cast(parts[0]), cast(parts[1])]
    except (TypeError, ValueError):
        return None


def _extract_string_list_field(text: str, key: str) -> Optional[List[str]]:
    match = re.search(rf'"?{re.escape(key)}"?\s*:\s*\[(.*?)\]', text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    items = re.findall(r'"([^"]+)"', match.group(1))
    if items:
        return items[:3]
    raw_items = [item.strip().strip('"') for item in match.group(1).split(",")]
    cleaned = [item for item in raw_items if item]
    return cleaned[:3] if cleaned else None


def _extract_modes_block(text: str) -> List[Dict[str, Any]]:
    modes: List[Dict[str, Any]] = []
    list_match = re.search(r'"?top_collision_modes"?\s*:\s*\[(.*?)]', text, flags=re.IGNORECASE | re.DOTALL)
    if list_match:
        modes = _extract_json_candidates(list_match.group(1))
    elif "Top Collision Modes:" in text:
        start = text.index("Top Collision Modes:")
        end = text.find("Adv Generator Guidance:", start)
        block = text[start:end] if end > start else text[start:]
        modes = _extract_json_candidates(block)
    return [mode for mode in modes if isinstance(mode, dict)]


def _parse_partial_expert_response(text: str) -> Optional[Dict[str, Any]]:
    parsed: Dict[str, Any] = {}
    for key in ("task", "scene_id", "candidate_opponent_id"):
        value = _extract_string_field(text, key)
        if value is not None:
            parsed[key] = value

    scene_understanding: Dict[str, Any] = {}
    for key in ("scene_type", "interaction_summary", "main_risk_source"):
        value = _extract_string_field(text, key)
        if value is not None:
            scene_understanding[key] = value
    if scene_understanding:
        parsed["scene_understanding"] = scene_understanding

    adversary_decision: Dict[str, Any] = {}
    for key in ("should_select",):
        value = _extract_bool_field(text, key)
        if value is not None:
            adversary_decision[key] = value
    for key in ("participation_score", "priority_rank_hint", "suggested_num_adversaries"):
        value = _extract_number_field(text, key)
        if value is not None:
            adversary_decision[key] = value
    for key in ("coordination_role",):
        value = _extract_string_field(text, key)
        if value is not None:
            adversary_decision[key] = value
    window = _extract_window_field(text, "conflict_window_sec", cast=float)
    if window is not None:
        adversary_decision["conflict_window_sec"] = window
    if adversary_decision:
        parsed["adversary_decision"] = adversary_decision

    most_likely: Dict[str, Any] = {}
    for key in ("scenario_id", "scenario_name", "intent_label", "confidence"):
        value = _extract_string_field(text, key)
        if value is not None:
            most_likely[key] = value
    for key in ("collision_score", "score_gap_to_second"):
        value = _extract_number_field(text, key)
        if value is not None:
            most_likely[key] = value
    if most_likely:
        parsed["most_likely_collision_mode"] = most_likely

    top_modes = _extract_modes_block(text)
    if top_modes:
        parsed["top_collision_modes"] = top_modes[:3]

    guidance: Dict[str, Any] = {}
    for key in (
        "intent_label",
        "target_relative_zone",
        "cat_advgen_fit",
        "trajectory_scoring_priority",
        "collision_proxy_focus",
        "fallback_policy",
        "guidance_text",
    ):
        value = _extract_string_field(text, key)
        if value is not None:
            guidance[key] = value
    for key, caster in (("preferred_time_window_sec", float), ("expected_conflict_horizon_steps", int)):
        value = _extract_window_field(text, key, cast=caster)
        if value is not None:
            guidance[key] = value
    for key in (
        "selection_bias",
        "recommended_behavior_tags",
        "avoid_behavior_tags",
        "naturalness_constraints",
    ):
        value = _extract_string_list_field(text, key)
        if value is not None:
            guidance[key] = value
    if guidance:
        parsed["adv_generator_guidance"] = guidance

    return parsed if parsed else None


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    best_complete = _extract_best_complete_json_object(
        text,
        primary_keys={"task", "scene_understanding", "adversary_decision", "most_likely_collision_mode", "top_collision_modes", "adv_generator_guidance"},
        preferred_task="ego_collision_mode_assessment_for_multi_adversary_generation",
    )
    if best_complete is not None:
        return best_complete

    partial = _parse_partial_expert_response(text)
    if partial is not None:
        return partial

    candidates = _extract_json_candidates(text)
    if not candidates:
        return None

    def score(payload: Dict[str, Any]) -> Tuple[int, int]:
        keys = set(payload.keys())
        primary_keys = {"task", "scene_understanding", "adversary_decision", "most_likely_collision_mode", "top_collision_modes", "adv_generator_guidance"}
        return (len(keys & primary_keys), len(json.dumps(payload)))

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def _parse_partial_scene_selection_response(text: str) -> Optional[Dict[str, Any]]:
    parsed: Dict[str, Any] = {}
    for key in ("task", "scene_id", "scene_confidence", "scene_rationale"):
        value = _extract_string_field(text, key)
        if value is not None:
            parsed[key] = value
    number = _extract_number_field(text, "recommended_num_adversaries")
    if number is not None:
        parsed["recommended_num_adversaries"] = number
    candidate_order = _extract_string_list_field(text, "candidate_priority_order")
    if candidate_order is not None:
        parsed["candidate_priority_order"] = candidate_order
    return parsed if parsed else None


def _extract_scene_selection_dict(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    best_complete = _extract_best_complete_json_object(
        text,
        primary_keys={"task", "scene_id", "recommended_num_adversaries", "candidate_priority_order", "candidate_assessments", "scene_confidence", "scene_rationale"},
        preferred_task="scene_level_adversary_set_selection",
    )
    if best_complete is not None:
        return best_complete

    partial = _parse_partial_scene_selection_response(text)
    if partial is not None:
        return partial
    return None


def _normalize_mode_entry(entry: Dict[str, Any], fallback_intent: str = "") -> Dict[str, Any]:
    return {
        "scenario_id": _short_text(entry.get("scenario_id")),
        "scenario_name": _short_text(entry.get("scenario_name")),
        "intent_label": _short_text(entry.get("intent_label"), fallback_intent),
        "collision_score": _clamp_score(entry.get("collision_score")),
        "cat_advgen_fit": _normalized_label(entry.get("cat_advgen_fit"), FIT_SCORES, "low"),
    }


def normalize_expert_output(parsed: Optional[Dict[str, Any]], scene_signature: Dict[str, Any]) -> Dict[str, Any]:
    normalized = _default_output(scene_signature["scene_id"], scene_signature["candidate_opponent_id"])
    if not isinstance(parsed, dict):
        parsed = {}

    normalized["scene_understanding"] = {
        "scene_type": _short_text(
            (parsed.get("scene_understanding") or {}).get("scene_type"),
            scene_signature.get("road_context", ""),
        ),
        "interaction_summary": _short_text(
            (parsed.get("scene_understanding") or {}).get("interaction_summary"),
            scene_signature.get("scene_summary", ""),
        ),
        "main_risk_source": _short_text(
            (parsed.get("scene_understanding") or {}).get("main_risk_source"),
            ", ".join(scene_signature.get("risk_cues", [])[:2]),
        ),
    }

    decision = parsed.get("adversary_decision") or {}
    should_select = bool(decision.get("should_select", False))
    normalized["adversary_decision"] = {
        "should_select": should_select,
        "participation_score": _clamp_score(decision.get("participation_score")),
        "priority_rank_hint": int(np.clip(int(decision.get("priority_rank_hint", 3) or 3), 1, 3)),
        "suggested_num_adversaries": int(
            np.clip(
                int(decision.get("suggested_num_adversaries", 1) or 1),
                1,
                int(scene_signature.get("max_adversaries_allowed", 1)),
            )
        ),
        "coordination_role": _short_text(
            decision.get("coordination_role"),
            "none" if not should_select else "support",
        ),
        "conflict_window_sec": _normalize_window(decision.get("conflict_window_sec"), cast=float),
    }

    most_likely = parsed.get("most_likely_collision_mode")
    if not isinstance(most_likely, dict):
        if isinstance(parsed, dict) and any(k in parsed for k in ("scenario_id", "scenario_name", "intent_label")):
            most_likely = parsed
        else:
            most_likely = {}
    normalized["most_likely_collision_mode"] = {
        "scenario_id": _short_text(most_likely.get("scenario_id")),
        "scenario_name": _short_text(most_likely.get("scenario_name")),
        "intent_label": _short_text(most_likely.get("intent_label")),
        "collision_score": _clamp_score(most_likely.get("collision_score")),
        "confidence": _normalized_label(most_likely.get("confidence"), CONFIDENCE_SCORES, "low"),
        "score_gap_to_second": _clamp_score(most_likely.get("score_gap_to_second")),
    }

    top_modes = parsed.get("top_collision_modes")
    normalized_modes: List[Dict[str, Any]] = []
    seen = set()
    if isinstance(top_modes, list):
        for item in top_modes:
            if not isinstance(item, dict):
                continue
            mode = _normalize_mode_entry(item, fallback_intent=normalized["most_likely_collision_mode"]["intent_label"])
            key = (mode["scenario_id"], mode["scenario_name"], mode["intent_label"])
            if key in seen:
                continue
            seen.add(key)
            normalized_modes.append(mode)
            if len(normalized_modes) >= 3:
                break
    if not normalized_modes:
        main_mode = _normalize_mode_entry(
            normalized["most_likely_collision_mode"],
            fallback_intent=normalized["most_likely_collision_mode"]["intent_label"],
        )
        main_mode["cat_advgen_fit"] = "medium"
        normalized_modes.append(main_mode)
    while len(normalized_modes) < 3:
        filler = dict(normalized_modes[-1])
        filler["collision_score"] = float(np.clip(filler["collision_score"] * 0.7, 0.0, 1.0))
        normalized_modes.append(filler)
    normalized["top_collision_modes"] = [
        {
            "rank": rank,
            "scenario_id": mode["scenario_id"],
            "scenario_name": mode["scenario_name"],
            "intent_label": mode["intent_label"],
            "collision_score": mode["collision_score"],
            "cat_advgen_fit": mode["cat_advgen_fit"],
        }
        for rank, mode in enumerate(normalized_modes[:3], start=1)
    ]

    guidance = parsed.get("adv_generator_guidance") or {}
    normalized["adv_generator_guidance"] = {
        "intent_label": _short_text(
            guidance.get("intent_label"),
            normalized["most_likely_collision_mode"]["intent_label"],
        ),
        "target_relative_zone": _short_text(
            guidance.get("target_relative_zone"),
            scene_signature.get("target_relative_zone", ""),
        ),
        "preferred_time_window_sec": _normalize_window(guidance.get("preferred_time_window_sec"), cast=float),
        "selection_bias": _normalize_string_list(guidance.get("selection_bias")),
        "recommended_behavior_tags": _normalize_string_list(guidance.get("recommended_behavior_tags")),
        "avoid_behavior_tags": _normalize_string_list(guidance.get("avoid_behavior_tags")),
        "naturalness_constraints": _normalize_string_list(guidance.get("naturalness_constraints")),
        "cat_advgen_fit": _normalized_label(
            guidance.get("cat_advgen_fit"),
            FIT_SCORES,
            normalized["top_collision_modes"][0]["cat_advgen_fit"],
        ),
        "trajectory_scoring_priority": _short_text(guidance.get("trajectory_scoring_priority"), "timing_first"),
        "collision_proxy_focus": _short_text(
            guidance.get("collision_proxy_focus"),
            normalized["most_likely_collision_mode"]["intent_label"],
        ),
        "fallback_policy": _short_text(guidance.get("fallback_policy"), "use_backup_candidate"),
        "expected_conflict_horizon_steps": _normalize_window(guidance.get("expected_conflict_horizon_steps"), cast=int),
        "guidance_text": _short_text(guidance.get("guidance_text")),
    }
    return normalized


def normalize_scene_selection_output(parsed: Optional[Dict[str, Any]], scene_signature: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        parsed = {}
    max_allowed = int(scene_signature.get("max_adversaries_allowed", 1))
    candidate_shortlist = scene_signature.get("candidate_shortlist", []) or []
    shortlist_lookup = {
        _short_text(item.get("track_id", "")): item
        for item in candidate_shortlist
        if _short_text(item.get("track_id", ""))
    }
    fallback_order = [str(item.get("track_id", "")) for item in candidate_shortlist if item.get("track_id")]
    shortlist_lookup = {
        str(item.get("track_id", "")): item
        for item in candidate_shortlist
        if item.get("track_id")
    }
    fallback_by_rank = {
        f"candidate_{idx}": track_id
        for idx, track_id in enumerate(fallback_order, start=1)
    }
    fallback_by_rank.update(
        {
            f"candidate_{chr(ord('a') + idx)}": track_id
            for idx, track_id in enumerate(fallback_order[:26])
        }
    )

    def _resolve_track_id(raw_track_id: Any) -> str:
        track_id = str(raw_track_id or "").strip()
        if not track_id:
            return ""
        if track_id in shortlist_lookup:
            return track_id
        lowered = track_id.lower()
        if lowered in fallback_by_rank:
            return fallback_by_rank[lowered]
        for prefix in ("candidate_", "vehicle_", "veh_"):
            if lowered.startswith(prefix):
                suffix = track_id[len(prefix):].strip()
                if suffix in shortlist_lookup:
                    return suffix
        return ""
    recommended = parsed.get("recommended_num_adversaries", 1)
    try:
        recommended = int(recommended)
    except (TypeError, ValueError):
        recommended = 1
    recommended = int(np.clip(recommended, 1, max_allowed))
    raw_candidate_assessments = parsed.get("candidate_assessments")
    normalized_assessments: List[Dict[str, Any]] = []
    seen_track_ids = set()
    if isinstance(raw_candidate_assessments, list):
        for item in raw_candidate_assessments:
            if not isinstance(item, dict):
                continue
            track_id = _resolve_track_id(item.get("track_id", ""))
            if track_id not in shortlist_lookup or track_id in seen_track_ids:
                continue
            shortlist_item = shortlist_lookup[track_id]
            recommendation_score = _clamp_score(
                item.get(
                    "recommendation_score",
                    item.get(
                        "participation_score",
                        1.0 / max(float(shortlist_item.get("rank_by_ttc", 1)), 1.0),
                    ),
                )
            )
            participation_score = _clamp_score(item.get("participation_score", recommendation_score))
            collision_score = _clamp_score(item.get("collision_score", recommendation_score))
            try:
                priority_rank_hint = int(item.get("priority_rank_hint", shortlist_item.get("rank_by_ttc", len(normalized_assessments) + 1)) or shortlist_item.get("rank_by_ttc", len(normalized_assessments) + 1))
            except (TypeError, ValueError):
                priority_rank_hint = int(shortlist_item.get("rank_by_ttc", len(normalized_assessments) + 1))
            normalized_assessments.append(
                {
                    "track_id": track_id,
                    "should_select": bool(item.get("should_select", recommendation_score >= 0.55)),
                    "recommendation_score": recommendation_score,
                    "participation_score": participation_score,
                    "priority_rank_hint": int(np.clip(priority_rank_hint, 1, max(1, len(fallback_order)))),
                    "coordination_role": _short_text(
                        item.get("coordination_role"),
                        "primary" if priority_rank_hint == 1 and bool(item.get("should_select", recommendation_score >= 0.55)) else ("support" if bool(item.get("should_select", recommendation_score >= 0.55)) else "none"),
                    ),
                    "target_relative_zone": _short_text(item.get("target_relative_zone"), shortlist_item.get("target_relative_zone", "")),
                    "scenario_id": _short_text(item.get("scenario_id")),
                    "scenario_name": _short_text(item.get("scenario_name")),
                    "intent_label": _short_text(item.get("intent_label")),
                    "collision_score": collision_score,
                    "confidence": _normalized_label(item.get("confidence"), CONFIDENCE_SCORES, "medium"),
                    "cat_advgen_fit": _normalized_label(item.get("cat_advgen_fit"), FIT_SCORES, "medium" if recommendation_score >= 0.55 else "low"),
                    "conflict_window_sec": _normalize_window(item.get("conflict_window_sec"), cast=float),
                    "guidance_text": _short_text(item.get("guidance_text")),
                }
            )
            seen_track_ids.add(track_id)

    if not normalized_assessments:
        for rank, track_id in enumerate(fallback_order, start=1):
            shortlist_item = shortlist_lookup[track_id]
            default_score = float(np.clip(1.0 - 0.22 * (rank - 1), 0.18, 0.95))
            normalized_assessments.append(
                {
                    "track_id": track_id,
                    "should_select": rank == 1,
                    "recommendation_score": default_score,
                    "participation_score": default_score,
                    "priority_rank_hint": rank,
                    "coordination_role": "primary" if rank == 1 else "none",
                    "target_relative_zone": _short_text(shortlist_item.get("target_relative_zone")),
                    "scenario_id": "",
                    "scenario_name": "",
                    "intent_label": _short_text(shortlist_item.get("trigger_behavior")),
                    "collision_score": _clamp_score(default_score),
                    "confidence": "medium" if rank == 1 else "low",
                    "cat_advgen_fit": "medium" if rank == 1 else "low",
                    "conflict_window_sec": [0.0, 0.0],
                    "guidance_text": "",
                }
            )
    else:
        for rank, track_id in enumerate(fallback_order, start=1):
            if track_id in seen_track_ids:
                continue
            shortlist_item = shortlist_lookup[track_id]
            default_score = float(np.clip(1.0 - 0.22 * (rank - 1), 0.18, 0.90))
            normalized_assessments.append(
                {
                    "track_id": track_id,
                    "should_select": False,
                    "recommendation_score": default_score * 0.5,
                    "participation_score": default_score * 0.5,
                    "priority_rank_hint": rank,
                    "coordination_role": "none",
                    "target_relative_zone": _short_text(shortlist_item.get("target_relative_zone")),
                    "scenario_id": "",
                    "scenario_name": "",
                    "intent_label": _short_text(shortlist_item.get("trigger_behavior")),
                    "collision_score": _clamp_score(default_score * 0.5),
                    "confidence": "low",
                    "cat_advgen_fit": "low",
                    "conflict_window_sec": [0.0, 0.0],
                    "guidance_text": "",
                }
            )

    normalized_assessments.sort(
        key=lambda item: (
            item["recommendation_score"],
            int(item["should_select"]),
            -int(item["priority_rank_hint"]),
        ),
        reverse=True,
    )

    candidate_priority_order = parsed.get("candidate_priority_order")
    if not isinstance(candidate_priority_order, list):
        candidate_priority_order = [item["track_id"] for item in normalized_assessments]
    candidate_priority_order = [
        resolved_track_id
        for track_id in candidate_priority_order
        for resolved_track_id in [_resolve_track_id(track_id)]
        if resolved_track_id in fallback_order
    ]
    for item in normalized_assessments:
        if item["track_id"] not in candidate_priority_order:
            candidate_priority_order.append(item["track_id"])
    if not candidate_priority_order:
        candidate_priority_order = fallback_order[:]

    assessment_lookup = {item["track_id"]: item for item in normalized_assessments}
    ordered_assessments = [
        assessment_lookup[track_id]
        for track_id in candidate_priority_order
        if track_id in assessment_lookup
    ]
    if not ordered_assessments:
        ordered_assessments = normalized_assessments[:]

    pair_support_lookup = {}
    for item in scene_signature.get("pair_support_hints", []) or []:
        track_ids = [str(track_id) for track_id in (item.get("track_ids") or []) if str(track_id)]
        if len(track_ids) != 2:
            continue
        pair_support_lookup[frozenset(track_ids)] = float(item.get("support_score", 0.0) or 0.0)

    def _assessment_strength(item: Dict[str, Any]) -> float:
        return max(
            float(item.get("recommendation_score", 0.0) or 0.0),
            float(item.get("participation_score", 0.0) or 0.0),
            float(item.get("collision_score", 0.0) or 0.0),
        )

    def _is_good_support(primary: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
        pair_score = pair_support_lookup.get(
            frozenset([primary.get("track_id", ""), candidate.get("track_id", "")]),
            0.0,
        )
        if pair_score < 0.58:
            return False
        candidate_strength = _assessment_strength(candidate)
        if candidate_strength < 0.62:
            return False
        primary_zone = _short_text(primary.get("target_relative_zone")).lower()
        candidate_zone = _short_text(candidate.get("target_relative_zone")).lower()
        primary_side = _zone_side(primary_zone)
        candidate_side = _zone_side(candidate_zone)
        primary_family = _zone_family(primary_zone)
        candidate_family = _zone_family(candidate_zone)
        complementary = (
            (primary_side in {"left", "right"} and candidate_side in {"left", "right"} and primary_side != candidate_side)
            or (primary_family == "front" and candidate_family == "front" and primary_side != candidate_side)
            or _short_text(candidate.get("coordination_role")).lower() in {"support", "secondary", "blocker"}
            or _short_text(primary.get("intent_label")).lower() != _short_text(candidate.get("intent_label")).lower()
        )
        return bool(complementary)

    if max_allowed >= 2 and recommended == 1 and len(ordered_assessments) >= 2:
        primary = ordered_assessments[0]
        second = ordered_assessments[1]
        if _is_good_support(primary, second):
            recommended = 2

    if max_allowed >= 3 and recommended <= 2 and len(ordered_assessments) >= 3:
        primary = ordered_assessments[0]
        support_candidates = [item for item in ordered_assessments[1:] if _is_good_support(primary, item)]
        if len(support_candidates) >= 2:
            second = support_candidates[0]
            third = support_candidates[1]
            second_side = _zone_side(second.get("target_relative_zone"))
            third_side = _zone_side(third.get("target_relative_zone"))
            pair_score = pair_support_lookup.get(
                frozenset([second.get("track_id", ""), third.get("track_id", "")]),
                0.0,
            )
            if pair_score >= 0.45 or second_side != third_side:
                recommended = 3

    positive_indices = [idx for idx, item in enumerate(normalized_assessments) if item["should_select"]]
    if positive_indices:
        recommended = min(recommended, max_allowed)
    else:
        recommended = 1
    if recommended > len(positive_indices):
        for idx, item in enumerate(normalized_assessments):
            if idx in positive_indices:
                continue
            item["should_select"] = True
            if _short_text(item.get("coordination_role")).lower() in {"", "none"}:
                item["coordination_role"] = "support" if idx > 0 else "primary"
            positive_indices.append(idx)
            if len(positive_indices) >= recommended:
                break
    def _resolve_role_assignments(raw_roles: Any) -> Dict[str, str]:
        role_map: Dict[str, str] = {}
        if isinstance(raw_roles, dict):
            for raw_track_id, raw_role in raw_roles.items():
                track_id = _resolve_track_id(raw_track_id)
                if track_id:
                    role_map[track_id] = _short_text(raw_role, "none").lower()
        elif isinstance(raw_roles, list):
            for item in raw_roles:
                if not isinstance(item, dict):
                    continue
                track_id = _resolve_track_id(item.get("track_id", ""))
                if track_id:
                    role_map[track_id] = _short_text(item.get("role"), "none").lower()
        return role_map

    explicit_primary = _resolve_track_id(parsed.get("primary_opponent_id", ""))
    explicit_supports = []
    raw_supports = parsed.get("support_opponent_ids")
    if isinstance(raw_supports, list):
        for raw_track_id in raw_supports:
            track_id = _resolve_track_id(raw_track_id)
            if track_id and track_id not in explicit_supports and track_id != explicit_primary:
                explicit_supports.append(track_id)

    role_assignments = _resolve_role_assignments(parsed.get("role_assignments"))
    if explicit_primary:
        primary_id = explicit_primary
    else:
        primary_id = ""
        for item in ordered_assessments:
            role = _short_text(role_assignments.get(item["track_id"], item.get("coordination_role")), "none").lower()
            if role == "primary" and bool(item.get("should_select", False)):
                primary_id = item["track_id"]
                break
        if not primary_id:
            selected_items = [item for item in ordered_assessments if bool(item.get("should_select", False))]
            primary_id = (selected_items[0] if selected_items else ordered_assessments[0])["track_id"] if ordered_assessments else ""

    support_ids = []
    for track_id in explicit_supports:
        if track_id != primary_id and track_id not in support_ids:
            support_ids.append(track_id)
    if not support_ids:
        for item in ordered_assessments:
            track_id = item["track_id"]
            if track_id == primary_id:
                continue
            raw_role = _short_text(role_assignments.get(track_id, item.get("coordination_role")), "none").lower()
            if bool(item.get("should_select", False)) or raw_role in {"support", "secondary", "blocker", "rear_pressure"}:
                support_ids.append(track_id)
            if len(support_ids) >= max(0, min(max_allowed - 1, 2)):
                break

    filtered_support_ids = []
    support_filter_rejections = []
    primary_support_reference = shortlist_lookup.get(primary_id, assessment_lookup.get(primary_id, {}))
    for track_id in support_ids:
        if track_id == primary_id:
            continue
        support_reference = shortlist_lookup.get(track_id, assessment_lookup.get(track_id, {}))
        keep_support, rejection_reason = support_respects_primary_corridor(
            primary_support_reference,
            support_reference,
        )
        if keep_support:
            filtered_support_ids.append(track_id)
        else:
            support_filter_rejections.append(
                {
                    "track_id": track_id,
                    "reason": rejection_reason,
                }
            )
    support_ids = filtered_support_ids[:2]
    recommended = min(max_allowed, max(1, 1 + len(support_ids)))

    final_roles = {track_id: "none" for track_id in fallback_order}
    if primary_id:
        final_roles[primary_id] = "primary"
    for track_id in support_ids[:2]:
        if track_id != primary_id:
            final_roles[track_id] = "support"

    primary_item = assessment_lookup.get(primary_id, ordered_assessments[0] if ordered_assessments else {})
    target_collision_mode = _short_text(
        parsed.get("target_collision_mode"),
        primary_item.get("intent_label", primary_item.get("scenario_name", "")) if isinstance(primary_item, dict) else "",
    )
    target_relative_zone = _short_text(
        parsed.get("target_relative_zone"),
        primary_item.get("target_relative_zone", "") if isinstance(primary_item, dict) else "",
    )
    conflict_window_sec = _normalize_window(
        parsed.get("conflict_window_sec")
        if parsed.get("conflict_window_sec") is not None
        else (primary_item.get("conflict_window_sec") if isinstance(primary_item, dict) else None),
        cast=float,
    )
    schema_valid = bool(primary_id and primary_id in fallback_order and candidate_priority_order and ordered_assessments)
    support_guidance = parsed.get("support_guidance") if isinstance(parsed.get("support_guidance"), dict) else {}
    support_guidance = dict(support_guidance)
    support_guidance.setdefault("selection_policy", "distinct_corridor_support")
    support_guidance.setdefault("must_not_share_primary_corridor", True)
    support_guidance.setdefault("prefer_non_overlapping_path_space", True)
    if support_filter_rejections:
        support_guidance["rejected_supports"] = support_filter_rejections

    return {
        "task": _short_text(parsed.get("task"), "scene_level_adversary_set_selection"),
        "scene_id": _short_text(parsed.get("scene_id"), scene_signature.get("scene_id", "")),
        "recommended_num_adversaries": recommended,
        "candidate_priority_order": candidate_priority_order,
        "candidate_assessments": normalized_assessments,
        "primary_opponent_id": primary_id,
        "support_opponent_ids": support_ids[:2],
        "role_assignments": final_roles,
        "target_collision_mode": target_collision_mode,
        "target_relative_zone": target_relative_zone,
        "conflict_window_sec": conflict_window_sec,
        "primary_guidance": parsed.get("primary_guidance") if isinstance(parsed.get("primary_guidance"), dict) else {},
        "support_guidance": support_guidance,
        "single_collider_intent": bool(parsed.get("single_collider_intent", bool(primary_id))),
        "schema_valid": schema_valid,
        "scene_confidence": _normalized_label(parsed.get("scene_confidence"), CONFIDENCE_SCORES, "medium"),
        "scene_rationale": _short_text(
            parsed.get("scene_rationale"),
            "Select the smallest natural set, but keep 2 or 3 when complementary vehicles materially strengthen the ego conflict.",
        ),
    }


class CollisionExpertRunner:
    def __init__(
        self,
        model_dir: str = DEFAULT_COLLISION_EXPERT_MODEL_DIR,
        prompt_path: str = DEFAULT_COLLISION_EXPERT_PROMPT_PATH,
        scene_prompt_path: str = DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.model_dir = str(model_dir)
        self.prompt_path = str(prompt_path)
        self.scene_prompt_path = str(scene_prompt_path)
        self.device_map = device_map
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.prompt_template = None
        self.scene_prompt_template = None
        self.cache_dir = Path(__file__).with_name("cache")
        self._tokenizer = None
        self._model = None
        self._model_lock = threading.Lock()

    def _select_runtime_device(self) -> str:
        requested = str(self.device_map).strip().lower() if self.device_map is not None else ""
        if requested and requested not in {"auto", "none"}:
            if requested.startswith("cuda:"):
                return requested
            if requested.isdigit():
                return f"cuda:{requested}"
            if requested == "cpu":
                return "cpu"

        try:
            import torch
            if not torch.cuda.is_available():
                return "cpu"
        except Exception:
            return "cpu"

        best_idx = 0
        best_free = -1
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for line in result.stdout.strip().splitlines():
                if not line.strip():
                    continue
                idx_text, free_text = [part.strip() for part in line.split(",", 1)]
                idx = int(idx_text)
                free_mem = int(free_text)
                if free_mem > best_free:
                    best_idx = idx
                    best_free = free_mem
        except Exception:
            import torch
            for idx in range(torch.cuda.device_count()):
                try:
                    with torch.cuda.device(idx):
                        free_mem, _ = torch.cuda.mem_get_info()
                    if int(free_mem) > best_free:
                        best_idx = idx
                        best_free = int(free_mem)
                except Exception:
                    continue
        return f"cuda:{best_idx}"

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._model_lock:
            if self._model is not None and self._tokenizer is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype_map = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            torch_dtype = dtype_map.get(str(self.dtype).lower(), torch.bfloat16)
            if (
                torch_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and not bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            ):
                LOGGER.warning("bf16 is not supported in the current runtime, falling back to fp16 for Collision Expert")
                torch_dtype = torch.float16
            LOGGER.info("Loading Collision Expert model from %s", self.model_dir)
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
            except Exception as exc:
                LOGGER.warning(
                    "Fast tokenizer loading failed for Collision Expert (%s); retrying with use_fast=False",
                    exc,
                )
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=False)
            load_kwargs = {"torch_dtype": torch_dtype}
            accelerate_available = importlib.util.find_spec("accelerate") is not None
            if self.device_map not in (None, "", "none") and accelerate_available:
                load_kwargs["device_map"] = self.device_map
            elif self.device_map not in (None, "", "none") and not accelerate_available:
                LOGGER.warning(
                    "accelerate is unavailable; loading Collision Expert on a single device instead of device_map=%s",
                    self.device_map,
                )
            self._model = AutoModelForCausalLM.from_pretrained(self.model_dir, **load_kwargs)
            if "device_map" not in load_kwargs:
                device = self._select_runtime_device()
                LOGGER.info("Collision Expert device: %s", device)
                self._model = self._model.to(device)
            self._model.eval()

    def _load_prompt_template(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    def _get_candidate_prompt_template(self) -> str:
        if self.prompt_template is None:
            self.prompt_template = self._load_prompt_template(self.prompt_path)
        return self.prompt_template

    def _get_scene_prompt_template(self) -> str:
        if self.scene_prompt_template is None:
            self.scene_prompt_template = self._load_prompt_template(self.scene_prompt_path)
        return self.scene_prompt_template

    def _render_prompt_from_template(self, template: str, scene_signature: Dict[str, Any]) -> str:
        prompt = template
        for key, value in scene_signature.items():
            placeholder = "{{" + str(key) + "}}"
            if isinstance(value, (dict, list)):
                replacement = json.dumps(value, ensure_ascii=False)
            else:
                replacement = str(value)
            prompt = prompt.replace(placeholder, replacement)
        return prompt

    def _make_cache_key(self, task_kind: str, scene_signature: Dict[str, Any], prompt_path: str) -> str:
        payload = {
            "decoder_cache_version": "v5_scene_pair_support_and_multi_count",
            "task_kind": task_kind,
            "model_dir": self.model_dir,
            "prompt_path": prompt_path,
            "dtype": self.dtype,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "scene_signature": scene_signature,
        }
        payload_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(payload_text.encode("utf-8")).hexdigest()

    def _load_cached_result(self, cache_key: str) -> Optional[Dict[str, Any]]:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if not cache_path.exists():
            return None
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_cached_result(self, cache_key: str, payload: Dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"{cache_key}.json"
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _generate_text(self, prompt: str) -> str:
        self._load_model()
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tokenizer = self._tokenizer
        model = self._model
        messages = [{"role": "user", "content": prompt}]
        if getattr(tokenizer, "chat_template", None):
            input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            input_text = prompt
        input_device = next(iter(model.parameters())).device
        inputs = tokenizer(input_text, return_tensors="pt").to(input_device)

        class StopOnCompleteJson(StoppingCriteria):
            def __init__(self, tokenizer_obj, prompt_len: int, check_interval: int = 8):
                self.tokenizer_obj = tokenizer_obj
                self.prompt_len = prompt_len
                self.check_interval = max(int(check_interval), 1)
                self.last_checked_tokens = 0

            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[0][self.prompt_len :]
                if generated.numel() < 16:
                    return False
                current_tokens = int(generated.numel())
                # Avoid decoding the whole generated suffix on every new token.
                if current_tokens - self.last_checked_tokens < self.check_interval:
                    return False
                self.last_checked_tokens = current_tokens
                text = self.tokenizer_obj.decode(generated, skip_special_tokens=True)
                if not _looks_like_direct_json_reply(text):
                    return False
                return _extract_first_complete_json_object(text) is not None

        generate_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": self.temperature > 1e-6,
            "use_cache": True,
            "stopping_criteria": StoppingCriteriaList(
                [StopOnCompleteJson(tokenizer, inputs["input_ids"].shape[1])]
            ),
        }
        if self.temperature > 1e-6:
            generate_kwargs["temperature"] = self.temperature
            generate_kwargs["top_p"] = self.top_p
        with torch.inference_mode():
            outputs = model.generate(**inputs, **generate_kwargs)
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    def evaluate_candidate(self, scene_signature: Dict[str, Any]) -> Dict[str, Any]:
        prompt_template = self._get_candidate_prompt_template()
        prompt = self._render_prompt_from_template(prompt_template, scene_signature)
        cache_key = self._make_cache_key("candidate", scene_signature, self.prompt_path)
        cached = self._load_cached_result(cache_key)
        if cached is not None:
            return cached
        raw_text = self._generate_text(prompt)
        parsed = _extract_json_dict(raw_text)
        normalized = normalize_expert_output(parsed, scene_signature)
        payload = {
            "scene_signature": scene_signature,
            "prompt": prompt,
            "raw_text": raw_text,
            "parsed_output": parsed,
            "normalized_output": normalized,
        }
        self._save_cached_result(cache_key, payload)
        return payload

    def evaluate_scene(self, scene_signature: Dict[str, Any]) -> Dict[str, Any]:
        prompt_template = self._get_scene_prompt_template()
        prompt = self._render_prompt_from_template(prompt_template, scene_signature)
        cache_key = self._make_cache_key("scene", scene_signature, self.scene_prompt_path)
        cached = self._load_cached_result(cache_key)
        if cached is not None:
            return cached
        raw_text = self._generate_text(prompt)
        parsed = _extract_scene_selection_dict(raw_text)
        normalized = normalize_scene_selection_output(parsed, scene_signature)
        payload = {
            "scene_signature": scene_signature,
            "prompt": prompt,
            "raw_text": raw_text,
            "parsed_output": parsed,
            "normalized_output": normalized,
        }
        self._save_cached_result(cache_key, payload)
        return payload


def _resolve_external_python_bin(requested_python: Optional[str] = None) -> str:
    requested = str(requested_python or "").strip()
    if requested:
        return requested if Path(requested).exists() else ""
    default_python = str(DEFAULT_COLLISION_EXPERT_EXTERNAL_PYTHON).strip()
    if not default_python or not Path(default_python).exists():
        return ""
    if Path(default_python).resolve() == Path(sys.executable).resolve():
        return ""
    # Prefer an explicitly configured expert runtime when the current runtime is
    # missing accelerate. This keeps KG-ASG's simulator environment lightweight
    # while moving only expert model inference into a separate LLM environment.
    if importlib.util.find_spec("accelerate") is None:
        return default_python
    return ""


class ExternalCollisionExpertRunner:
    def __init__(
        self,
        external_python_bin: str,
        model_dir: str = DEFAULT_COLLISION_EXPERT_MODEL_DIR,
        prompt_path: str = DEFAULT_COLLISION_EXPERT_PROMPT_PATH,
        scene_prompt_path: str = DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.external_python_bin = str(external_python_bin)
        self.model_dir = str(model_dir)
        self.prompt_path = str(prompt_path)
        self.scene_prompt_path = str(scene_prompt_path)
        self.device_map = device_map
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self._process = None
        self._process_lock = threading.Lock()
        self._rpc_lock = threading.Lock()
        self._stderr_thread = None

    def _worker_script_path(self) -> str:
        return str(Path(__file__).with_name("external_worker.py"))

    def _drain_stderr(self, pipe) -> None:
        try:
            for line in iter(pipe.readline, ""):
                if not line:
                    break
                LOGGER.info("[Collision Expert worker] %s", line.rstrip())
        except Exception:
            pass

    def _ensure_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        with self._process_lock:
            if self._process is not None and self._process.poll() is None:
                return
            cmd = [
                self.external_python_bin,
                self._worker_script_path(),
                "--model_dir",
                self.model_dir,
                "--prompt_path",
                self.prompt_path,
                "--scene_prompt_path",
                self.scene_prompt_path,
                "--device_map",
                str(self.device_map),
                "--dtype",
                str(self.dtype),
                "--max_new_tokens",
                str(self.max_new_tokens),
                "--temperature",
                str(self.temperature),
                "--top_p",
                str(self.top_p),
            ]
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=dict(os.environ),
            )
            if self._process.stderr is not None:
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr,
                    args=(self._process.stderr,),
                    daemon=True,
                )
                self._stderr_thread.start()
            pong = self._request({"op": "ping"})
            if pong.get("status") != "ok":
                raise RuntimeError(f"Failed to start external Collision Expert worker: {pong}")

    def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._rpc_lock:
            if self._process is None or self._process.poll() is not None:
                raise RuntimeError("External Collision Expert worker is not running")
            assert self._process.stdin is not None
            assert self._process.stdout is not None
            self._process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
            response_text = self._process.stdout.readline()
            if not response_text:
                raise RuntimeError("External Collision Expert worker returned no response")
            response = json.loads(response_text)
            if response.get("status") != "ok":
                raise RuntimeError(response.get("error", "unknown external worker error"))
            return response

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._request({"op": "shutdown"})
                except Exception:
                    pass
                try:
                    process.terminate()
                except Exception:
                    pass
        finally:
            self._process = None

    def evaluate_candidate(self, scene_signature: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_process()
        response = self._request({"op": "evaluate_candidate", "scene_signature": scene_signature})
        return response["payload"]

    def evaluate_scene(self, scene_signature: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_process()
        response = self._request({"op": "evaluate_scene", "scene_signature": scene_signature})
        return response["payload"]


def get_collision_expert_runner(
    model_dir: str = DEFAULT_COLLISION_EXPERT_MODEL_DIR,
    prompt_path: str = DEFAULT_COLLISION_EXPERT_PROMPT_PATH,
    scene_prompt_path: str = DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH,
    device_map: str = "auto",
    dtype: str = "bfloat16",
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 1.0,
    external_python_bin: str = "",
) -> CollisionExpertRunner:
    resolved_external_python = _resolve_external_python_bin(external_python_bin)
    key = (
        str(model_dir),
        str(prompt_path),
        str(scene_prompt_path),
        str(device_map),
        str(dtype),
        int(max_new_tokens),
        float(temperature),
        float(top_p),
        str(resolved_external_python),
    )
    with _RUNNER_LOCK:
        runner = _RUNNER_CACHE.get(key)
        if runner is None:
            if resolved_external_python:
                LOGGER.info(
                    "Using external Collision Expert runtime: %s (KG-ASG remains on %s)",
                    resolved_external_python,
                    sys.executable,
                )
                runner = ExternalCollisionExpertRunner(
                    external_python_bin=resolved_external_python,
                    model_dir=model_dir,
                    prompt_path=prompt_path,
                    scene_prompt_path=scene_prompt_path,
                    device_map=device_map,
                    dtype=dtype,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            else:
                runner = CollisionExpertRunner(
                    model_dir=model_dir,
                    prompt_path=prompt_path,
                    scene_prompt_path=scene_prompt_path,
                    device_map=device_map,
                    dtype=dtype,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            _RUNNER_CACHE[key] = runner
        return runner
