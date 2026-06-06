import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


LOGGER = logging.getLogger(__name__)

SUPPORTED_SELECTORS = ("default", "ttc", "uiram")
### chose opponent
def add_opponent_selection_args(parser) -> None:
    existing = {action.dest for action in parser._actions}
    if "opponent_selector" not in existing:
        parser.add_argument(
            "--opponent_selector",
            choices=SUPPORTED_SELECTORS,
            default="default",
            help="Strategy for selecting the opponent vehicle.",
        )
    if "ttc_topk" not in existing:
        parser.add_argument(
            "--ttc_topk",
            type=int,
            default=6,
            help="Number of lowest-TTC vehicle candidates kept in the TTC shortlist.",
        )
    if "ttc_eps" not in existing:
        parser.add_argument(
            "--ttc_eps",
            type=float,
            default=0.1,
            help="Small epsilon used when computing TTC with relative distance / relative closing speed.",
        )
    if "uiram_horizon_sec" not in existing:
        parser.add_argument(
            "--uiram_horizon_sec",
            type=float,
            default=4.0,
            help="Prediction horizon used by the UIRAM opponent selector.",
        )


def select_opponent_from_scenario(
    scenario_data: Dict,
    selector: str = "default",
    window_seconds: float = 3.0,
    step_interval: float = 0.1,
) -> Tuple[str, Dict]:
    if selector == "default":
        return _select_default_opponent(scenario_data)
    if selector == "ttc":
        return _select_ttc_opponent(
            scenario_data,
            topk=1,
            eps=step_interval if step_interval > 0 else 0.1,
        )
    if selector == "uiram":
        return _select_uiram_opponent(
            scenario_data,
            topk=1,
            eps=step_interval if step_interval > 0 else 0.1,
            step_interval=step_interval if step_interval > 0 else 0.1,
        )
    raise ValueError(f"Unsupported opponent selector: {selector}")


def _select_default_opponent(scenario_data: Dict) -> Tuple[str, Dict]:
    metadata = scenario_data["metadata"]
    default_agent = metadata["sdc_id"]
    objects_of_interest = list(metadata.get("objects_of_interest", []))
    candidates = [track_id for track_id in objects_of_interest if track_id != default_agent]
    if not candidates:
        raise ValueError(
            f"No non-ego object_of_interest found for scenario {metadata.get('scenario_id', 'unknown')}"
        )
    adv_agent = candidates[0]
    return adv_agent, {
        "selector": "default",
        "ego_id": default_agent,
        "candidate_ids": candidates,
        "objects_of_interest": objects_of_interest,
    }


def shortlist_opponents_by_ttc(
    scenario_data: Dict,
    topk: int = 6,
    eps: float = 0.1,
) -> List[Dict]:
    metadata = scenario_data["metadata"]
    tracks = scenario_data["tracks"]
    ego_id = metadata["sdc_id"]
    current_time_index = int(metadata.get("current_time_index", 10))
    if ego_id not in tracks:
        raise ValueError(f"Ego track {ego_id} missing from scenario tracks")

    ego_track = tracks[ego_id]
    if not _is_track_valid(ego_track, current_time_index):
        raise ValueError(f"Ego track {ego_id} is invalid at index {current_time_index}")

    ego_state = ego_track["state"]
    ego_position = np.asarray(ego_state["position"][current_time_index][:2], dtype=np.float64)
    ego_velocity = np.asarray(ego_state["velocity"][current_time_index][:2], dtype=np.float64)
    ego_heading = float(np.asarray(ego_state["heading"][current_time_index], dtype=np.float64))
    ego_speed = float(np.linalg.norm(ego_velocity))

    candidate_details: List[Dict] = []
    for track_id, track in tracks.items():
        if track_id == ego_id:
            continue
        if track.get("type") != "VEHICLE":
            continue
        if not _is_track_valid(track, current_time_index):
            continue

        state = track["state"]
        position = np.asarray(state["position"][current_time_index][:2], dtype=np.float64)
        velocity = np.asarray(state["velocity"][current_time_index][:2], dtype=np.float64)
        heading = float(np.asarray(state["heading"][current_time_index], dtype=np.float64))
        rel = position - ego_position
        distance = float(np.linalg.norm(rel))
        rel_unit = rel / max(distance, 1e-6)
        closing_speed = float(max(0.0, -np.dot(velocity - ego_velocity, rel_unit)))
        ttc_sec = float(distance / max(closing_speed, eps)) if closing_speed > eps else float("inf")
        candidate_details.append(
            {
                "track_id": track_id,
                "ego_id": ego_id,
                "current_time_index": current_time_index,
                "distance_m": distance,
                "closing_speed_mps": closing_speed,
                "ttc_sec": ttc_sec,
                "ego_speed_mps": ego_speed,
                "candidate_speed_mps": float(np.linalg.norm(velocity)),
                "heading_delta_deg": float(abs(math.degrees(_angle_diff(heading, ego_heading)))),
            }
        )

    if not candidate_details:
        raise ValueError("No valid vehicle candidates available for TTC opponent selection")

    candidate_details.sort(
        key=lambda detail: (
            math.isinf(detail["ttc_sec"]),
            detail["ttc_sec"],
            detail["distance_m"],
        )
    )
    for rank, detail in enumerate(candidate_details, start=1):
        detail["rank_by_ttc"] = rank
        detail["risk_score"] = 0.0 if math.isinf(detail["ttc_sec"]) else float(1.0 / max(detail["ttc_sec"], eps))
    return candidate_details[: max(1, int(topk))]


def shortlist_opponents_by_selector(
    scenario_data: Dict,
    selector: str = "ttc",
    topk: int = 6,
    eps: float = 0.1,
    horizon_seconds: float = 4.0,
    step_interval: float = 0.1,
) -> List[Dict]:
    selector = str(selector or "ttc").lower()
    if selector in {"default", "ttc"}:
        return shortlist_opponents_by_ttc(scenario_data, topk=topk, eps=eps)
    if selector == "uiram":
        return shortlist_opponents_by_uiram(
            scenario_data,
            topk=topk,
            eps=eps,
            horizon_seconds=horizon_seconds,
            step_interval=step_interval,
        )
    raise ValueError(f"Unsupported opponent selector: {selector}")


def shortlist_opponents_by_uiram(
    scenario_data: Dict,
    topk: int = 6,
    eps: float = 0.1,
    horizon_seconds: float = 4.0,
    step_interval: float = 0.1,
) -> List[Dict]:
    try:
        from agent_select.UIRAM import rank_cat_scenario_candidates
    except Exception as exc:
        LOGGER.warning("UIRAM import failed; falling back to TTC shortlist: %s", exc)
        fallback = shortlist_opponents_by_ttc(scenario_data, topk=topk, eps=eps)
        for detail in fallback:
            detail["selector_source"] = "UIRAM.import_failed_ttc_fallback"
            detail["uiram_import_error"] = str(exc)
            detail["rank_by_uiram"] = detail.get("rank_by_ttc")
        return fallback

    shortlist = rank_cat_scenario_candidates(
        scenario_data,
        topk=topk,
        eps=eps,
        horizon_seconds=horizon_seconds,
        step_interval=step_interval,
    )
    for rank, detail in enumerate(shortlist, start=1):
        detail["rank_by_uiram"] = int(detail.get("rank_by_uiram", rank))
        detail["rank_by_ttc"] = int(detail.get("rank_by_ttc", rank))
        detail["selector_source"] = detail.get("selector_source", "UIRAM.cat_adapter")
    return shortlist


def _select_ttc_opponent(
    scenario_data: Dict,
    topk: int,
    eps: float,
) -> Tuple[str, Dict]:
    metadata = scenario_data["metadata"]
    shortlist = shortlist_opponents_by_ttc(scenario_data, topk=topk, eps=eps)
    best = shortlist[0]
    return best["track_id"], {
        "selector": "ttc",
        "ego_id": metadata["sdc_id"],
        "current_time_index": int(metadata.get("current_time_index", 10)),
        "selected_track_id": best["track_id"],
        "selected_score": best["risk_score"],
        "selected_ttc_sec": best["ttc_sec"],
        "selected_distance_m": best["distance_m"],
        "ttc_eps": float(eps),
        "candidate_ranking": shortlist,
    }


def _select_uiram_opponent(
    scenario_data: Dict,
    topk: int,
    eps: float,
    step_interval: float,
) -> Tuple[str, Dict]:
    metadata = scenario_data["metadata"]
    horizon_seconds = float(metadata.get("uiram_horizon_sec", 4.0))
    shortlist = shortlist_opponents_by_uiram(
        scenario_data,
        topk=topk,
        eps=eps,
        horizon_seconds=horizon_seconds,
        step_interval=step_interval,
    )
    best = shortlist[0]
    return best["track_id"], {
        "selector": "uiram",
        "ego_id": metadata["sdc_id"],
        "current_time_index": int(metadata.get("current_time_index", 10)),
        "selected_track_id": best["track_id"],
        "selected_score": best.get("uiram_risk", best.get("risk_score", 0.0)),
        "selected_uiram_risk": best.get("uiram_risk", best.get("risk_score", 0.0)),
        "selected_ttc_sec": best.get("ttc_sec", float("inf")),
        "selected_distance_m": best.get("distance_m", float("inf")),
        "ttc_eps": float(eps),
        "candidate_ranking": shortlist,
    }

def _is_track_valid(track: Dict, index: int) -> bool:
    valid = track["state"]["valid"]
    return 0 <= index < len(valid) and bool(valid[index])
def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))
