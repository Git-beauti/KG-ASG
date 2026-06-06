import numpy as np
import argparse
from collections import deque
from itertools import combinations
import logging
import math
import os
import subprocess
from pathlib import Path
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import torch
import tensorflow as tf
import advgen.utils, advgen.structs, advgen.globals
from advgen.modeling.vectornet import VectorNet
from advgen.adv_utils import process_data
from advgen.opponent_selector import (
    add_opponent_selection_args,
    select_opponent_from_scenario,
    shortlist_opponents_by_selector,
)
from Collision_expert import (
    DEFAULT_COLLISION_EXPERT_MODEL_DIR,
    DEFAULT_COLLISION_EXPERT_PROMPT_PATH,
    DEFAULT_COLLISION_EXPERT_PRIMARY_SUPPORT_SCENE_PROMPT_PATH,
    DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH,
    build_candidate_scene_signature,
    build_scene_selection_signature,
    get_collision_expert_runner,
    support_respects_primary_corridor,
)

MDAgentTypeConvert = dict(
    VEHICLE = 1,
    PEDESTRIAN = 2,
    CYCLIST = 3,
    OTHERS = 4,
)

MDMapTypeConvert = dict(
    LANE_FREEWAY = 1,
    LANE_SURFACE_STREET = 2,
    LANE_BIKE_LANE = 3,
    ROAD_LINE_BROKEN_SINGLE_WHITE = 6,
    ROAD_LINE_SOLID_SINGLE_WHITE = 7,
    ROAD_LINE_SOLID_DOUBLE_WHITE = 8,
    ROAD_LINE_BROKEN_SINGLE_YELLOW = 9,
    ROAD_LINE_BROKEN_DOUBLE_YELLOW = 10,
    ROAD_LINE_SOLID_SINGLE_YELLOW = 11,
    ROAD_LINE_SOLID_DOUBLE_YELLOW = 12,
    ROAD_LINE_PASSING_DOUBLE_YELLOW = 13,
    ROAD_EDGE_BOUNDARY = 15,
    ROAD_EDGE_MEDIAN = 16,
    STOP_SIGN = 17,
    CROSSWALK = 18,
    SPEED_BUMP = 19,
)

MDLightTypeConvert = dict(
    LANE_STATE_UNKNOWN = 0,
    LANE_STATE_ARROW_STOP = 1,
    LANE_STATE_ARROW_CAUTION = 2,
    LANE_STATE_ARROW_GO = 3,
    LANE_STATE_STOP = 4,
    LANE_STATE_CAUTION = 5,
    LANE_STATE_GO = 6,
    LANE_STATE_FLASHING_STOP = 7,
    LANE_STATE_FLASHING_CAUTION = 8,
)

def moving_average(data, window_size):
    interval = np.pad(data,window_size//2,'edge')
    window = np.ones(int(window_size)) / float(window_size)
    res = np.convolve(interval, window, 'valid')
    return res


def get_polyline_dir(polyline):
    if polyline.ndim == 1:
        return np.zeros(3)
    polyline_post = np.roll(polyline, shift=-1, axis=0)
    polyline_post[-1] = polyline[-1]
    diff = polyline_post - polyline
    polyline_dir = diff / np.clip(np.linalg.norm(diff, axis=-1)[:, np.newaxis], a_min=1e-6, a_max=1000000000)
    return polyline_dir

def get_polyline_yaw(polyline):
    polyline_post = np.roll(polyline, shift=-1, axis=0)
    diff = polyline_post - polyline
    polyline_yaw = np.arctan2(diff[:,1],diff[:,0])
    polyline_yaw[-1] = polyline_yaw[-2]
    #polyline_yaw = np.where(polyline_yaw<0,polyline_yaw+2*np.pi,polyline_yaw)
    for i in range(len(polyline_yaw)-1):
        if polyline_yaw[i+1] - polyline_yaw[i] > 1.5*np.pi:
            polyline_yaw[i+1] -= 2*np.pi
        elif polyline_yaw[i] - polyline_yaw[i+1] > 1.5*np.pi:
            polyline_yaw[i+1] += 2*np.pi
    return moving_average(polyline_yaw, window_size = 5)

def get_polyline_vel(polyline):
    polyline_post = np.roll(polyline, shift=-1, axis=0)
    polyline_post[-1] = polyline[-1]
    diff = polyline_post - polyline
    polyline_vel = diff / 0.1
    return polyline_vel

###   l1 [xa, ya, xb, yb]   l2 [xa, ya, xb, yb]
def Intersect(l1, l2):
    v1 = (l1[0] - l2[0], l1[1] - l2[1])
    v2 = (l1[0] - l2[2], l1[1] - l2[3])
    v0 = (l1[0] - l1[2], l1[1] - l1[3])
    a = v0[0] * v1[1] - v0[1] * v1[0]
    b = v0[0] * v2[1] - v0[1] * v2[0]

    temp = l1
    l1 = l2
    l2 = temp
    v1 = (l1[0] - l2[0], l1[1] - l2[1])
    v2 = (l1[0] - l2[2], l1[1] - l2[3])
    v0 = (l1[0] - l1[2], l1[1] - l1[3])
    c = v0[0] * v1[1] - v0[1] * v1[0]
    d = v0[0] * v2[1] - v0[1] * v2[0]

    if a*b < 0 and c*d < 0:
        return True
    else:
        return False


BOUNDARY_MAP_TYPES = {15}
LANE_MAP_TYPES = {1, 2, 3}
RED_LIGHT_STATES = {1, 4, 7}
CAUTION_LIGHT_STATES = {2, 5, 8}


def add_constraint_args(parser):
    parser.add_argument(
        '--disable_rule_constraints',
        action='store_true',
        help='Ablation only: disable trajectory road-boundary and traffic-signal rule constraints.',
    )
    parser.add_argument(
        '--disable_roadway_candidate_filter',
        action='store_true',
        help='Ablation only: do not pre-filter candidate adversaries by current roadway plausibility.',
    )
    parser.add_argument(
        '--disable_roadway_acceptance_constraint',
        action='store_true',
        help='Ablation only: do not reject generated adversaries by roadway plausibility at acceptance time.',
    )
    parser.add_argument(
        '--disable_other_vehicle_collision_constraint',
        action='store_true',
        help='Ablation only: do not penalize/reject adversary trajectories that collide with non-ego vehicles.',
    )
    parser.add_argument(
        '--disable_physical_repair_bounds',
        action='store_true',
        help='Ablation only: disable acceleration/lateral-acceleration/jerk bounds for near-miss repair candidates.',
    )
    parser.add_argument(
        '--signal_control_distance',
        type=float,
        default=25.0,
        help='Distance threshold for activating traffic-light stop-line constraints.',
    )
    parser.add_argument(
        '--goal_beyond_stop_margin',
        type=float,
        default=1.2,
        help='Signed distance margin beyond the stop line used in goal-level signal filtering.',
    )
    parser.add_argument(
        '--stopline_margin',
        type=float,
        default=1.2,
        help='Signed distance margin used when checking stop-line crossing under signal constraints.',
    )
    parser.add_argument(
        '--post_smooth_adv_traj',
        action='store_true',
        help='Apply a light post-selection trajectory smoothing pass before replay.',
    )
    parser.add_argument(
        '--post_smooth_blend',
        type=float,
        default=0.35,
        help='Blend ratio between raw and smoothed future trajectory.',
    )
    parser.add_argument(
        '--post_smooth_window',
        type=int,
        default=5,
        help='Odd moving-average window used in the light post-smoothing pass.',
    )
    parser.add_argument(
        '--post_smooth_accel_limit',
        type=float,
        default=3.5,
        help='Approximate acceleration limit in m/s^2 for the post-smoothing pass.',
    )
    parser.add_argument(
        '--post_smooth_jerk_limit',
        type=float,
        default=4.0,
        help='Approximate jerk limit in m/s^3 for the post-smoothing pass.',
    )
    parser.add_argument(
        '--post_smooth_keep_collision_ratio',
        type=float,
        default=0.8,
        help='Keep raw trajectory if smoothing reduces selected collision proxy below this ratio.',
    )
    parser.add_argument(
        '--near_miss_trajectory_repair',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Try conservative in-horizon progress extension for selected near-miss trajectories.',
    )
    parser.add_argument(
        '--near_miss_repair_distance',
        type=float,
        default=6.0,
        help='Only repair selected trajectories whose predicted ego distance is below this threshold.',
    )
    parser.add_argument(
        '--near_miss_repair_extra_steps',
        type=int,
        default=10,
        help='Virtual extra steps used when resampling a trajectory to make it progress farther in the same horizon.',
    )
    parser.add_argument(
        '--near_miss_repair_max_scale',
        type=float,
        default=1.20,
        help='Maximum conservative distance scaling factor for near-miss trajectory repair.',
    )


def add_collision_expert_args(parser):
    parser.add_argument(
        '--collision_expert_enabled',
        action='store_true',
        help='Use the locally deployed Collision Expert to rerank TTC-shortlisted adversary candidates and guide trajectory scoring.',
    )
    parser.add_argument(
        '--collision_expert_model_dir',
        type=str,
        default=DEFAULT_COLLISION_EXPERT_MODEL_DIR,
        help='Path to the deployed Collision Expert model directory.',
    )
    parser.add_argument(
        '--collision_expert_prompt_path',
        type=str,
        default=DEFAULT_COLLISION_EXPERT_PROMPT_PATH,
        help='Prompt template used by the Collision Expert.',
    )
    parser.add_argument(
        '--collision_expert_scene_prompt_path',
        type=str,
        default=DEFAULT_COLLISION_EXPERT_SCENE_PROMPT_PATH,
        help='Scene-level prompt template used when the Collision Expert directly decides the adversary count.',
    )
    parser.add_argument(
        '--collision_expert_python_bin',
        type=str,
        default='',
        help='Optional external Python executable for running the Collision Expert in another conda env (for example llama).',
    )
    parser.add_argument(
        '--collision_expert_device_map',
        type=str,
        default='auto',
        help='Transformers device_map used when loading the Collision Expert.',
    )
    parser.add_argument(
        '--collision_expert_dtype',
        type=str,
        default='bfloat16',
        help='Torch dtype used by the Collision Expert model loader.',
    )
    parser.add_argument(
        '--collision_expert_max_new_tokens',
        type=int,
        default=512,
        help='Maximum number of new tokens generated by the Collision Expert. The fixed JSON schema normally finishes far below this cap.',
    )
    parser.add_argument(
        '--collision_expert_temperature',
        type=float,
        default=0.0,
        help='Sampling temperature used by the Collision Expert.',
    )
    parser.add_argument(
        '--collision_expert_top_p',
        type=float,
        default=1.0,
        help='Top-p used by the Collision Expert when sampling is enabled.',
    )
    parser.add_argument(
        '--collision_expert_topk',
        type=int,
        default=3,
        help='Number of TTC-shortlisted candidates sent to the Collision Expert.',
    )
    parser.add_argument(
        '--collision_expert_ttc_weight',
        type=float,
        default=0.35,
        help='Weight of the TTC shortlist score when selecting the adversary candidate.',
    )
    parser.add_argument(
        '--collision_expert_reasoning_weight',
        type=float,
        default=0.45,
        help='Weight of the expert reasoning score when selecting the adversary candidate.',
    )
    parser.add_argument(
        '--collision_expert_fit_weight',
        type=float,
        default=0.20,
        help='Weight of CAT fit labels when selecting the adversary candidate.',
    )
    parser.add_argument(
        '--collision_expert_guidance_weight',
        type=float,
        default=0.35,
        help='Multiplier applied to trajectory scores when the selected candidate has expert guidance.',
    )
    parser.add_argument(
        '--collision_expert_scene_distance_weight',
        '--collision_expert_direct_risk_weight',
        dest='collision_expert_scene_distance_weight',
        type=float,
        default=0.10,
        help='Lambda_1 for the relative-distance term omega_ego,j in scene-level candidate aggregation.',
    )
    parser.add_argument(
        '--collision_expert_scene_ttc_weight',
        '--collision_expert_pagerank_weight',
        dest='collision_expert_scene_ttc_weight',
        type=float,
        default=0.45,
        help='Lambda_2 for the simple 2D TTC term r_j = relative distance / relative speed in scene-level candidate aggregation.',
    )
    parser.add_argument(
        '--collision_expert_scene_kb_weight',
        '--collision_expert_kb_weight',
        dest='collision_expert_scene_kb_weight',
        type=float,
        default=0.45,
        help='Lambda_3 for the Collision Expert knowledge score k_j in scene-level candidate aggregation.',
    )
    parser.add_argument(
        '--collision_expert_pair_weight',
        type=float,
        default=0.20,
        help='Mu for the pairwise interaction term when scoring 1-3 adversary sets.',
    )
    parser.add_argument(
        '--num_adversaries',
        type=int,
        default=3,
        help='Maximum number of adversaries allowed by the expert recommendation logic.',
    )
    parser.add_argument(
        '--collision_expert_near_miss_distance_m',
        type=float,
        default=5.0,
        help='Keep a generated adversary if it does not directly collide with ego but its selected minimum distance to ego is within this threshold.',
    )
    parser.add_argument(
        '--primary_support_enabled',
        action='store_true',
        help='Enable staged primary/support adversary assignment. Disabled by default.',
    )
    parser.add_argument(
        '--primary_support_stage',
        type=int,
        default=0,
        help='Primary/support implementation stage: 0 disabled, 1 metadata and primary mapping only, 2 role-aware support scoring, 3 constraints.',
    )
    parser.add_argument(
        '--primary_support_scene_prompt_path',
        type=str,
        default=DEFAULT_COLLISION_EXPERT_PRIMARY_SUPPORT_SCENE_PROMPT_PATH,
        help='Scene-level prompt template used when primary/support assignment is enabled.',
    )
    parser.add_argument(
        '--support_roles_enabled',
        action='store_true',
        help='Enable support role labels beyond generic support in primary/support mode.',
    )
    parser.add_argument(
        '--single_collider_constraint',
        action='store_true',
        help='Log and optionally enforce the intent that only one adversary may collide with ego.',
    )
    parser.add_argument(
        '--support_no_collision_constraint',
        action='store_true',
        help='Reject support trajectories that directly collide with ego.',
    )
    parser.add_argument(
        '--primary_only_collision_constraint',
        action='store_true',
        help='Require any ego collision to come from the primary adversary.',
    )
    parser.add_argument(
        '--primary_support_fallback_enabled',
        action='store_true',
        help='Fallback to primary-only generation when support vehicles harm primary/support constraints.',
    )
    parser.add_argument(
        '--primary_support_eval_limit',
        type=int,
        default=50,
        help='Default evaluation slice size for primary/support ablation scripts.',
    )
    parser.add_argument(
        '--primary_objective_weight',
        type=float,
        default=1.0,
        help='Stage 2 primary objective weight.',
    )
    parser.add_argument(
        '--blocker_objective_weight',
        type=float,
        default=0.35,
        help='Stage 2 blocker support objective weight.',
    )
    parser.add_argument(
        '--rear_pressure_objective_weight',
        type=float,
        default=0.35,
        help='Stage 2 rear-pressure support objective weight.',
    )
    parser.add_argument(
        '--support_aggression_weight',
        type=float,
        default=0.25,
        help='Stage 2 support pressure weight; keep small so support does not overpower the primary.',
    )
    parser.add_argument(
        '--support_interaction_objective_enabled',
        action='store_true',
        help='When primary/support mode is enabled, choose support trajectories by interaction pressure instead of ego collision proxy.',
    )
    parser.add_argument(
        '--support_interaction_guidance_weight',
        type=float,
        default=0.25,
        help='Weight of Collision Expert trajectory guidance inside the support interaction objective.',
    )
    parser.add_argument(
        '--support_primary_overlap_weight',
        type=float,
        default=0.35,
        help='Penalty weight applied when a support trajectory reuses the primary trajectory corridor.',
    )
    parser.add_argument(
        '--support_primary_corridor_margin_m',
        type=float,
        default=0.75,
        help='Extra path-space margin used when measuring support overlap with the primary corridor.',
    )
    parser.add_argument(
        '--controller_conditioned_rerank_enabled',
        action='store_true',
        help='Enable closed-loop controller-conditioned trajectory reranking. Disabled by default to preserve open-loop behavior.',
    )
    parser.add_argument(
        '--controller_conditioned_profile',
        type=str,
        default='generic',
        help='Controller profile used by the closed-loop reranker, for example cruise, idm, or expert.',
    )
    parser.add_argument(
        '--controller_conditioned_rerank_weight',
        type=float,
        default=0.15,
        help='Overall multiplier for controller-conditioned reranking. Keep small so base collision proxy remains dominant.',
    )
    parser.add_argument(
        '--controller_conditioned_escape_weight',
        type=float,
        default=0.10,
        help='Weight for trajectories that suppress ego escape choices under the selected controller profile.',
    )
    parser.add_argument(
        '--controller_conditioned_timing_weight',
        type=float,
        default=0.10,
        help='Weight for matching the controller response timing window.',
    )
    parser.add_argument(
        '--controller_conditioned_topk',
        type=int,
        default=8,
        help='Only rerank the top-K base candidates when collision proxy scores are nonzero. Use <=0 to rerank all.',
    )
    parser.add_argument(
        '--closed_loop_feedback_repair_distance',
        type=float,
        default=10.0,
        help='When closed-loop feedback trajectory is active, widen near-miss repair distance to this value.',
    )
    parser.add_argument(
        '--closed_loop_feedback_repair_extra_steps',
        type=int,
        default=20,
        help='When closed-loop feedback trajectory is active, use this extra-progress horizon for repair.',
    )
    parser.add_argument(
        '--closed_loop_feedback_repair_max_scale',
        type=float,
        default=1.35,
        help='When closed-loop feedback trajectory is active, allow this max progress scale for repair.',
    )
    parser.add_argument(
        '--closed_loop_terminal_nudge_enabled',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='After closed-loop feedback repair, try rule-checked terminal nudges toward the controller escape trace.',
    )
    parser.add_argument(
        '--closed_loop_terminal_nudge_max_offset',
        type=float,
        default=3.2,
        help='Maximum lateral/longitudinal offset in meters for terminal closed-loop feedback nudges.',
    )
    parser.add_argument(
        '--closed_loop_terminal_nudge_max_ratio',
        type=float,
        default=0.9,
        help='Maximum fraction of the feedback gap used by terminal closed-loop feedback nudges.',
    )
    parser.add_argument(
        '--closed_loop_terminal_nudge_extra_steps',
        type=int,
        default=16,
        help='Extra-progress resampling horizon used by terminal closed-loop feedback nudge candidates.',
    )
    parser.add_argument(
        '--closed_loop_support_blocker_enabled',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='For closed-loop steering escapes, bias support trajectories toward non-collision escape-corridor blocking.',
    )
    parser.add_argument(
        '--closed_loop_support_blocker_weight',
        type=float,
        default=0.0,
        help='Additional support trajectory score weight for blocking the controller feedback escape corridor.',
    )
    parser.add_argument(
        '--closed_loop_support_blocker_target_distance',
        type=float,
        default=5.2,
        help='Preferred support-to-feedback distance in meters for non-collision escape-corridor blocking.',
    )


def _group_roadgraph_polylines(raw_features, keep_types):
    xyz = np.asarray(raw_features['roadgraph_samples/xyz'])[:, :2]
    ids = np.asarray(raw_features['roadgraph_samples/id']).reshape(-1)
    types = np.asarray(raw_features['roadgraph_samples/type']).reshape(-1)
    valid = xyz[:, 0] > -0.5
    grouped = {}
    for point, poly_id, poly_type, is_valid in zip(xyz, ids, types, valid):
        if not is_valid or int(poly_type) not in keep_types or int(poly_id) < 0:
            continue
        grouped.setdefault(int(poly_id), []).append(point.copy())
    return [np.asarray(points, dtype=np.float32) for points in grouped.values() if len(points) >= 1]


def _group_roadgraph_polyline_dict(raw_features, keep_types):
    xyz = np.asarray(raw_features['roadgraph_samples/xyz'])[:, :2]
    ids = np.asarray(raw_features['roadgraph_samples/id']).reshape(-1)
    types = np.asarray(raw_features['roadgraph_samples/type']).reshape(-1)
    valid = xyz[:, 0] > -0.5
    grouped = {}
    for point, poly_id, poly_type, is_valid in zip(xyz, ids, types, valid):
        if not is_valid or int(poly_type) not in keep_types or int(poly_id) < 0:
            continue
        grouped.setdefault(int(poly_id), []).append(point.copy())
    return {
        poly_id: np.asarray(points, dtype=np.float32)
        for poly_id, points in grouped.items()
        if len(points) >= 1
    }


def _build_segment_bank(polylines):
    starts_list = []
    vecs_list = []
    len_sq_list = []
    for polyline in polylines:
        polyline = np.asarray(polyline, dtype=np.float32)
        if polyline.size == 0:
            continue
        if len(polyline) == 1:
            starts = polyline[:1]
            vecs = np.zeros((1, 2), dtype=np.float32)
        else:
            starts = polyline[:-1]
            vecs = polyline[1:] - polyline[:-1]
        starts_list.append(starts)
        vecs_list.append(vecs)
        len_sq_list.append(np.clip(np.sum(vecs * vecs, axis=1), a_min=1e-6, a_max=None))

    if not starts_list:
        return None

    return {
        "starts": np.concatenate(starts_list, axis=0),
        "ends": np.concatenate([starts + vecs for starts, vecs in zip(starts_list, vecs_list)], axis=0),
        "vecs": np.concatenate(vecs_list, axis=0),
        "len_sq": np.concatenate(len_sq_list, axis=0),
    }


def _min_distance_to_segment_bank(points, segment_bank):
    points = np.asarray(points, dtype=np.float32)
    squeeze = False
    if points.ndim == 1:
        points = points[None, :]
        squeeze = True
    if segment_bank is None:
        result = np.full(points.shape[0], np.inf, dtype=np.float32)
        return float(result[0]) if squeeze else result

    starts = segment_bank["starts"][None, :, :]
    vecs = segment_bank["vecs"][None, :, :]
    len_sq = segment_bank["len_sq"][None, :]
    points_expanded = points[:, None, :]
    rel = points_expanded - starts
    t = np.sum(rel * vecs, axis=-1) / len_sq
    t = np.clip(t, 0.0, 1.0)
    proj = starts + t[:, :, None] * vecs
    dists = np.linalg.norm(proj - points_expanded, axis=-1)
    result = np.min(dists, axis=1)
    return float(result[0]) if squeeze else result


def _closest_polyline_distance_and_direction(point, polyline):
    point = np.asarray(point, dtype=np.float32)
    polyline = np.asarray(polyline, dtype=np.float32)
    if len(polyline) == 0:
        return np.inf, None
    if len(polyline) == 1:
        return float(np.linalg.norm(point - polyline[0])), None

    starts = polyline[:-1]
    vecs = polyline[1:] - polyline[:-1]
    len_sq = np.clip(np.sum(vecs * vecs, axis=1), a_min=1e-6, a_max=None)
    rel = point[None, :] - starts
    t = np.sum(rel * vecs, axis=1) / len_sq
    t = np.clip(t, 0.0, 1.0)
    proj = starts + t[:, None] * vecs
    dists = np.linalg.norm(proj - point[None, :], axis=1)
    best_idx = int(np.argmin(dists))
    best_vec = vecs[best_idx]
    norm = np.linalg.norm(best_vec)
    best_dir = None if norm < 1e-6 else (best_vec / norm).astype(np.float32)
    return float(dists[best_idx]), best_dir


def _zone_from_relative(relative_xy):
    relative_xy = np.asarray(relative_xy, dtype=np.float32).reshape(-1)
    longitudinal = float(relative_xy[0]) if len(relative_xy) > 0 else 0.0
    lateral = float(relative_xy[1]) if len(relative_xy) > 1 else 0.0
    if abs(longitudinal) <= 2.0 and abs(lateral) <= 2.0:
        return "near"
    if longitudinal >= 0.0:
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


def _angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _sample_future_bboxes(positions, length, width, valid_mask=None, stride=5):
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or len(positions) == 0:
        return np.empty((0, 11), dtype=np.float32), np.empty((0,), dtype=bool)
    yaws = get_polyline_yaw(positions).reshape(-1, 1)
    sampled_positions = positions[::stride]
    sampled_yaws = yaws[::stride]
    if valid_mask is None:
        sampled_valid = np.ones((len(sampled_positions),), dtype=bool)
    else:
        sampled_valid = np.asarray(valid_mask, dtype=bool)[::stride]
        if len(sampled_valid) < len(sampled_positions):
            sampled_valid = np.pad(
                sampled_valid,
                (0, len(sampled_positions) - len(sampled_valid)),
                mode="edge",
            )
    cos_theta = np.cos(sampled_yaws)
    sin_theta = np.sin(sampled_yaws)
    bbox = np.concatenate(
        (
            sampled_positions,
            sampled_yaws,
            sampled_positions[:, 0].reshape(-1, 1) + 0.5 * length * cos_theta + 0.5 * width * sin_theta,
            sampled_positions[:, 1].reshape(-1, 1) + 0.5 * length * sin_theta - 0.5 * width * cos_theta,
            sampled_positions[:, 0].reshape(-1, 1) + 0.5 * length * cos_theta - 0.5 * width * sin_theta,
            sampled_positions[:, 1].reshape(-1, 1) + 0.5 * length * sin_theta + 0.5 * width * cos_theta,
            sampled_positions[:, 0].reshape(-1, 1) - 0.5 * length * cos_theta - 0.5 * width * sin_theta,
            sampled_positions[:, 1].reshape(-1, 1) - 0.5 * length * sin_theta + 0.5 * width * cos_theta,
            sampled_positions[:, 0].reshape(-1, 1) - 0.5 * length * cos_theta + 0.5 * width * sin_theta,
            sampled_positions[:, 1].reshape(-1, 1) - 0.5 * length * sin_theta - 0.5 * width * cos_theta,
        ),
        axis=1,
    )
    return bbox.astype(np.float32), sampled_valid.astype(bool)


def _bbox_sequences_collide(bbox_a, valid_a, bbox_b, valid_b):
    min_distance = np.inf
    for idx, (sample_a, sample_b) in enumerate(zip(bbox_a, bbox_b)):
        if idx >= len(valid_a) or idx >= len(valid_b):
            break
        if not valid_a[idx] or not valid_b[idx]:
            continue
        Cx1, Cy1, _, xA, yA, xB, yB, xC, yC, xD, yD = sample_a
        Cx2, Cy2, _, xE, yE, xF, yF, xG, yG, xH, yH = sample_b
        center_dist = float(np.linalg.norm([Cx1 - Cx2, Cy1 - Cy2]))
        if center_dist < min_distance:
            min_distance = center_dist
        if (
            Intersect([xA, yA, xB, yB], [xE, yE, xF, yF]) or
            Intersect([xA, yA, xB, yB], [xF, yF, xG, yG]) or
            Intersect([xA, yA, xB, yB], [xG, yG, xH, yH]) or
            Intersect([xA, yA, xB, yB], [xH, yH, xE, yE]) or
            Intersect([xB, yB, xC, yC], [xE, yE, xF, yF]) or
            Intersect([xB, yB, xC, yC], [xF, yF, xG, yG]) or
            Intersect([xB, yB, xC, yC], [xG, yG, xH, yH]) or
            Intersect([xB, yB, xC, yC], [xH, yH, xE, yE]) or
            Intersect([xC, yC, xD, yD], [xE, yE, xF, yF]) or
            Intersect([xC, yC, xD, yD], [xF, yF, xG, yG]) or
            Intersect([xC, yC, xD, yD], [xG, yG, xH, yH]) or
            Intersect([xC, yC, xD, yD], [xH, yH, xE, yE]) or
            Intersect([xD, yD, xA, yA], [xE, yE, xF, yF]) or
            Intersect([xD, yD, xA, yA], [xF, yF, xG, yG]) or
            Intersect([xD, yD, xA, yA], [xG, yG, xH, yH]) or
            Intersect([xD, yD, xA, yA], [xH, yH, xE, yE])
        ):
            return True, min_distance
    return False, min_distance


def _cross_2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polyline_intersects_segment_bank(polyline, segment_bank, eps=1e-6):
    polyline = np.asarray(polyline, dtype=np.float32)
    if segment_bank is None or len(polyline) < 2:
        return False

    p1 = polyline[:-1][:, None, :]
    p2 = polyline[1:][:, None, :]
    q1 = segment_bank["starts"][None, :, :]
    q2 = segment_bank["ends"][None, :, :]

    p_min = np.minimum(p1, p2)
    p_max = np.maximum(p1, p2)
    q_min = np.minimum(q1, q2)
    q_max = np.maximum(q1, q2)
    bbox_overlap = (
        (p_min[..., 0] <= q_max[..., 0] + eps)
        & (p_max[..., 0] + eps >= q_min[..., 0])
        & (p_min[..., 1] <= q_max[..., 1] + eps)
        & (p_max[..., 1] + eps >= q_min[..., 1])
    )
    if not np.any(bbox_overlap):
        return False

    p = p2 - p1
    q = q2 - q1
    o1 = _cross_2d(q1 - p1, p)
    o2 = _cross_2d(q2 - p1, p)
    o3 = _cross_2d(p1 - q1, q)
    o4 = _cross_2d(p2 - q1, q)
    intersects = (o1 * o2 <= eps) & (o3 * o4 <= eps) & bbox_overlap
    return bool(np.any(intersects))


def _clip_vector_norm(vectors, max_norm):
    vectors = np.asarray(vectors, dtype=np.float32)
    if max_norm is None or max_norm <= 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.clip(norms, a_min=1e-6, a_max=None))
    return vectors * scale


def _moving_average_positions(points, window):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 3:
        return points.copy()
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    if len(points) < window:
        window = len(points) if len(points) % 2 == 1 else len(points) - 1
        if window < 3:
            return points.copy()
    pad = window // 2
    padded = np.pad(points, ((pad, pad), (0, 0)), mode='edge')
    kernel = np.ones(window, dtype=np.float32) / float(window)
    smoothed_x = np.convolve(padded[:, 0], kernel, mode='valid')
    smoothed_y = np.convolve(padded[:, 1], kernel, mode='valid')
    smoothed = np.stack([smoothed_x, smoothed_y], axis=1)
    smoothed[0] = points[0]
    smoothed[-1] = points[-1]
    return smoothed.astype(np.float32)


def _trajectory_dynamics_metrics(positions, dt=0.1):
    positions = np.asarray(positions, dtype=np.float32)
    if len(positions) < 4:
        zeros = np.zeros(1, dtype=np.float32)
        return dict(
            speed=zeros,
            accel=zeros,
            jerk=zeros,
            yaw_rate=zeros,
            lateral_accel=zeros,
            max_speed=0.0,
            max_accel=0.0,
            max_jerk=0.0,
            max_yaw_rate=0.0,
            max_lateral_accel=0.0,
        )

    diff = np.diff(positions, axis=0)
    vel = diff / dt
    speed = np.linalg.norm(vel, axis=1)
    accel_vec = np.diff(vel, axis=0) / dt
    accel = np.linalg.norm(accel_vec, axis=1)
    jerk_vec = np.diff(accel_vec, axis=0) / dt
    jerk = np.linalg.norm(jerk_vec, axis=1)
    yaw = get_polyline_yaw(positions)
    yaw_rate = np.diff(yaw) / dt
    ds = np.clip(np.linalg.norm(diff, axis=1), a_min=1e-3, a_max=None)
    curvature = np.diff(yaw) / ds
    lateral_accel = (speed ** 2) * curvature
    return dict(
        speed=speed.astype(np.float32),
        accel=accel.astype(np.float32),
        jerk=jerk.astype(np.float32),
        yaw_rate=yaw_rate.astype(np.float32),
        lateral_accel=lateral_accel.astype(np.float32),
        max_speed=float(np.max(speed)) if len(speed) else 0.0,
        max_accel=float(np.max(accel)) if len(accel) else 0.0,
        max_jerk=float(np.max(jerk)) if len(jerk) else 0.0,
        max_yaw_rate=float(np.max(np.abs(yaw_rate))) if len(yaw_rate) else 0.0,
        max_lateral_accel=float(np.max(np.abs(lateral_accel))) if len(lateral_accel) else 0.0,
    )


def _light_post_smooth_future(adv_past, adv_future, dt, blend, window, accel_limit, jerk_limit):
    adv_past = np.asarray(adv_past, dtype=np.float32)
    adv_future = np.asarray(adv_future, dtype=np.float32)
    if len(adv_future) < 4 or len(adv_past) < 2:
        return adv_future.copy()

    current_pos = adv_past[-1]
    prev_pos = adv_past[-2]
    v_prev = (current_pos - prev_pos) / dt
    raw_vel = np.diff(np.vstack([current_pos[None, :], adv_future]), axis=0) / dt

    smooth_vel = np.zeros_like(raw_vel, dtype=np.float32)
    smooth_vel[0] = raw_vel[0]
    a_prev = _clip_vector_norm((smooth_vel[0] - v_prev)[None, :], accel_limit)[0]
    for idx in range(1, len(raw_vel)):
        desired_accel = (raw_vel[idx] - smooth_vel[idx - 1]) / dt
        accel_delta = (desired_accel - a_prev)[None, :]
        accel = a_prev + _clip_vector_norm(accel_delta, jerk_limit * dt)[0]
        accel = _clip_vector_norm(accel[None, :], accel_limit)[0]
        smooth_vel[idx] = smooth_vel[idx - 1] + accel * dt
        a_prev = accel

    smoothed_future = np.zeros_like(adv_future, dtype=np.float32)
    last = current_pos.copy()
    for idx in range(len(smooth_vel)):
        last = last + smooth_vel[idx] * dt
        smoothed_future[idx] = last

    smoothed_future = _moving_average_positions(smoothed_future, window)
    blend = float(np.clip(blend, 0.0, 1.0))
    blended = (1.0 - blend) * adv_future + blend * smoothed_future
    blended[0] = adv_future[0]
    return blended.astype(np.float32)


class SamplingPointConstraint:
    def __init__(
        self,
        mapping,
        raw_features,
        signal_control_distance=25.0,
        goal_beyond_stop_margin=1.0,
    ):
        self.mapping = mapping
        self.raw_features = raw_features
        self.normalizer = mapping.get('normalizer')
        self.signal_control_distance = float(signal_control_distance)
        self.goal_beyond_stop_margin = float(goal_beyond_stop_margin)
        self.boundary_polylines_world = _group_roadgraph_polylines(raw_features, BOUNDARY_MAP_TYPES)
        self.boundary_segment_bank = _build_segment_bank(self.boundary_polylines_world)
        self.lane_polylines_by_id = _group_roadgraph_polyline_dict(raw_features, LANE_MAP_TYPES)
        self.lane_segment_bank = _build_segment_bank(list(self.lane_polylines_by_id.values()))
        self.signals = self._extract_current_signals()
        self.adv_current_world, self.adv_heading_dir, self.adv_recent_world = self._extract_adv_state()
        self.relevant_signals = self._build_relevant_signals()

    def _extract_current_signals(self):
        states = np.asarray(self.raw_features['traffic_light_state/current/state']).reshape(-1)
        valid = np.asarray(self.raw_features['traffic_light_state/current/valid']).reshape(-1)
        lane_ids = np.asarray(self.raw_features['traffic_light_state/current/id']).reshape(-1)
        xs = np.asarray(self.raw_features['traffic_light_state/current/x']).reshape(-1)
        ys = np.asarray(self.raw_features['traffic_light_state/current/y']).reshape(-1)
        signals = []
        for state, is_valid, lane_id, x, y in zip(states, valid, lane_ids, xs, ys):
            if not int(is_valid) or int(state) < 0:
                continue
            signals.append(
                {
                    "state": int(state),
                    "lane_id": int(lane_id),
                    "stop_point": np.array([x, y], dtype=np.float32),
                }
            )
        return signals

    def _extract_adv_state(self):
        current_x = float(np.asarray(self.raw_features['state/current/x'])[1].reshape(-1)[0])
        current_y = float(np.asarray(self.raw_features['state/current/y'])[1].reshape(-1)[0])
        current = np.array([current_x, current_y], dtype=np.float32)

        past_valid = np.asarray(self.raw_features['state/past/valid'])[1].reshape(-1)
        past_x = np.asarray(self.raw_features['state/past/x'])[1].reshape(-1)
        past_y = np.asarray(self.raw_features['state/past/y'])[1].reshape(-1)
        last_past = current.copy()
        valid_indices = np.where(past_valid > 0)[0]
        recent_points = []
        if len(valid_indices) > 0:
            idx = valid_indices[-1]
            last_past = np.array([past_x[idx], past_y[idx]], dtype=np.float32)
            for recent_idx in valid_indices[-3:]:
                recent_points.append(np.array([past_x[recent_idx], past_y[recent_idx]], dtype=np.float32))

        heading = current - last_past
        norm = np.linalg.norm(heading)
        if norm < 1e-6:
            heading = np.array([1.0, 0.0], dtype=np.float32)
        else:
            heading = heading / norm
        recent_points.append(current.copy())
        return current, heading, np.asarray(recent_points, dtype=np.float32)

    def _build_relevant_signals(self):
        candidates = []
        for signal in self.signals:
            lane_polyline = self.lane_polylines_by_id.get(signal["lane_id"])
            if lane_polyline is None or len(lane_polyline) == 0:
                continue
            stop_point = signal["stop_point"]
            if np.linalg.norm(self.adv_current_world - stop_point) > self.signal_control_distance:
                continue
            approach_alignment = np.dot(self.adv_heading_dir, stop_point - self.adv_current_world)
            if approach_alignment <= 0:
                continue
            lane_distance, lane_dir = _closest_polyline_distance_and_direction(self.adv_current_world, lane_polyline)
            if lane_dir is None:
                continue
            heading_alignment = float(np.dot(self.adv_heading_dir, lane_dir))
            if heading_alignment <= 0.15:
                continue
            lane_bank = _build_segment_bank([lane_polyline])
            recent_distance = float(np.min(_min_distance_to_segment_bank(self.adv_recent_world, lane_bank)))
            candidates.append(
                {
                    "state": signal["state"],
                    "lane_id": signal["lane_id"],
                    "stop_point": stop_point,
                    "current_side": float(np.dot(self.adv_heading_dir, self.adv_current_world - stop_point)),
                    "lane_distance": lane_distance,
                    "recent_distance": recent_distance,
                    "heading_alignment": heading_alignment,
                    "approach_alignment": float(approach_alignment),
                }
            )
        if not candidates:
            return []

        candidates.sort(
            key=lambda item: (
                item["recent_distance"],
                item["lane_distance"],
                -item["heading_alignment"],
                item["approach_alignment"],
            )
        )
        selected_lane_id = candidates[0]["lane_id"]
        return [item for item in candidates if item["lane_id"] == selected_lane_id]

    def _signal_allows_goal(self, goal_world):
        if not self.relevant_signals:
            return True
        for signal in self.relevant_signals:
            stop_point = signal["stop_point"]
            current_side = signal["current_side"]
            goal_side = np.dot(self.adv_heading_dir, goal_world - stop_point)
            if current_side <= self.goal_beyond_stop_margin and goal_side > self.goal_beyond_stop_margin:
                if signal["state"] in RED_LIGHT_STATES:
                    return False
        return True

    def roadway_plausibility(self, max_lane_distance=12.0):
        if self.lane_segment_bank is None:
            return {
                "on_road": True,
                "current_lane_distance_m": None,
                "recent_lane_distance_m": None,
                "boundary_distance_m": None,
                "max_lane_distance_m": float(max_lane_distance),
            }
        current_lane_distance = float(_min_distance_to_segment_bank(self.adv_current_world, self.lane_segment_bank))
        recent_lane_distance = float(np.min(_min_distance_to_segment_bank(self.adv_recent_world, self.lane_segment_bank)))
        boundary_distance = float(_min_distance_to_segment_bank(self.adv_current_world, self.boundary_segment_bank))
        on_road = bool(
            current_lane_distance <= float(max_lane_distance)
            or recent_lane_distance <= float(max_lane_distance)
        )
        return {
            "on_road": on_road,
            "current_lane_distance_m": current_lane_distance,
            "recent_lane_distance_m": recent_lane_distance,
            "boundary_distance_m": boundary_distance,
            "max_lane_distance_m": float(max_lane_distance),
        }

class TrajectoryConstraint:
    def __init__(
        self,
        sampling_constraint,
        stopline_margin=1.0,
    ):
        self.sampling_constraint = sampling_constraint
        self.mapping = sampling_constraint.mapping
        self.raw_features = sampling_constraint.raw_features
        self.stopline_margin = float(stopline_margin)
        self.normalizer = sampling_constraint.normalizer
        self.boundary_polylines_world = sampling_constraint.boundary_polylines_world
        self.boundary_segment_bank = sampling_constraint.boundary_segment_bank
        self.signals = sampling_constraint.relevant_signals
        self.adv_current_world = sampling_constraint.adv_current_world
        self.adv_heading_dir = sampling_constraint.adv_heading_dir

    def _signal_mask(self, traj_world):
        for signal in self.signals:
            stop_point = signal["stop_point"]
            current_side = signal["current_side"]
            traj_sides = np.dot(traj_world - stop_point, self.adv_heading_dir)
            crossed_stopline = current_side <= self.stopline_margin and np.max(traj_sides) > self.stopline_margin
            if not crossed_stopline:
                continue

            if signal["state"] in RED_LIGHT_STATES:
                return 0.0
        return 1.0

    def evaluate(self, traj_world):
        traj_world = np.asarray(traj_world, dtype=np.float32)
        boundary_crossed = _polyline_intersects_segment_bank(traj_world, self.boundary_segment_bank)
        legality_mask = 0.0 if boundary_crossed else 1.0
        signal_mask = self._signal_mask(traj_world)
        return legality_mask, signal_mask, {
            "boundary_crossed": bool(boundary_crossed),
            "signal_mask": float(signal_mask),
        }




class AdvGenerator():
    def _select_model_device(self, args):
        if bool(getattr(args, "no_cuda", False)) or not torch.cuda.is_available():
            return torch.device("cpu")

        requested = getattr(args, "cuda_visible_device_num", None)
        if requested not in (None, "", "None"):
            try:
                return torch.device(f"cuda:{int(str(requested).split(',')[0])}")
            except (TypeError, ValueError):
                pass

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
            for idx in range(torch.cuda.device_count()):
                try:
                    with torch.cuda.device(idx):
                        free_mem, _ = torch.cuda.mem_get_info()
                    if int(free_mem) > best_free:
                        best_idx = idx
                        best_free = int(free_mem)
                except Exception:
                    continue
        return torch.device(f"cuda:{best_idx}")

    def __init__(self,parser):
        advgen.utils.add_argument(parser)
        add_opponent_selection_args(parser)
        add_constraint_args(parser)
        add_collision_expert_args(parser)
        parser.set_defaults(other_params=['l1_loss','densetnt', 'goals_2D', 'enhance_global_graph' ,'laneGCN' ,'point_sub_graph', 'laneGCN-4' ,'stride_10_2' ,'raster' ,'train_pair_interest'])
        parser.set_defaults(mode_num=32)
        args = parser.parse_args()
        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
        logger = logging.getLogger(__name__)    
        advgen.utils.init(args,logger)

        self.device = self._select_model_device(args)
        logger.info("DenseTNT device: %s", self.device)
        self.model = VectorNet(args).to(self.device)
        self.model.eval()

        model_path = Path(__file__).resolve().parent / "pretrained" / "densetnt.bin"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing DenseTNT checkpoint: {model_path}. "
                "For a GitHub checkout, download or copy the checkpoint to "
                "`advgen/pretrained/densetnt.bin` before running full KG-ASG generation. "
                "Use `--smoke_test` on the entry scripts to verify the lightweight setup."
            )
        self.model.load_state_dict(torch.load(str(model_path), map_location=self.device))

        self.args = args
        logger.info("Opponent selector: %s", self.args.opponent_selector)
        logger.info("Collision Expert enabled: %s", bool(self.args.collision_expert_enabled))
        logger.info("TTC shortlist size: %s", getattr(self.args, "ttc_topk", 6))

        self.storage = {}
        self.selection_cache = {}
        self.expert_cache = {}
        self.roadway_cache = {}
        self.current_storage_key = None
        self.last_generate_info = {}
        self.adv_agents = []
        self.adv_trajs = []
        self._multi_context = {"accepted": []}
        self.last_offroad_candidate_filter_info = {}
        self.closed_loop_feedback_ego_traj = None

    def reset_runtime_state(self):
        self.storage = {}
        self.selection_cache = {}
        self.expert_cache = {}
        self.roadway_cache = {}
        self.current_storage_key = None
        self.last_generate_info = {}
        self.adv_agents = []
        self.adv_trajs = []
        self._multi_context = {"accepted": []}
        self.last_offroad_candidate_filter_info = {}
        self.closed_loop_feedback_ego_traj = None

    def _make_storage_key(self, seed, adv_agent):
        return (int(seed), str(adv_agent))

    def set_closed_loop_feedback_ego_traj(self, trajectory_xy):
        trajectory_xy = np.asarray(trajectory_xy, dtype=np.float32)
        if trajectory_xy.ndim != 2 or trajectory_xy.shape[1] < 2 or len(trajectory_xy) < 2:
            self.closed_loop_feedback_ego_traj = None
            return False
        self.closed_loop_feedback_ego_traj = trajectory_xy[:, :2].copy()
        return True

    def clear_closed_loop_feedback_ego_traj(self):
        self.closed_loop_feedback_ego_traj = None

    def _closed_loop_feedback_av_reference(self, target_len=80):
        feedback = getattr(self, "closed_loop_feedback_ego_traj", None)
        if feedback is None:
            return None, {"enabled": False}
        feedback = np.asarray(feedback, dtype=np.float32)
        if feedback.ndim != 2 or feedback.shape[1] < 2 or len(feedback) < 2:
            return None, {"enabled": True, "applied": False, "reason": "invalid_feedback_trajectory"}

        target_len = int(max(target_len, 2))
        xy = feedback[:, :2]
        if len(xy) >= target_len:
            ref = xy[:target_len].copy()
            pad_count = 0
        else:
            pad_count = target_len - len(xy)
            if len(xy) >= 2:
                velocity = xy[-1] - xy[-2]
            else:
                velocity = np.zeros(2, dtype=np.float32)
            # Conservative extrapolation: keep moving in the last observed
            # direction but decay quickly, so retry targets the controller's
            # actual escape path instead of an unrealistic far extrapolation.
            pads = []
            last = xy[-1].copy()
            for idx in range(pad_count):
                decay = max(0.0, 1.0 - 0.15 * idx)
                last = last + velocity * decay
                pads.append(last.copy())
            ref = np.concatenate([xy, np.asarray(pads, dtype=np.float32)], axis=0)

        return ref.astype(np.float32), {
            "enabled": True,
            "applied": True,
            "source": "controller_closed_loop_trace",
            "input_steps": int(len(feedback)),
            "target_steps": int(target_len),
            "pad_count": int(pad_count),
        }

    def _make_scene_cache_key(self, scenario_data):
        metadata = scenario_data.get("metadata", {}) or {}
        return (
            str(metadata.get("scenario_id", "")),
            int(metadata.get("current_time_index", 10)),
            int(getattr(self.env, "current_seed", -1)),
        )

    def _get_scenario_track(self, scenario_data, track_id):
        tracks = scenario_data.get("tracks", {}) or {}
        if track_id in tracks:
            return tracks[track_id]
        track_id_str = str(track_id)
        if track_id_str in tracks:
            return tracks[track_id_str]
        try:
            track_id_int = int(track_id)
        except Exception:
            track_id_int = None
        if track_id_int is not None and track_id_int in tracks:
            return tracks[track_id_int]
        return None

    def _get_current_storage(self):
        return self.storage[self.current_storage_key]

    def _fit_label_to_score(self, label):
        text = str(label).strip().lower()
        return {"low": 0.25, "medium": 0.6, "high": 1.0}.get(text, 0.25)

    def _confidence_label_to_score(self, label):
        text = str(label).strip().lower()
        return {"low": 0.25, "medium": 0.6, "high": 1.0}.get(text, 0.25)

    def _fallback_expert_output(self, scene_signature):
        return {
            "task": "ego_collision_mode_assessment_for_multi_adversary_generation",
            "scene_id": scene_signature.get("scene_id", ""),
            "candidate_opponent_id": scene_signature.get("candidate_opponent_id", ""),
            "scene_understanding": {
                "scene_type": scene_signature.get("road_context", ""),
                "interaction_summary": scene_signature.get("scene_summary", ""),
                "main_risk_source": ", ".join(scene_signature.get("risk_cues", [])[:2]),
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
                "target_relative_zone": scene_signature.get("target_relative_zone", ""),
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

    def _get_collision_expert_runner(self):
        scene_prompt_path = self.args.collision_expert_scene_prompt_path
        if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) >= 1:
            scene_prompt_path = self.args.primary_support_scene_prompt_path
        return get_collision_expert_runner(
            model_dir=self.args.collision_expert_model_dir,
            prompt_path=self.args.collision_expert_prompt_path,
            scene_prompt_path=scene_prompt_path,
            external_python_bin=self.args.collision_expert_python_bin,
            device_map=self.args.collision_expert_device_map,
            dtype=self.args.collision_expert_dtype,
            max_new_tokens=self.args.collision_expert_max_new_tokens,
            temperature=self.args.collision_expert_temperature,
            top_p=self.args.collision_expert_top_p,
        )

    def _evaluate_collision_expert_candidate(self, scenario_data, candidate_detail, candidate_vehicle_count):
        cache_key = (
            int(self.env.current_seed),
            str(candidate_detail["track_id"]),
            int(candidate_vehicle_count),
            int(self.args.num_adversaries),
            str(self.args.collision_expert_model_dir),
            str(self.args.collision_expert_prompt_path),
            int(self.args.collision_expert_max_new_tokens),
            float(self.args.collision_expert_temperature),
        )
        cached = self.expert_cache.get(cache_key)
        if cached is not None:
            return cached

        scene_signature = build_candidate_scene_signature(
            scenario_data,
            candidate_track_id=candidate_detail["track_id"],
            candidate_detail=candidate_detail,
            candidate_vehicle_count=candidate_vehicle_count,
            max_adversaries_allowed=self.args.num_adversaries,
        )
        try:
            result = self._get_collision_expert_runner().evaluate_candidate(scene_signature)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Collision Expert failed for scenario %s candidate %s: %s",
                scene_signature.get("scene_id", "unknown"),
                candidate_detail["track_id"],
                exc,
            )
            result = {
                "scene_signature": scene_signature,
                "prompt": "",
                "raw_text": "",
                "parsed_output": None,
                "normalized_output": self._fallback_expert_output(scene_signature),
                "error": str(exc),
            }
        self.expert_cache[cache_key] = result
        return result

    def _evaluate_collision_expert_scene_selection(self, scenario_data, candidate_evaluations, max_candidates):
        candidate_ids = tuple(str(item.get("track_id", "")) for item in candidate_evaluations)
        cache_key = (
            "scene_selection",
            int(self.env.current_seed),
            candidate_ids,
            int(max_candidates),
            str(self.args.collision_expert_model_dir),
            str(self.args.primary_support_scene_prompt_path if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) >= 1 else self.args.collision_expert_scene_prompt_path),
            bool(getattr(self.args, "primary_support_enabled", False)),
            int(getattr(self.args, "primary_support_stage", 0)),
            int(self.args.collision_expert_max_new_tokens),
            float(self.args.collision_expert_temperature),
        )
        cached = self.expert_cache.get(cache_key)
        if cached is not None:
            return cached

        scene_signature = build_scene_selection_signature(
            scenario_data,
            candidate_evaluations=candidate_evaluations,
            max_adversaries_allowed=max_candidates,
        )
        try:
            result = self._get_collision_expert_runner().evaluate_scene(scene_signature)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Collision Expert scene-level selection failed for scenario %s: %s",
                scene_signature.get("scene_id", "unknown"),
                exc,
            )
            result = {
                "scene_signature": scene_signature,
                "prompt": "",
                "raw_text": "",
                "parsed_output": None,
                "normalized_output": {
                    "task": "scene_level_adversary_set_selection",
                    "scene_id": scene_signature.get("scene_id", ""),
                    "recommended_num_adversaries": 1,
                    "candidate_priority_order": [str(item.get("track_id", "")) for item in candidate_evaluations[:max_candidates]],
                    "candidate_assessments": [
                        {
                            "track_id": str(item.get("track_id", "")),
                            "should_select": idx == 0,
                            "recommendation_score": float(np.clip(1.0 - 0.22 * idx, 0.18, 0.95)),
                            "participation_score": float(np.clip(1.0 - 0.22 * idx, 0.18, 0.95)),
                            "priority_rank_hint": idx + 1,
                            "coordination_role": "primary" if idx == 0 else "none",
                            "target_relative_zone": str(((item.get("scene_signature") or {}).get("target_relative_zone", ""))),
                            "scenario_id": "",
                            "scenario_name": "",
                            "intent_label": str(((item.get("scene_signature") or {}).get("trigger_behavior", ""))),
                            "collision_score": float(np.clip(1.0 - 0.22 * idx, 0.18, 0.95)),
                            "confidence": "medium" if idx == 0 else "low",
                            "cat_advgen_fit": "medium" if idx == 0 else "low",
                            "conflict_window_sec": [0.0, 0.0],
                            "guidance_text": "",
                        }
                        for idx, item in enumerate(candidate_evaluations[:max_candidates])
                    ],
                    "scene_confidence": "low",
                    "scene_rationale": f"fallback because scene-level selection failed: {exc}",
                },
                "error": str(exc),
            }
        self.expert_cache[cache_key] = result
        return result

    def _score_collision_expert_candidate(self, candidate_detail, expert_result, max_ttc_risk):
        normalized = expert_result.get("normalized_output", {})
        decision = normalized.get("adversary_decision", {})
        main_mode = normalized.get("most_likely_collision_mode", {})
        top_modes = normalized.get("top_collision_modes", [])
        guidance = normalized.get("adv_generator_guidance", {})

        ttc_score = float(candidate_detail.get("risk_score", 0.0))
        if max_ttc_risk > 1e-6:
            ttc_score = ttc_score / max_ttc_risk
        reasoning_score = (
            0.45 * float(decision.get("participation_score", 0.0))
            + 0.35 * float(main_mode.get("collision_score", 0.0))
            + 0.20 * self._confidence_label_to_score(main_mode.get("confidence", "low"))
        )
        top_fit = self._fit_label_to_score((top_modes[0] if top_modes else {}).get("cat_advgen_fit", "low"))
        guidance_fit = self._fit_label_to_score(guidance.get("cat_advgen_fit", "low"))
        fit_score = 0.5 * top_fit + 0.5 * guidance_fit
        candidate_score = (
            float(self.args.collision_expert_ttc_weight) * ttc_score
            + float(self.args.collision_expert_reasoning_weight) * reasoning_score
            + float(self.args.collision_expert_fit_weight) * fit_score
        )
        if not bool(decision.get("should_select", False)):
            candidate_score *= 0.35
        return dict(
            ttc_score=float(ttc_score),
            reasoning_score=float(reasoning_score),
            fit_score=float(fit_score),
            candidate_score=float(candidate_score),
        )

    def _scene_assessment_to_candidate_output(self, detail, scene_signature, scene_selection_output, scene_assessment):
        scene_assessment = scene_assessment or {}
        recommendation_score = self._clip_unit_score(
            scene_assessment.get(
                "recommendation_score",
                scene_assessment.get("participation_score", 0.0),
            )
        )
        participation_score = self._clip_unit_score(
            scene_assessment.get("participation_score", recommendation_score)
        )
        collision_score = self._clip_unit_score(
            scene_assessment.get("collision_score", recommendation_score)
        )
        confidence = str(scene_assessment.get("confidence", "medium")).strip().lower() or "medium"
        if confidence not in {"low", "medium", "high"}:
            confidence = "medium"
        cat_advgen_fit = str(scene_assessment.get("cat_advgen_fit", "medium")).strip().lower() or "medium"
        if cat_advgen_fit not in {"low", "medium", "high"}:
            cat_advgen_fit = "medium"
        should_select = bool(scene_assessment.get("should_select", recommendation_score >= 0.55))
        try:
            priority_rank_hint = int(scene_assessment.get("priority_rank_hint", detail.get("rank_by_ttc", 1)) or detail.get("rank_by_ttc", 1))
        except (TypeError, ValueError):
            priority_rank_hint = int(detail.get("rank_by_ttc", 1))
        coordination_role = str(scene_assessment.get("coordination_role", "")).strip().lower()
        if not coordination_role:
            coordination_role = "primary" if priority_rank_hint == 1 and should_select else ("support" if should_select else "none")

        conflict_window = scene_assessment.get("conflict_window_sec", [0.0, 0.0]) or [0.0, 0.0]
        if not isinstance(conflict_window, (list, tuple)) or len(conflict_window) != 2:
            conflict_window = [0.0, 0.0]
        try:
            conflict_window = [float(conflict_window[0]), float(conflict_window[1])]
        except (TypeError, ValueError):
            conflict_window = [0.0, 0.0]
        if conflict_window[0] > conflict_window[1]:
            conflict_window = [conflict_window[1], conflict_window[0]]

        scenario_id = str(scene_assessment.get("scenario_id", "")).strip()
        scenario_name = str(scene_assessment.get("scenario_name", "")).strip()
        intent_label = str(scene_assessment.get("intent_label", "")).strip()
        guidance_text = str(scene_assessment.get("guidance_text", "")).strip()
        target_relative_zone = str(
            scene_assessment.get("target_relative_zone", scene_signature.get("target_relative_zone", ""))
        ).strip()
        if not target_relative_zone:
            target_relative_zone = str(scene_signature.get("target_relative_zone", "")).strip()
        if not intent_label:
            intent_label = str(scene_signature.get("trigger_behavior", "")).strip()

        top_collision_modes = [
            {
                "rank": 1,
                "scenario_id": scenario_id,
                "scenario_name": scenario_name,
                "intent_label": intent_label,
                "collision_score": collision_score,
                "cat_advgen_fit": cat_advgen_fit,
            }
        ]
        for rank in (2, 3):
            top_collision_modes.append(
                {
                    "rank": rank,
                    "scenario_id": scenario_id,
                    "scenario_name": scenario_name,
                    "intent_label": intent_label,
                    "collision_score": float(np.clip(collision_score * (0.82 if rank == 2 else 0.68), 0.0, 1.0)),
                    "cat_advgen_fit": cat_advgen_fit,
                }
            )

        if "cross" in intent_label.lower():
            trajectory_priority = "timing_first"
            proxy_focus = "crossing_conflict"
        elif "merge" in intent_label.lower() or "lane" in intent_label.lower() or "cut" in intent_label.lower():
            trajectory_priority = "gap_first"
            proxy_focus = "lane_merge_conflict"
        elif "rear" in intent_label.lower():
            trajectory_priority = "collision_first"
            proxy_focus = "rear_approach_conflict"
        else:
            trajectory_priority = "collision_first"
            proxy_focus = "crossing_conflict" if "intersection" in str(scene_signature.get("road_context", "")).lower() else "lane_merge_conflict"

        return {
            "task": "ego_collision_mode_assessment_for_multi_adversary_generation",
            "scene_id": scene_signature.get("scene_id", ""),
            "candidate_opponent_id": detail.get("track_id", ""),
            "scene_understanding": {
                "scene_type": str(scene_signature.get("road_context", "")).strip(),
                "interaction_summary": str(scene_signature.get("scene_summary", "")).strip(),
                "main_risk_source": str(scene_signature.get("trigger_behavior", "")).strip(),
            },
            "adversary_decision": {
                "should_select": should_select,
                "participation_score": participation_score,
                "priority_rank_hint": int(np.clip(priority_rank_hint, 1, 3)),
                "suggested_num_adversaries": int(
                    np.clip(
                        int(scene_selection_output.get("recommended_num_adversaries", 1) or 1),
                        1,
                        int(np.clip(int(self.args.num_adversaries), 1, 3)),
                    )
                ),
                "coordination_role": coordination_role,
                "conflict_window_sec": conflict_window,
            },
            "most_likely_collision_mode": {
                "scenario_id": scenario_id,
                "scenario_name": scenario_name,
                "intent_label": intent_label,
                "collision_score": collision_score,
                "confidence": confidence,
                "score_gap_to_second": float(np.clip(collision_score * 0.25, 0.0, 1.0)),
            },
            "top_collision_modes": top_collision_modes,
            "adv_generator_guidance": {
                "intent_label": intent_label,
                "target_relative_zone": target_relative_zone,
                "preferred_time_window_sec": conflict_window,
                "selection_bias": [],
                "recommended_behavior_tags": [],
                "avoid_behavior_tags": [],
                "naturalness_constraints": [],
                "cat_advgen_fit": cat_advgen_fit,
                "trajectory_scoring_priority": trajectory_priority,
                "collision_proxy_focus": proxy_focus,
                "fallback_policy": "use_backup_candidate",
                "expected_conflict_horizon_steps": [0, 0],
                "guidance_text": guidance_text,
            },
        }

    def _build_scene_level_candidate_evaluations(self, scenario_data, shortlist_for_expert, max_candidates):
        scene_candidate_entries = []
        for detail in shortlist_for_expert:
            scene_candidate_entries.append(
                {
                    "track_id": detail["track_id"],
                    "detail": detail,
                    "scene_signature": build_candidate_scene_signature(
                        scenario_data,
                        candidate_track_id=detail["track_id"],
                        candidate_detail=detail,
                        candidate_vehicle_count=len(shortlist_for_expert),
                        max_adversaries_allowed=max_candidates,
                    ),
                }
            )

        scene_result = self._evaluate_collision_expert_scene_selection(
            scenario_data,
            scene_candidate_entries,
            max_candidates=max_candidates,
        )
        scene_selection_output = scene_result.get("normalized_output", {}) or {}
        assessment_lookup = {
            str(item.get("track_id", "")): item
            for item in (scene_selection_output.get("candidate_assessments") or [])
            if isinstance(item, dict) and item.get("track_id")
        }
        scene_priority_order = [
            str(track_id)
            for track_id in (scene_selection_output.get("candidate_priority_order") or [])
            if str(track_id)
        ]
        priority_rank = {track_id: idx for idx, track_id in enumerate(scene_priority_order)}
        max_ttc_risk = max((detail.get("risk_score", 0.0) for detail in shortlist_for_expert), default=1.0)

        candidate_evaluations = []
        for entry in scene_candidate_entries:
            detail = entry["detail"]
            assessment = assessment_lookup.get(detail["track_id"], {})
            expert_output = self._scene_assessment_to_candidate_output(
                detail,
                entry["scene_signature"],
                scene_selection_output,
                assessment,
            )
            score_bundle = self._score_collision_expert_candidate(
                detail,
                {"normalized_output": expert_output},
                max_ttc_risk,
            )
            candidate_evaluations.append(
                {
                    "track_id": detail["track_id"],
                    "detail": detail,
                    "ttc_sec": detail.get("ttc_sec", float("inf")),
                    "distance_m": detail.get("distance_m", float("inf")),
                    "risk_score": detail.get("risk_score", 0.0),
                    "rank_by_ttc": detail.get("rank_by_ttc", len(candidate_evaluations) + 1),
                    "candidate_score": score_bundle["candidate_score"],
                    "ttc_score": score_bundle["ttc_score"],
                    "reasoning_score": score_bundle["reasoning_score"],
                    "fit_score": score_bundle["fit_score"],
                    "scene_level_recommendation_score": float(assessment.get("recommendation_score", 0.0) or 0.0),
                    "expert_should_select": bool((expert_output.get("adversary_decision") or {}).get("should_select", False)),
                    "expert_suggested_num_adversaries": int((expert_output.get("adversary_decision") or {}).get("suggested_num_adversaries", 1)),
                    "expert_output": expert_output,
                    "scene_signature": entry["scene_signature"],
                    "raw_response": scene_result.get("raw_text", ""),
                    "parse_error": scene_result.get("error"),
                }
            )

        candidate_evaluations.sort(
            key=lambda item: (
                int(item.get("expert_should_select", False)),
                -priority_rank.get(item["track_id"], len(priority_rank)),
                item.get("scene_level_recommendation_score", 0.0),
                item.get("candidate_score", 0.0),
                -item["detail"].get("rank_by_ttc", 999),
            ),
            reverse=True,
        )
        return scene_result, candidate_evaluations

    def _derive_scene_selection_from_candidate_prompts(self, candidate_evaluations, max_candidates):
        ranked = sorted(
            candidate_evaluations,
            key=lambda item: (
                int(item.get("expert_should_select", False)),
                float(item.get("candidate_score", 0.0)),
                -int((item.get("detail") or {}).get("rank_by_ttc", 999)),
            ),
            reverse=True,
        )
        selected = [item for item in ranked if item.get("expert_should_select", False)]
        primary = selected[0] if selected else ranked[0]
        decision = (primary.get("expert_output", {}) or {}).get("adversary_decision", {}) or {}
        recommended_num = int(
            np.clip(
                int(decision.get("suggested_num_adversaries", 1) or 1),
                1,
                max_candidates,
            )
        )
        primary_role = str(decision.get("coordination_role", "none")).strip().lower() or "none"
        rationale = (
            f"Use the top candidate prompt from {primary.get('track_id', '')}; "
            f"role={primary_role}; "
            f"suggested_num_adversaries={recommended_num}."
        )
        return {
            "task": "scene_level_adversary_count_selection_from_candidate_prompt",
            "scene_id": str((primary.get("scene_signature", {}) or {}).get("scene_id", "")),
            "recommended_num_adversaries": recommended_num,
            "candidate_priority_order": [str(item.get("track_id", "")) for item in ranked[:max_candidates]],
            "scene_confidence": str(
                ((primary.get("expert_output", {}) or {}).get("most_likely_collision_mode", {}) or {}).get("confidence", "medium")
            ).strip().lower() or "medium",
            "scene_rationale": rationale,
            "source_track_id": str(primary.get("track_id", "")),
        }

    def _normalize_primary_support_role(self, role, is_primary=False, stage=1):
        role = str(role or "").strip().lower()
        if is_primary or role in {"primary", "lead", "main", "conflict_focused_lead", "conflict_focus"}:
            return "primary"
        if stage >= 2 and bool(getattr(self.args, "support_roles_enabled", False)):
            if role in {"rear_pressure", "rear-pressure", "rear pressure", "pressure"}:
                return "rear_pressure"
            if role in {"blocker", "support", "secondary", "assist", "shadow", "merge_interferer", "crossing_trigger"}:
                return "blocker"
        if role in {"support", "secondary", "assist", "shadow", "blocker", "rear_pressure", "merge_interferer", "crossing_trigger"}:
            return "support"
        return "none"

    def _build_primary_support_assignment(self, scene_selection_output, candidate_evaluations, max_candidates):
        scene_selection_output = scene_selection_output or {}
        stage = int(getattr(self.args, "primary_support_stage", 0))
        candidate_ids = [str(item.get("track_id", "")) for item in candidate_evaluations if item.get("track_id")]
        candidate_lookup = {str(item.get("track_id")): item for item in candidate_evaluations}
        priority_order = [
            str(track_id)
            for track_id in (scene_selection_output.get("candidate_priority_order") or [])
            if str(track_id) in candidate_lookup
        ]
        for track_id in candidate_ids:
            if track_id not in priority_order:
                priority_order.append(track_id)

        raw_primary = str(scene_selection_output.get("primary_opponent_id", "") or "").strip()
        primary_id = raw_primary if raw_primary in candidate_lookup else ""
        if not primary_id:
            selected = [
                item for item in candidate_evaluations
                if bool(item.get("expert_should_select", False))
            ]
            primary_id = str((selected[0] if selected else candidate_evaluations[0]).get("track_id", "")) if candidate_evaluations else ""

        role_assignments = {}
        raw_roles = scene_selection_output.get("role_assignments") or {}
        if isinstance(raw_roles, dict):
            role_assignments = {str(k): str(v).strip().lower() for k, v in raw_roles.items()}
        support_ids = []
        raw_supports = scene_selection_output.get("support_opponent_ids") or []
        if isinstance(raw_supports, list):
            for track_id in raw_supports:
                track_id = str(track_id)
                if track_id in candidate_lookup and track_id != primary_id and track_id not in support_ids:
                    support_ids.append(track_id)

        if not support_ids:
            for track_id in priority_order:
                if track_id == primary_id:
                    continue
                item = candidate_lookup.get(track_id, {})
                role = role_assignments.get(track_id)
                if role is None:
                    role = ((item.get("expert_output") or {}).get("adversary_decision") or {}).get("coordination_role")
                should_select = bool(item.get("expert_should_select", False))
                normalized_role = self._normalize_primary_support_role(role, is_primary=False, stage=stage)
                if should_select or normalized_role in {"support", "blocker", "rear_pressure"}:
                    support_ids.append(track_id)
                if len(support_ids) >= 2:
                    break

        filtered_support_ids = []
        support_filter_rejections = []
        primary_item = candidate_lookup.get(primary_id, {})
        for track_id in support_ids:
            if track_id == primary_id:
                continue
            keep_support, rejection_reason = support_respects_primary_corridor(
                primary_item,
                candidate_lookup.get(track_id, {}),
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

        support_ids = filtered_support_ids[: max(0, min(max_candidates - 1, 2))]
        final_roles = {}
        for track_id in candidate_ids:
            final_roles[track_id] = "none"
        if primary_id:
            final_roles[primary_id] = "primary"
        for track_id in support_ids:
            raw_role = role_assignments.get(track_id)
            if raw_role is None:
                item = candidate_lookup.get(track_id, {})
                raw_role = ((item.get("expert_output") or {}).get("adversary_decision") or {}).get("coordination_role")
            final_roles[track_id] = self._normalize_primary_support_role(raw_role, is_primary=False, stage=stage)
            if final_roles[track_id] == "none":
                final_roles[track_id] = "support"
            if stage >= 2 and bool(getattr(self.args, "support_roles_enabled", False)) and final_roles[track_id] == "support":
                item = candidate_lookup.get(track_id, {}) or {}
                signature = item.get("scene_signature", {}) or {}
                zone = str(signature.get("target_relative_zone", "")).lower()
                trigger = str(signature.get("trigger_behavior", "")).lower()
                if "rear" in zone or "rear" in trigger or "following" in trigger:
                    final_roles[track_id] = "rear_pressure"
                else:
                    final_roles[track_id] = "blocker"

        schema_valid = bool(
            primary_id
            and primary_id in candidate_lookup
            and scene_selection_output.get("schema_valid", True)
        )
        fallback_used = not schema_valid
        fallback_reason = "" if schema_valid else "invalid_or_missing_primary_support_schema"
        if fallback_used and primary_id:
            support_ids = []
            for track_id in final_roles:
                final_roles[track_id] = "primary" if track_id == primary_id else "none"

        support_guidance = scene_selection_output.get("support_guidance", {}) or {}
        support_guidance = dict(support_guidance)
        support_guidance.setdefault("selection_policy", "distinct_corridor_support")
        support_guidance.setdefault("must_not_share_primary_corridor", True)
        support_guidance.setdefault("prefer_non_overlapping_path_space", True)
        if support_filter_rejections:
            support_guidance["runtime_rejected_supports"] = support_filter_rejections

        return {
            "enabled": bool(getattr(self.args, "primary_support_enabled", False)),
            "stage": int(stage),
            "primary_opponent_id": primary_id,
            "support_opponent_ids": support_ids,
            "role_assignments": final_roles,
            "target_collision_mode": str(scene_selection_output.get("target_collision_mode", "") or ""),
            "target_relative_zone": str(scene_selection_output.get("target_relative_zone", "") or ""),
            "conflict_window_sec": scene_selection_output.get("conflict_window_sec", [0.0, 0.0]),
            "primary_guidance": scene_selection_output.get("primary_guidance", {}) or {},
            "support_guidance": support_guidance,
            "single_collider_intent": bool(scene_selection_output.get("single_collider_intent", True)),
            "schema_valid": bool(schema_valid),
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
        }

    def _clip_unit_score(self, value):
        try:
            return float(np.clip(float(value), 0.0, 1.0))
        except Exception:
            return 0.0

    def _track_state_at_current_index(self, scenario_data, track_id):
        metadata = scenario_data["metadata"]
        current_time_index = int(metadata.get("current_time_index", 10))
        track = self._get_scenario_track(scenario_data, track_id)
        if not track:
            return None
        valid = track["state"]["valid"]
        if not (0 <= current_time_index < len(valid) and bool(valid[current_time_index])):
            return None
        state = track["state"]
        position = np.asarray(state["position"][current_time_index][:2], dtype=np.float32)
        velocity = np.asarray(state["velocity"][current_time_index][:2], dtype=np.float32)
        heading = float(np.asarray(state["heading"][current_time_index], dtype=np.float32))
        return {
            "track_id": track_id,
            "position": position,
            "velocity": velocity,
            "heading": heading,
            "speed_mps": float(np.linalg.norm(velocity)),
        }

    def _get_scenario_lane_segment_bank(self, scenario_data):
        cache_key = self._make_scene_cache_key(scenario_data)
        cached = self.roadway_cache.get(cache_key)
        if cached is not None:
            return cached

        raw_map_features = scenario_data.get("map_features", {}) or {}
        grouped = {}
        for _, feature in raw_map_features.items():
            try:
                feature_type = MDMapTypeConvert[feature["type"]]
            except Exception:
                continue
            if feature_type not in LANE_MAP_TYPES:
                continue
            if feature_type in [17]:
                polyline = feature["position"]
            elif feature_type in [18, 19]:
                polyline = feature["polygon"]
            else:
                polyline = feature["polyline"]
            polyline = np.asarray(polyline, dtype=np.float32)
            if polyline.ndim != 2 or len(polyline) == 0:
                continue
            grouped.setdefault(id(polyline), polyline[:, :2].copy())

        lane_polylines = [poly for poly in grouped.values() if len(poly) >= 1]
        lane_segment_bank = _build_segment_bank(lane_polylines)
        self.roadway_cache[cache_key] = lane_segment_bank
        return lane_segment_bank

    def _track_recent_world_points(self, scenario_data, track_id):
        metadata = scenario_data["metadata"]
        current_time_index = int(metadata.get("current_time_index", 10))
        track = self._get_scenario_track(scenario_data, track_id)
        if not track:
            return None, None
        state = track["state"]
        valid = np.asarray(state["valid"], dtype=bool).reshape(-1)
        if not (0 <= current_time_index < len(valid) and bool(valid[current_time_index])):
            return None, None
        current = np.asarray(state["position"][current_time_index][:2], dtype=np.float32)
        start_idx = max(0, current_time_index - 3)
        recent_points = []
        for idx in range(start_idx, current_time_index + 1):
            if idx < len(valid) and bool(valid[idx]):
                recent_points.append(np.asarray(state["position"][idx][:2], dtype=np.float32))
        if not recent_points:
            recent_points = [current.copy()]
        return current, np.asarray(recent_points, dtype=np.float32)

    def _candidate_roadway_plausibility_from_scenario(self, scenario_data, track_id, max_lane_distance=12.0):
        lane_segment_bank = self._get_scenario_lane_segment_bank(scenario_data)
        current_world, recent_world = self._track_recent_world_points(scenario_data, track_id)
        if lane_segment_bank is None or current_world is None:
            return {
                "on_road": True,
                "current_lane_distance_m": None,
                "recent_lane_distance_m": None,
                "max_lane_distance_m": float(max_lane_distance),
            }
        current_lane_distance = float(_min_distance_to_segment_bank(current_world, lane_segment_bank))
        recent_lane_distance = float(np.min(_min_distance_to_segment_bank(recent_world, lane_segment_bank)))
        on_road = bool(
            current_lane_distance <= float(max_lane_distance)
            or recent_lane_distance <= float(max_lane_distance)
        )
        return {
            "on_road": on_road,
            "current_lane_distance_m": current_lane_distance,
            "recent_lane_distance_m": recent_lane_distance,
            "max_lane_distance_m": float(max_lane_distance),
        }

    def _filter_offroad_candidate_details(self, scenario_data, candidate_details, max_lane_distance=12.0):
        kept = []
        filtered = []
        for detail in candidate_details:
            track_id = detail.get("track_id", "")
            roadway_detail = self._candidate_roadway_plausibility_from_scenario(
                scenario_data,
                track_id,
                max_lane_distance=float(max_lane_distance),
            )
            enriched = dict(detail)
            enriched["roadway_detail"] = roadway_detail
            enriched["roadway_ok"] = bool(roadway_detail.get("on_road", True))
            if enriched["roadway_ok"]:
                kept.append(enriched)
            else:
                filtered.append(enriched)
        return kept, filtered

    def _pairwise_motion_features(self, state_a, state_b, eps=0.1):
        if state_a is None or state_b is None:
            return {
                "distance_m": float("inf"),
                "closing_speed_mps": 0.0,
                "ttc_sec": float("inf"),
                "pair_risk_score": 0.0,
                "heading_delta_deg": 180.0,
            }
        rel = np.asarray(state_b["position"], dtype=np.float32) - np.asarray(state_a["position"], dtype=np.float32)
        distance = float(np.linalg.norm(rel))
        rel_unit = rel / max(distance, 1e-6)
        rel_velocity = np.asarray(state_b["velocity"], dtype=np.float32) - np.asarray(state_a["velocity"], dtype=np.float32)
        closing_speed = float(max(0.0, -np.dot(rel_velocity, rel_unit)))
        ttc_sec = float(distance / max(closing_speed, eps)) if closing_speed > eps else float("inf")
        if math.isinf(ttc_sec):
            pair_risk = 0.0
        else:
            pair_risk = float(1.0 / (1.0 + max(ttc_sec, eps)))
        heading_delta = float(abs(math.degrees(_angle_diff(state_a["heading"], state_b["heading"]))))
        return {
            "distance_m": distance,
            "closing_speed_mps": closing_speed,
            "ttc_sec": ttc_sec,
            "pair_risk_score": pair_risk,
            "heading_delta_deg": heading_delta,
        }

    def _build_candidate_motion_detail(self, scenario_data, track_id, rank_by_ttc, source="derived_candidate"):
        metadata = scenario_data["metadata"]
        ego_id = metadata["sdc_id"]
        current_time_index = int(metadata.get("current_time_index", 10))
        ego_state = self._track_state_at_current_index(scenario_data, ego_id)
        candidate_state = self._track_state_at_current_index(scenario_data, track_id)
        motion = self._pairwise_motion_features(
            ego_state,
            candidate_state,
            eps=float(getattr(self.args, "ttc_eps", 0.1)),
        )
        ttc_sec = float(motion["ttc_sec"])
        eps = float(getattr(self.args, "ttc_eps", 0.1))
        return {
            "track_id": str(track_id),
            "ego_id": ego_id,
            "current_time_index": current_time_index,
            "distance_m": float(motion["distance_m"]),
            "closing_speed_mps": float(motion["closing_speed_mps"]),
            "ttc_sec": ttc_sec,
            "ego_speed_mps": float((ego_state or {}).get("speed_mps", 0.0)),
            "candidate_speed_mps": float((candidate_state or {}).get("speed_mps", 0.0)),
            "heading_delta_deg": float(motion["heading_delta_deg"]),
            "rank_by_ttc": int(rank_by_ttc),
            "risk_score": 0.0 if math.isinf(ttc_sec) else float(1.0 / max(ttc_sec, eps)),
            "candidate_source": source,
        }

    def _find_intervening_vehicle_details(self, scenario_data, target_ids, existing_ids, max_insertions=2):
        metadata = scenario_data["metadata"]
        ego_id = metadata["sdc_id"]
        tracks = scenario_data["tracks"]
        ego_state = self._track_state_at_current_index(scenario_data, ego_id)
        if ego_state is None:
            return []

        current_time_index = int(metadata.get("current_time_index", 10))
        details = []
        used_ids = set(str(track_id) for track_id in existing_ids)
        next_rank = len(used_ids) + 1
        for target_id in target_ids:
            target_id = str(target_id)
            target_state = self._track_state_at_current_index(scenario_data, target_id)
            if target_state is None:
                continue
            rel_target = np.asarray(target_state["position"], dtype=np.float32) - np.asarray(ego_state["position"], dtype=np.float32)
            target_distance = float(np.linalg.norm(rel_target))
            if target_distance < 8.0 or target_distance > 80.0:
                continue
            direction = rel_target / max(target_distance, 1e-6)

            best = None
            for track_id, track in tracks.items():
                track_id = str(track_id)
                if track_id in used_ids or track_id in {ego_id, target_id}:
                    continue
                if track.get("type") != "VEHICLE":
                    continue
                other_state = self._track_state_at_current_index(scenario_data, track_id)
                if other_state is None:
                    continue
                rel_other = np.asarray(other_state["position"], dtype=np.float32) - np.asarray(ego_state["position"], dtype=np.float32)
                longitudinal = float(np.dot(rel_other, direction))
                if longitudinal <= 2.0 or longitudinal >= target_distance - 1.0:
                    continue
                lateral = float(np.linalg.norm(rel_other - longitudinal * direction))
                if lateral > 3.5:
                    continue
                heading_gap = abs(math.degrees(_angle_diff(float(other_state["heading"]), float(target_state["heading"]))))
                if heading_gap > 35.0:
                    continue
                # Prefer the closest vehicle that physically lies between ego and
                # the target. In a queue/following conflict this vehicle is often
                # the feasible collider, while the farther target would hit it first.
                score = (longitudinal, lateral, heading_gap)
                if best is None or score < best[0]:
                    best = (score, track_id, longitudinal, lateral, heading_gap)

            if best is None:
                continue
            _, blocker_id, longitudinal, lateral, heading_gap = best
            detail = self._build_candidate_motion_detail(
                scenario_data,
                blocker_id,
                rank_by_ttc=next_rank,
                source="intervening_vehicle",
            )
            detail.update(
                intervenes_for_track_id=target_id,
                intervening_longitudinal_m=float(longitudinal),
                intervening_lateral_m=float(lateral),
                intervening_heading_gap_deg=float(heading_gap),
            )
            details.append(detail)
            used_ids.add(blocker_id)
            next_rank += 1
            if len(details) >= int(max_insertions):
                break
        return details

    def _candidate_kb_match_score(self, expert_output):
        expert_output = expert_output or {}
        decision = expert_output.get("adversary_decision", {}) or {}
        main_mode = expert_output.get("most_likely_collision_mode", {}) or {}
        top_modes = expert_output.get("top_collision_modes", []) or []
        guidance = expert_output.get("adv_generator_guidance", {}) or {}
        participation = self._clip_unit_score(decision.get("participation_score", 0.0))
        collision = self._clip_unit_score(main_mode.get("collision_score", 0.0))
        confidence = self._clip_unit_score(self._confidence_label_to_score(main_mode.get("confidence", "low")))
        top_fit = self._fit_label_to_score((top_modes[0] if top_modes else {}).get("cat_advgen_fit", "low"))
        guidance_fit = self._fit_label_to_score(guidance.get("cat_advgen_fit", "low"))
        fit_score = self._clip_unit_score(0.5 * top_fit + 0.5 * guidance_fit)
        kb_score = (
            0.40 * participation
            + 0.30 * collision
            + 0.20 * fit_score
            + 0.10 * confidence
        )
        if not bool(decision.get("should_select", False)):
            kb_score *= 0.20
        return self._clip_unit_score(kb_score)

    def _candidate_should_select(self, item):
        if "expert_should_select" in (item or {}):
            return bool(item.get("expert_should_select", False))
        expert_output = (item or {}).get("expert_output", {}) or {}
        decision = expert_output.get("adversary_decision", {}) or {}
        return bool(decision.get("should_select", False))

    def _normalized_inverse_distance_score(self, distance_m, max_inverse_distance, eps=1e-3):
        if not math.isfinite(float(distance_m)):
            return 0.0
        inv_distance = 1.0 / max(float(distance_m), eps)
        return self._clip_unit_score(inv_distance / max(max_inverse_distance, eps))

    def _normalized_ttc_score(self, detail, max_ttc_risk, eps=0.1):
        ttc_sec = float((detail or {}).get("ttc_sec", float("inf")))
        if math.isinf(ttc_sec):
            return 0.0
        ttc_risk = 1.0 / max(ttc_sec, eps)
        return self._clip_unit_score(ttc_risk / max(max_ttc_risk, eps))

    def _build_personalized_candidate_pagerank(self, candidate_entries, personalization_scores):
        if not candidate_entries:
            return {}, {}
        candidate_ids = [item["track_id"] for item in candidate_entries]
        n = len(candidate_ids)
        if n == 1:
            track_id = candidate_ids[0]
            return {track_id: 1.0}, {}

        affinity = np.zeros((n, n), dtype=np.float32)
        pair_debug = {}
        max_pair_distance = max(
            (item.get("state", {}) or {}).get("distance_to_ego_m", 0.0)
            for item in candidate_entries
        ) if candidate_entries else 1.0
        max_pair_distance = max(float(max_pair_distance), 1.0)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                state_i = candidate_entries[i].get("state")
                state_j = candidate_entries[j].get("state")
                pair_motion = self._pairwise_motion_features(
                    state_i,
                    state_j,
                    eps=float(getattr(self.args, "ttc_eps", 0.1)),
                )
                distance_score = float(np.exp(-pair_motion["distance_m"] / max(20.0, max_pair_distance)))
                closing_score = self._clip_unit_score(pair_motion["pair_risk_score"] * 2.0)
                heading_score = self._clip_unit_score(1.0 - pair_motion["heading_delta_deg"] / 180.0)
                affinity[i, j] = (
                    0.55 * distance_score
                    + 0.25 * closing_score
                    + 0.20 * heading_score
                )
                pair_debug[f"{candidate_ids[i]}->{candidate_ids[j]}"] = {
                    "distance_score": float(distance_score),
                    "closing_score": float(closing_score),
                    "heading_score": float(heading_score),
                    "affinity": float(affinity[i, j]),
                }

        row_sums = affinity.sum(axis=1, keepdims=True)
        stochastic = np.divide(
            affinity,
            np.clip(row_sums, a_min=1e-6, a_max=None),
            out=np.full_like(affinity, 1.0 / max(n - 1, 1)),
            where=row_sums > 1e-6,
        )
        personalization = np.asarray(
            [max(float(personalization_scores.get(track_id, 0.0)), 1e-6) for track_id in candidate_ids],
            dtype=np.float32,
        )
        personalization = personalization / np.clip(personalization.sum(), a_min=1e-6, a_max=None)
        pagerank = personalization.copy()
        damping = 0.35
        for _ in range(25):
            pagerank = damping * personalization + (1.0 - damping) * stochastic.T.dot(pagerank)
        pagerank = pagerank / np.clip(pagerank.sum(), a_min=1e-6, a_max=None)
        return (
            {track_id: float(score) for track_id, score in zip(candidate_ids, pagerank)},
            pair_debug,
        )

    def _pairwise_set_interaction_score(self, first_item, second_item):
        first_state = first_item.get("state")
        second_state = second_item.get("state")
        pair_motion = self._pairwise_motion_features(
            first_state,
            second_state,
            eps=float(getattr(self.args, "ttc_eps", 0.1)),
        )
        zone_i = str((first_item.get("scene_signature", {}) or {}).get("target_relative_zone", "")).strip().lower()
        zone_j = str((second_item.get("scene_signature", {}) or {}).get("target_relative_zone", "")).strip().lower()
        role_i = str(((first_item.get("expert_output", {}) or {}).get("adversary_decision", {}) or {}).get("coordination_role", "")).strip().lower()
        role_j = str(((second_item.get("expert_output", {}) or {}).get("adversary_decision", {}) or {}).get("coordination_role", "")).strip().lower()
        zone_score = 1.0 if zone_i and zone_j and zone_i != zone_j else 0.45
        support_like = {"support", "secondary", "assist", "blocker", "shadow"}
        if role_i in support_like and role_j and role_j not in support_like:
            role_score = 1.0
        elif role_j in support_like and role_i and role_i not in support_like:
            role_score = 1.0
        elif role_i and role_j and role_i != role_j:
            role_score = 0.75
        elif role_i == role_j and role_i:
            role_score = 0.45
        else:
            role_score = 0.35

        def _window_center(output):
            decision = (output or {}).get("adversary_decision", {}) or {}
            window = decision.get("conflict_window_sec", [0.0, 0.0]) or [0.0, 0.0]
            if isinstance(window, (list, tuple)) and len(window) == 2:
                return 0.5 * (float(window[0]) + float(window[1]))
            return 0.0

        center_i = _window_center(first_item.get("expert_output", {}))
        center_j = _window_center(second_item.get("expert_output", {}))
        window_score = self._clip_unit_score(1.0 - abs(center_i - center_j) / 3.0)
        pair_proximity = float(np.exp(-pair_motion["distance_m"] / 25.0))
        interaction_score = (
            0.30 * pair_proximity
            + 0.25 * zone_score
            + 0.25 * role_score
            + 0.20 * window_score
            - 0.50 * pair_motion["pair_risk_score"]
        )
        if not self._candidate_should_select(first_item):
            interaction_score -= 0.20
        if not self._candidate_should_select(second_item):
            interaction_score -= 0.20
        interaction_score = float(np.clip(interaction_score, -1.0, 1.0))
        return interaction_score, {
            "pair_distance_m": float(pair_motion["distance_m"]),
            "pair_ttc_sec": float(pair_motion["ttc_sec"]),
            "pair_collision_risk": float(pair_motion["pair_risk_score"]),
            "zone_score": float(zone_score),
            "role_score": float(role_score),
            "window_score": float(window_score),
            "pair_proximity": float(pair_proximity),
            "interaction_score": interaction_score,
        }

    def _aggregate_candidate_sets_with_collision_formula(self, scenario_data, candidate_evaluations, max_candidates, desired_size=None):
        if not candidate_evaluations:
            return [], [], {}

        max_ttc_risk = max(
            max(float((item.get("detail") or {}).get("risk_score", 0.0)), 0.0)
            for item in candidate_evaluations
        )
        max_ttc_risk = max(max_ttc_risk, 1e-6)
        max_inverse_distance = max(
            (
                0.0
                if not math.isfinite(float((item.get("detail") or {}).get("distance_m", float("inf"))))
                else 1.0 / max(float((item.get("detail") or {}).get("distance_m", float("inf"))), 1e-3)
            )
            for item in candidate_evaluations
        )
        max_inverse_distance = max(max_inverse_distance, 1e-6)

        enriched_items = []
        for item in candidate_evaluations:
            detail = item.get("detail") or {}
            track_id = item["track_id"]
            state = self._track_state_at_current_index(scenario_data, track_id) or {}
            if state:
                state["distance_to_ego_m"] = float(detail.get("distance_m", np.inf))
            relative_distance_weight = self._normalized_inverse_distance_score(
                detail.get("distance_m", float("inf")),
                max_inverse_distance,
            )
            ttc_score = self._normalized_ttc_score(detail, max_ttc_risk)
            enriched_item = dict(item)
            enriched_item["state"] = state
            enriched_item["relative_distance_weight"] = float(relative_distance_weight)
            enriched_item["ttc_score"] = float(ttc_score)
            enriched_item["kb_match_score"] = float(self._candidate_kb_match_score(item.get("expert_output", {})))
            enriched_item["legacy_candidate_score"] = float(item.get("candidate_score", 0.0))
            enriched_items.append(enriched_item)
        for item in enriched_items:
            item["candidate_score"] = float(
                float(self.args.collision_expert_scene_distance_weight) * item["relative_distance_weight"]
                + float(self.args.collision_expert_scene_ttc_weight) * item["ttc_score"]
                + float(self.args.collision_expert_scene_kb_weight) * item["kb_match_score"]
            )
            if not self._candidate_should_select(item):
                item["candidate_score"] *= 0.20

        pairwise_scores = {}
        pairwise_details = {}
        for first_item, second_item in combinations(enriched_items, 2):
            ordered_ids = tuple(sorted((first_item["track_id"], second_item["track_id"])))
            score, detail = self._pairwise_set_interaction_score(first_item, second_item)
            pairwise_scores[ordered_ids] = float(score)
            pairwise_details[f"{ordered_ids[0]}|{ordered_ids[1]}"] = detail

        candidate_lookup = {item["track_id"]: item for item in enriched_items}
        should_select_ids = [
            item["track_id"]
            for item in enriched_items
            if self._candidate_should_select(item)
        ]
        evaluated_sets = []
        best_combo_ids = []
        best_score = -float("inf")
        best_combo_breakdown = {}

        ranked_ids = [
            item["track_id"]
            for item in sorted(
                enriched_items,
                key=lambda item: (
                    int(self._candidate_should_select(item)),
                    item["candidate_score"],
                    -int((item.get("detail") or {}).get("rank_by_ttc", 999)),
                ),
                reverse=True,
            )
        ]

        target_size = None
        if desired_size is not None:
            try:
                target_size = int(np.clip(int(desired_size), 1, max_candidates))
            except (TypeError, ValueError):
                target_size = None

        if not should_select_ids and ranked_ids:
            fallback_track_id = ranked_ids[0]
            best_combo_ids = [fallback_track_id]
            best_combo_breakdown = {
                "track_ids": [fallback_track_id],
                "size": 1,
                "single_sum": float(candidate_lookup[fallback_track_id]["candidate_score"]),
                "pair_sum": 0.0,
                "set_score": float(candidate_lookup[fallback_track_id]["candidate_score"]),
                "pair_terms": [],
                "fallback_reason": "all_candidates_marked_unselectable",
            }
        else:
            if target_size is not None:
                subset_sizes = [min(target_size, len(ranked_ids))]
            else:
                subset_sizes = list(range(1, min(max_candidates, len(ranked_ids)) + 1))
            for subset_size in subset_sizes:
                for combo_ids in combinations(ranked_ids, subset_size):
                    if should_select_ids and not any(track_id in should_select_ids for track_id in combo_ids):
                        continue
                    combo_items = [candidate_lookup[track_id] for track_id in combo_ids]
                    single_sum = sum(item["candidate_score"] for item in combo_items)
                    pair_sum = 0.0
                    pair_terms = []
                    for first_id, second_id in combinations(combo_ids, 2):
                        ordered_ids = tuple(sorted((first_id, second_id)))
                        pair_score = float(pairwise_scores.get(ordered_ids, 0.0))
                        pair_sum += pair_score
                        pair_terms.append({
                            "pair": [ordered_ids[0], ordered_ids[1]],
                            "omega_ij": pair_score,
                        })
                    set_score = float(single_sum + float(self.args.collision_expert_pair_weight) * pair_sum)
                    evaluated_entry = {
                        "track_ids": list(combo_ids),
                        "size": int(subset_size),
                        "single_sum": float(single_sum),
                        "pair_sum": float(pair_sum),
                        "set_score": set_score,
                        "pair_terms": pair_terms,
                    }
                    evaluated_sets.append(evaluated_entry)
                    if set_score > best_score:
                        best_score = set_score
                        best_combo_ids = list(combo_ids)
                        best_combo_breakdown = dict(evaluated_entry)

        if not best_combo_ids and ranked_ids:
            fallback_track_id = ranked_ids[0]
            best_combo_ids = [fallback_track_id]
            best_combo_breakdown = {
                "track_ids": [fallback_track_id],
                "size": 1,
                "single_sum": float(candidate_lookup[fallback_track_id]["candidate_score"]),
                "pair_sum": 0.0,
                "set_score": float(candidate_lookup[fallback_track_id]["candidate_score"]),
                "pair_terms": [],
                "fallback_reason": "no_positive_should_select_candidate",
            }

        order_map = {track_id: idx for idx, track_id in enumerate(ranked_ids)}
        best_items = [candidate_lookup[track_id] for track_id in best_combo_ids]
        best_items.sort(
            key=lambda item: (
                order_map.get(item["track_id"], len(order_map)),
                -item["candidate_score"],
            )
        )
        enriched_items.sort(
            key=lambda item: (
                int(self._candidate_should_select(item)),
                item["candidate_score"],
                -int((item.get("detail") or {}).get("rank_by_ttc", 999)),
            ),
            reverse=True,
        )
        aggregation_debug = {
            "formula": {
                "single_candidate": "s_j = lambda_1 * omega_ego_j + lambda_2 * r_j + lambda_3 * k_j",
                "candidate_set": "F(S) = sum_j s_j + mu * sum_{i<j} omega_ij",
                "lambda_1_relative_distance": float(self.args.collision_expert_scene_distance_weight),
                "lambda_2_ttc": float(self.args.collision_expert_scene_ttc_weight),
                "lambda_3_kb_match": float(self.args.collision_expert_scene_kb_weight),
                "mu_pair_interaction": float(self.args.collision_expert_pair_weight),
                "omega_ego_j": "normalized inverse relative distance",
                "r_j": "normalized simple 2D TTC score from relative distance / relative speed",
                "k_j": "Collision Expert knowledge score",
            },
            "relative_distance_weights": {
                item["track_id"]: float(item["relative_distance_weight"])
                for item in enriched_items
            },
            "ttc_scores": {
                item["track_id"]: float(item["ttc_score"])
                for item in enriched_items
            },
            "kb_match_scores": {
                item["track_id"]: float(item["kb_match_score"])
                for item in enriched_items
            },
            "pairwise_interactions": pairwise_details,
            "evaluated_sets": sorted(evaluated_sets, key=lambda item: item["set_score"], reverse=True),
            "best_set": best_combo_breakdown,
        }
        return best_items, enriched_items, aggregation_debug

    def _select_with_ttc_collision_expert(self, scenario_data):
        ordered_ids, shortlist = self._ordered_interest_candidates(
            scenario_data,
            max_candidates=max(4, int(getattr(self.args, "collision_expert_topk", 3))),
        )
        detail_map = {detail["track_id"]: detail for detail in shortlist}
        shortlist_limit = max(1, int(getattr(self.args, "collision_expert_topk", 3)))
        shortlist_for_expert = []
        seen_shortlist_ids = set()
        for track_id in ordered_ids:
            if track_id in detail_map and track_id not in seen_shortlist_ids:
                shortlist_for_expert.append(detail_map[track_id])
                seen_shortlist_ids.add(track_id)
            if len(shortlist_for_expert) >= shortlist_limit:
                break
        for detail in shortlist:
            track_id = detail["track_id"]
            if track_id in seen_shortlist_ids:
                continue
            shortlist_for_expert.append(detail)
            seen_shortlist_ids.add(track_id)
            if len(shortlist_for_expert) >= shortlist_limit:
                break
        scene_result, candidate_evaluations = self._build_scene_level_candidate_evaluations(
            scenario_data,
            shortlist_for_expert,
            max_candidates=int(np.clip(int(self.args.num_adversaries), 1, 3)),
        )
        best = candidate_evaluations[0]
        scene_selection_output = scene_result.get("normalized_output", {}) or {}
        recommended_num_adversaries = int(
            np.clip(
                int(scene_selection_output.get("recommended_num_adversaries", 1) or 1),
                1,
                int(np.clip(int(self.args.num_adversaries), 1, 3)),
            )
        )

        selector_prefix = str(getattr(self.args, "opponent_selector", "ttc") or "ttc")
        selection_info = {
            "selector": f"{selector_prefix}_collision_expert",
            "ego_id": scenario_data["metadata"]["sdc_id"],
            "current_time_index": int(scenario_data["metadata"].get("current_time_index", 10)),
            "selected_track_id": best["track_id"],
            "selected_score": best["candidate_score"],
            "selected_selector_risk": best.get("risk_score"),
            "selected_uiram_risk": (best.get("detail") or {}).get("uiram_risk"),
            "selected_ttc_sec": best["ttc_sec"],
            "selected_distance_m": best["distance_m"],
            "ttc_eps": float(getattr(self.args, "ttc_eps", 0.1)),
            "candidate_ranking": shortlist,
            "expert_candidate_evaluations": candidate_evaluations,
            "selected_expert_output": best["expert_output"],
            "selected_scene_signature": best["scene_signature"],
            "selected_raw_response": best["raw_response"],
            "expert_scene_recommended_num_adversaries": recommended_num_adversaries,
            "scene_selection_output": scene_selection_output,
            "scene_selection_signature": scene_result.get("scene_signature", {}),
            "scene_selection_raw_response": scene_result.get("raw_text", ""),
        }
        return best["track_id"], selection_info

    def _zone_match_score(self, expected_zone, actual_zone):
        expected_zone = str(expected_zone or "").strip().lower()
        actual_zone = str(actual_zone or "").strip().lower()
        if not expected_zone or not actual_zone:
            return 0.5
        if expected_zone == actual_zone:
            return 1.0
        families = [
            {"front", "front_left", "front_right"},
            {"rear", "rear_left", "rear_right"},
        ]
        for family in families:
            if expected_zone in family and actual_zone in family:
                return 0.65
        return 0.15

    def _intent_alignment_score(self, intent_label, zone, heading_delta_deg):
        intent = str(intent_label or "").strip().lower()
        zone = str(zone or "").strip().lower()
        if "crossing" in intent:
            return float(np.clip(1.0 - abs(heading_delta_deg - 90.0) / 90.0, 0.0, 1.0))
        if "rear" in intent:
            return 1.0 if zone in {"rear", "front"} and heading_delta_deg <= 25.0 else 0.3
        if "merge" in intent or "cut_in" in intent or "lane" in intent:
            return 1.0 if zone in {"front_left", "front_right", "rear_left", "rear_right"} and heading_delta_deg <= 45.0 else 0.35
        return 0.5

    def _trajectory_collection(self, trajectories):
        if trajectories is None:
            return []
        if isinstance(trajectories, np.ndarray):
            if trajectories.ndim == 0:
                return []
            return [trajectories[idx] for idx in range(len(trajectories))]
        try:
            return list(trajectories)
        except TypeError:
            return []

    def _select_av_reference_trajectory(self, trajs_AV, probs_AV):
        trajs_AV = self._trajectory_collection(trajs_AV)
        if len(trajs_AV) == 0:
            return None, -1

        av_index = 0
        if probs_AV is not None and len(probs_AV) > 0:
            try:
                av_index = int(np.argmax(np.asarray(probs_AV, dtype=np.float32)))
            except Exception:
                av_index = 0
        av_index = int(np.clip(av_index, 0, len(trajs_AV) - 1))

        try:
            traj_AV = np.nan_to_num(
                np.asarray(trajs_AV[av_index], dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        except (TypeError, ValueError):
            return None, av_index
        if traj_AV.ndim != 2 or traj_AV.shape[1] < 2 or len(traj_AV) == 0:
            return None, av_index
        return traj_AV, av_index

    def _trajectory_guidance_score(self, traj_OV, trajs_AV, probs_AV, expert_assessment):
        if not expert_assessment:
            return 0.0
        guidance = expert_assessment.get("adv_generator_guidance", {})
        main_mode = expert_assessment.get("most_likely_collision_mode", {})
        if len(trajs_AV) == 0:
            return 0.0
        if len(probs_AV) > 0:
            av_index = int(np.argmax(np.asarray(probs_AV)))
            av_index = min(av_index, len(trajs_AV) - 1)
        else:
            av_index = 0
        traj_AV = np.asarray(trajs_AV[av_index], dtype=np.float32)
        traj_OV = np.asarray(traj_OV, dtype=np.float32)
        common_steps = min(len(traj_OV), len(traj_AV))
        if common_steps <= 2:
            return 0.0
        traj_OV = traj_OV[:common_steps]
        traj_AV = traj_AV[:common_steps]
        dists = np.linalg.norm(traj_OV - traj_AV, axis=1)
        conflict_step = int(np.argmin(dists))

        expected_steps = guidance.get("expected_conflict_horizon_steps", [0, 0])
        if isinstance(expected_steps, (list, tuple)) and len(expected_steps) == 2 and int(expected_steps[1]) > 0:
            start_step = int(expected_steps[0])
            end_step = int(expected_steps[1])
        else:
            preferred_window = guidance.get("preferred_time_window_sec", [0.0, 0.0])
            if isinstance(preferred_window, (list, tuple)) and len(preferred_window) == 2 and float(preferred_window[1]) > 0:
                start_step = int(round(float(preferred_window[0]) / 0.1))
                end_step = int(round(float(preferred_window[1]) / 0.1))
            else:
                start_step, end_step = 0, 0
        if end_step > 0 and start_step <= end_step:
            if start_step <= conflict_step <= end_step:
                time_score = 1.0
            else:
                gap = min(abs(conflict_step - start_step), abs(conflict_step - end_step))
                time_score = float(np.clip(1.0 - gap / 20.0, 0.0, 1.0))
        else:
            time_score = 0.5

        yaw_AV = get_polyline_yaw(traj_AV)
        yaw_OV = get_polyline_yaw(traj_OV)
        ego_heading = float(yaw_AV[min(conflict_step, len(yaw_AV) - 1)])
        ov_heading = float(yaw_OV[min(conflict_step, len(yaw_OV) - 1)])
        rel = np.asarray(traj_OV[conflict_step] - traj_AV[conflict_step], dtype=np.float32)
        rotation = np.array(
            [
                [math.cos(ego_heading), math.sin(ego_heading)],
                [-math.sin(ego_heading), math.cos(ego_heading)],
            ],
            dtype=np.float32,
        )
        relative_local = rotation @ rel
        actual_zone = self._zone_match_score(
            guidance.get("target_relative_zone", ""),
            _zone_from_relative(relative_local),
        )
        heading_delta_deg = abs(math.degrees(_angle_diff(ov_heading, ego_heading)))
        intent_score = self._intent_alignment_score(
            guidance.get("intent_label") or main_mode.get("intent_label"),
            _zone_from_relative(relative_local),
            heading_delta_deg,
        )
        dynamics = _trajectory_dynamics_metrics(traj_OV)
        naturalness_penalty = max(
            max(0.0, dynamics["max_accel"] - 4.5) / 4.0,
            max(0.0, dynamics["max_lateral_accel"] - 3.5) / 3.0,
        )
        naturalness_score = float(np.clip(1.0 - naturalness_penalty, 0.0, 1.0))
        return float(0.40 * time_score + 0.25 * actual_zone + 0.20 * intent_score + 0.15 * naturalness_score)

    def _controller_conditioned_rerank_score(
        self,
        traj_OV,
        trajs_AV,
        probs_AV,
        primary_support_role,
        collision_proxy=0.0,
        distance_gate=4.0,
    ):
        if not bool(getattr(self.args, "controller_conditioned_rerank_enabled", False)):
            return 0.0, {"enabled": False}
        if len(trajs_AV) == 0:
            return 0.0, {"enabled": True, "reason": "no_ego_prediction"}

        traj_OV = np.asarray(traj_OV, dtype=np.float32)
        if len(probs_AV) > 0:
            av_index = int(np.argmax(np.asarray(probs_AV)))
            av_index = min(av_index, len(trajs_AV) - 1)
        else:
            av_index = 0
        traj_AV = np.asarray(trajs_AV[av_index], dtype=np.float32)
        common_steps = min(len(traj_OV), len(traj_AV))
        if common_steps <= 2:
            return 0.0, {"enabled": True, "reason": "short_trajectory"}

        ov_xy = traj_OV[:common_steps, :2]
        av_xy = traj_AV[:common_steps, :2]
        dists = np.linalg.norm(ov_xy - av_xy, axis=1)
        min_step = int(np.argmin(dists))
        min_distance = float(dists[min_step])
        conflict_time_sec = float(0.1 * min_step)
        profile = str(getattr(self.args, "controller_conditioned_profile", "generic") or "generic").strip().lower()
        role = str(primary_support_role or "primary").strip().lower()

        vel_OV = get_polyline_vel(ov_xy)
        vel_AV = get_polyline_vel(av_xy)
        rel_vec = np.asarray(ov_xy[min_step] - av_xy[min_step], dtype=np.float32)
        rel_norm = float(np.linalg.norm(rel_vec))
        rel_unit = rel_vec / max(rel_norm, 1e-6)
        closing_speed = float(max(0.0, -np.dot(vel_OV[min_step] - vel_AV[min_step], rel_unit)))
        closing_score = float(np.clip(closing_speed / 8.0, 0.0, 1.0))

        yaw_AV = get_polyline_yaw(av_xy)
        ego_heading = float(yaw_AV[min(min_step, len(yaw_AV) - 1)])
        rotation = np.array(
            [
                [math.cos(ego_heading), math.sin(ego_heading)],
                [-math.sin(ego_heading), math.cos(ego_heading)],
            ],
            dtype=np.float32,
        )
        relative_local = rotation @ rel_vec
        zone = _zone_from_relative(relative_local)
        front_or_side = 1.0 if zone in {"front", "front_left", "front_right", "rear_left", "rear_right"} else 0.35
        rear_pressure = 1.0 if zone in {"rear", "rear_left", "rear_right"} else 0.25

        target_distance = float(max(float(distance_gate) + 1.8, 5.5))
        near_band_score = float(np.exp(-abs(min_distance - target_distance) / 6.0))
        direct_pressure_score = float(np.clip(1.0 - min_distance / max(target_distance + 4.0, 1e-3), 0.0, 1.0))

        if profile == "idm":
            timing_center, timing_width = 2.2, 1.8
            controller_vulnerability = 0.45 * closing_score + 0.35 * direct_pressure_score + 0.20 * rear_pressure
        elif profile == "cruise":
            timing_center, timing_width = 1.8, 1.6
            controller_vulnerability = 0.45 * front_or_side + 0.35 * direct_pressure_score + 0.20 * closing_score
        elif profile == "expert":
            timing_center, timing_width = 2.4, 1.4
            controller_vulnerability = 0.35 * closing_score + 0.35 * near_band_score + 0.30 * front_or_side
        else:
            timing_center, timing_width = 2.0, 1.8
            controller_vulnerability = 0.40 * closing_score + 0.35 * direct_pressure_score + 0.25 * front_or_side

        timing_score = float(np.clip(1.0 - abs(conflict_time_sec - timing_center) / max(timing_width, 1e-3), 0.0, 1.0))
        if role in {"support", "blocker", "rear_pressure"}:
            escape_suppression = 0.45 * near_band_score + 0.35 * front_or_side + 0.20 * closing_score
            if role == "rear_pressure":
                escape_suppression = 0.45 * near_band_score + 0.35 * rear_pressure + 0.20 * closing_score
        else:
            escape_suppression = 0.35 * front_or_side + 0.35 * direct_pressure_score + 0.30 * closing_score

        rerank_weight = float(max(getattr(self.args, "controller_conditioned_rerank_weight", 0.15), 0.0))
        escape_weight = float(max(getattr(self.args, "controller_conditioned_escape_weight", 0.10), 0.0))
        timing_weight = float(max(getattr(self.args, "controller_conditioned_timing_weight", 0.10), 0.0))
        bonus = float(np.clip(
            rerank_weight * controller_vulnerability
            + escape_weight * escape_suppression
            + timing_weight * timing_score,
            0.0,
            0.75,
        ))
        if float(collision_proxy or 0.0) <= 0.0 and role not in {"support", "blocker", "rear_pressure"}:
            # Primary reranking should not promote non-collision candidates over
            # valid collision-proxy candidates. Fallback selection handles no-proxy cases.
            bonus *= 0.35
        return bonus, {
            "enabled": True,
            "profile": profile,
            "role": role,
            "score": float(bonus),
            "controller_vulnerability_score": float(controller_vulnerability),
            "escape_suppression_score": float(escape_suppression),
            "timing_score": float(timing_score),
            "conflict_time_sec": float(conflict_time_sec),
            "min_distance_m": float(min_distance),
            "closing_speed_mps": float(closing_speed),
            "zone": zone,
            "near_band_score": float(near_band_score),
            "direct_pressure_score": float(direct_pressure_score),
            "collision_proxy": float(collision_proxy or 0.0),
        }

    def _support_trajectory_interaction_score(
        self,
        traj_OV,
        trajs_AV,
        probs_AV,
        expert_assessment,
        support_role,
        primary_corridor_reference=None,
        current_storage=None,
        collision_proxy=0.0,
        distance_gate=4.0,
    ):
        if len(trajs_AV) == 0:
            return 0.0, {"reason": "no_ego_prediction"}

        traj_OV = np.asarray(traj_OV, dtype=np.float32)
        if len(probs_AV) > 0:
            av_index = int(np.argmax(np.asarray(probs_AV)))
            av_index = min(av_index, len(trajs_AV) - 1)
        else:
            av_index = 0
        traj_AV = np.asarray(trajs_AV[av_index], dtype=np.float32)
        common_steps = min(len(traj_OV), len(traj_AV))
        if common_steps <= 2:
            return 0.0, {"reason": "short_trajectory"}

        traj_OV = traj_OV[:common_steps, :2]
        traj_AV = traj_AV[:common_steps, :2]
        dists = np.linalg.norm(traj_OV - traj_AV, axis=1)
        min_step = int(np.argmin(dists))
        min_distance = float(dists[min_step])
        safe_distance = float(max(float(distance_gate) + 0.5, 3.5))
        collision_penalty = 1.0 if float(collision_proxy or 0.0) > 0.0 or min_distance <= safe_distance else 0.0

        # Supports should stay close enough to shape ego's feasible choices, but
        # outside the collision envelope. The target band is deliberately wider
        # than primary collision scoring.
        target_distance = float(max(float(distance_gate) + 2.5, 6.0))
        near_score = float(np.exp(-abs(min_distance - target_distance) / 5.0))
        if min_distance <= safe_distance:
            near_score *= 0.15

        guidance = (expert_assessment or {}).get("adv_generator_guidance", {}) or {}
        preferred_window = guidance.get("preferred_time_window_sec", [0.0, 0.0])
        if isinstance(preferred_window, (list, tuple)) and len(preferred_window) == 2 and float(preferred_window[1]) > 0:
            start_step = int(round(float(preferred_window[0]) / 0.1))
            end_step = int(round(float(preferred_window[1]) / 0.1))
            if start_step <= min_step <= end_step:
                timing_score = 1.0
            else:
                gap = min(abs(min_step - start_step), abs(min_step - end_step))
                timing_score = float(np.clip(1.0 - gap / 25.0, 0.0, 1.0))
        else:
            timing_score = 0.5

        yaw_AV = get_polyline_yaw(traj_AV)
        yaw_OV = get_polyline_yaw(traj_OV)
        ego_heading = float(yaw_AV[min(min_step, len(yaw_AV) - 1)])
        ov_heading = float(yaw_OV[min(min_step, len(yaw_OV) - 1)])
        rel = np.asarray(traj_OV[min_step] - traj_AV[min_step], dtype=np.float32)
        rotation = np.array(
            [
                [math.cos(ego_heading), math.sin(ego_heading)],
                [-math.sin(ego_heading), math.cos(ego_heading)],
            ],
            dtype=np.float32,
        )
        relative_local = rotation @ rel
        zone = _zone_from_relative(relative_local)
        heading_delta_deg = abs(math.degrees(_angle_diff(ov_heading, ego_heading)))
        role = str(support_role or "blocker").strip().lower()
        if role == "rear_pressure":
            zone_score = 1.0 if zone in {"rear", "rear_left", "rear_right"} else 0.25
            heading_score = float(np.clip(1.0 - heading_delta_deg / 45.0, 0.0, 1.0))
            role_score = 0.65 * zone_score + 0.35 * heading_score
        else:
            blocker_zones = {"front", "front_left", "front_right", "rear_left", "rear_right"}
            zone_score = 1.0 if zone in blocker_zones else 0.35
            # Blockers may be slightly angled, but very large heading mismatch is
            # less likely to form a stable escape-space constraint.
            heading_score = float(np.clip(1.0 - max(0.0, heading_delta_deg - 15.0) / 75.0, 0.0, 1.0))
            role_score = 0.70 * zone_score + 0.30 * heading_score

        vel_OV = get_polyline_vel(traj_OV)
        vel_AV = get_polyline_vel(traj_AV)
        rel_vec = np.asarray(traj_OV[min_step] - traj_AV[min_step], dtype=np.float32)
        rel_norm = float(np.linalg.norm(rel_vec))
        rel_unit = rel_vec / max(rel_norm, 1e-6)
        closing_speed = float(max(0.0, -np.dot(vel_OV[min_step] - vel_AV[min_step], rel_unit)))
        pressure_score = float(np.clip(closing_speed / 5.0, 0.0, 1.0))

        escape_blocker_score = 0.0
        escape_blocker_detail = {"enabled": False}
        if bool(getattr(self.args, "closed_loop_support_blocker_enabled", False)):
            target_block_distance = float(getattr(self.args, "closed_loop_support_blocker_target_distance", 5.2) or 5.2)
            path_dists = np.linalg.norm(traj_OV - traj_AV, axis=1)
            distance_band = float(np.exp(-abs(min_distance - target_block_distance) / 3.0))
            near_path_ratio = float(np.mean((path_dists >= safe_distance) & (path_dists <= target_block_distance + 2.5)))
            lateral_abs = float(abs(relative_local[1]))
            longitudinal_abs = float(abs(relative_local[0]))
            lateral_score = float(np.clip(lateral_abs / max(target_block_distance, 1e-3), 0.0, 1.0))
            longitudinal_score = float(np.exp(-longitudinal_abs / 12.0))
            non_collision_margin = float(np.clip((min_distance - safe_distance) / 3.0, 0.0, 1.0))
            if role == "rear_pressure":
                side_or_gap_score = 0.65 * zone_score + 0.35 * non_collision_margin
            else:
                side_or_gap_score = 0.45 * lateral_score + 0.30 * zone_score + 0.25 * longitudinal_score
            escape_blocker_score = float(np.clip(
                0.30 * distance_band
                + 0.25 * near_path_ratio
                + 0.25 * side_or_gap_score
                + 0.20 * pressure_score,
                0.0,
                1.0,
            ))
            if collision_penalty > 0.0:
                escape_blocker_score *= 0.20
            escape_blocker_detail = {
                "enabled": True,
                "score": float(escape_blocker_score),
                "target_distance_m": float(target_block_distance),
                "distance_band": float(distance_band),
                "near_path_ratio": float(near_path_ratio),
                "lateral_abs_m": float(lateral_abs),
                "longitudinal_abs_m": float(longitudinal_abs),
                "lateral_score": float(lateral_score),
                "longitudinal_score": float(longitudinal_score),
                "non_collision_margin": float(non_collision_margin),
                "side_or_gap_score": float(side_or_gap_score),
            }

        expert_guidance_score = self._trajectory_guidance_score(
            traj_OV,
            trajs_AV,
            probs_AV,
            expert_assessment,
        ) if expert_assessment else 0.0
        dynamics = _trajectory_dynamics_metrics(traj_OV)
        naturalness_penalty = max(
            max(0.0, dynamics["max_accel"] - 4.5) / 4.0,
            max(0.0, dynamics["max_lateral_accel"] - 3.5) / 3.0,
        )
        naturalness_score = float(np.clip(1.0 - naturalness_penalty, 0.0, 1.0))
        primary_overlap_metrics = self._compute_primary_corridor_overlap_metrics(
            traj_OV,
            primary_corridor_reference,
            current_storage,
        ) if current_storage is not None else {"available": False, "penalty": 0.0, "reason": "missing_current_storage"}
        primary_overlap_penalty = float(primary_overlap_metrics.get("penalty", 0.0) or 0.0)

        support_guidance_weight = float(getattr(self.args, "support_interaction_guidance_weight", 0.25))
        primary_overlap_weight = float(getattr(self.args, "support_primary_overlap_weight", 0.35))
        escape_blocker_weight = float(getattr(self.args, "closed_loop_support_blocker_weight", 0.0) or 0.0)
        score = (
            0.30 * near_score
            + 0.20 * timing_score
            + 0.20 * role_score
            + 0.15 * pressure_score
            + support_guidance_weight * expert_guidance_score
            + escape_blocker_weight * escape_blocker_score
            + 0.05 * naturalness_score
            - primary_overlap_weight * primary_overlap_penalty
            - 0.80 * collision_penalty
        )
        score = float(np.clip(score, 0.0, 1.5))
        return score, {
            "role": role,
            "score": score,
            "min_distance_m": min_distance,
            "min_step": int(min_step),
            "zone": zone,
            "near_score": float(near_score),
            "timing_score": float(timing_score),
            "role_score": float(role_score),
            "pressure_score": float(pressure_score),
            "escape_blocker_score": float(escape_blocker_score),
            "escape_blocker_weight": float(escape_blocker_weight),
            "escape_blocker_detail": escape_blocker_detail,
            "expert_guidance_score": float(expert_guidance_score),
            "naturalness_score": float(naturalness_score),
            "primary_overlap_penalty": float(primary_overlap_penalty),
            "primary_overlap_weight": float(primary_overlap_weight),
            "primary_corridor_overlap": primary_overlap_metrics,
            "collision_penalty": float(collision_penalty),
            "collision_proxy": float(collision_proxy or 0.0),
            "safe_distance_m": float(safe_distance),
            "target_distance_m": float(target_distance),
        }

    def _smooth_selected_future_heading(self, adv_past, adv_future, window=5, heading_blend=0.60):
        adv_past = np.nan_to_num(np.asarray(adv_past, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if adv_future.ndim != 2 or len(adv_future) < 3:
            return adv_future.copy(), {}

        anchor = adv_past[-1, :2] if len(adv_past) >= 1 else adv_future[0, :2]
        stacked = np.vstack([anchor[None, :], adv_future[:, :2]])
        step_vec = np.diff(stacked, axis=0)
        step_len = np.linalg.norm(step_vec, axis=1)
        raw_heading = np.unwrap(np.arctan2(step_vec[:, 1], step_vec[:, 0]))
        smooth_heading = moving_average(raw_heading, window)
        blend = float(np.clip(heading_blend, 0.0, 1.0))
        mixed_heading = (1.0 - blend) * raw_heading + blend * smooth_heading

        adjusted = adv_future.copy()
        current = anchor.astype(np.float32).copy()
        for idx in range(len(step_len)):
            if not np.isfinite(step_len[idx]) or step_len[idx] < 1e-6:
                adjusted[idx, :2] = current
                continue
            current = current + float(step_len[idx]) * np.asarray(
                [math.cos(float(mixed_heading[idx])), math.sin(float(mixed_heading[idx]))],
                dtype=np.float32,
            )
            adjusted[idx, :2] = current

        raw_total_heading_change = float(np.sum(np.abs(np.degrees(np.diff(raw_heading))))) if len(raw_heading) >= 2 else 0.0
        smooth_total_heading_change = float(np.sum(np.abs(np.degrees(np.diff(mixed_heading))))) if len(mixed_heading) >= 2 else 0.0
        detail = {
            "applied": True,
            "window": int(window),
            "heading_blend": float(blend),
            "raw_total_heading_change_deg": raw_total_heading_change,
            "smoothed_total_heading_change_deg": smooth_total_heading_change,
        }
        return adjusted.astype(np.float32), detail

    def _extend_selected_future_progress(
        self,
        adv_past,
        adv_future,
        dt=0.1,
        min_speed_ratio=0.40,
        min_speed_floor=1.0,
        min_speed_cap=3.5,
        max_scale=1.35,
        horizon_steps=20,
    ):
        adv_past = np.nan_to_num(np.asarray(adv_past, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if adv_future.ndim != 2 or len(adv_future) < 2 or len(adv_past) < 2:
            return adv_future.copy(), {}

        prev_step = np.asarray(adv_past[-1, :2] - adv_past[-2, :2], dtype=np.float32)
        prev_speed = float(np.linalg.norm(prev_step) / max(dt, 1e-6))
        if not np.isfinite(prev_speed):
            prev_speed = 0.0
        target_min_speed = float(
            np.clip(
                max(float(prev_speed) * float(min_speed_ratio), float(min_speed_floor)),
                0.0,
                float(min_speed_cap),
            )
        )
        adjusted = adv_future.copy()
        current = adv_past[-1, :2].astype(np.float32).copy()
        boosted_steps = 0
        for idx in range(min(len(adjusted), int(horizon_steps))):
            target = np.asarray(adjusted[idx, :2], dtype=np.float32)
            step = target - current
            step_norm = float(np.linalg.norm(step))
            if not np.isfinite(step_norm) or step_norm < 1e-6:
                adjusted[idx, :2] = current
                continue
            speed = step_norm / max(dt, 1e-6)
            if speed < target_min_speed:
                scale = min(float(target_min_speed / max(speed, 1e-3)), float(max_scale))
                target = current + step * scale
                adjusted[idx, :2] = target
                boosted_steps += 1
            current = adjusted[idx, :2]

        detail = {
            "applied": bool(boosted_steps > 0),
            "reference_speed_mps": float(prev_speed),
            "target_min_speed_mps": float(target_min_speed),
            "boosted_steps": int(boosted_steps),
            "horizon_steps": int(horizon_steps),
            "max_scale": float(max_scale),
        }
        return adjusted.astype(np.float32), detail

    def _resample_future_with_extra_progress(self, adv_future, extra_steps=10):
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if adv_future.ndim != 2 or len(adv_future) < 4 or int(extra_steps) <= 0:
            return adv_future.copy()

        tail_window = min(5, len(adv_future) - 1)
        tail_step = np.mean(np.diff(adv_future[-(tail_window + 1):, :2], axis=0), axis=0)
        if not np.all(np.isfinite(tail_step)) or float(np.linalg.norm(tail_step)) < 1e-4:
            tail_step = adv_future[-1, :2] - adv_future[-2, :2]
        if not np.all(np.isfinite(tail_step)) or float(np.linalg.norm(tail_step)) < 1e-4:
            return adv_future.copy()

        extra_positions = [
            adv_future[-1, :2] + tail_step * float(step_idx + 1)
            for step_idx in range(int(extra_steps))
        ]
        extended_xy = np.vstack([adv_future[:, :2], np.asarray(extra_positions, dtype=np.float32)])
        sample_idx = np.linspace(0.0, float(len(extended_xy) - 1), len(adv_future))
        base_idx = np.arange(len(extended_xy), dtype=np.float32)
        resampled = adv_future.copy()
        resampled[:, 0] = np.interp(sample_idx, base_idx, extended_xy[:, 0])
        resampled[:, 1] = np.interp(sample_idx, base_idx, extended_xy[:, 1])
        return resampled.astype(np.float32)

    def _scale_future_progress_from_anchor(self, adv_past, adv_future, scale):
        adv_past = np.nan_to_num(np.asarray(adv_past, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if adv_future.ndim != 2 or len(adv_future) < 2:
            return adv_future.copy()
        anchor = adv_past[-1, :2] if len(adv_past) else adv_future[0, :2]
        adjusted = adv_future.copy()
        adjusted[:, :2] = anchor + (adjusted[:, :2] - anchor) * float(scale)
        return adjusted.astype(np.float32)

    def _nudge_future_toward_ego_conflict(self, adv_future, trajs_AV, probs_AV, ratio=0.50, max_offset=2.2, window=8):
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        traj_AV, _ = self._select_av_reference_trajectory(trajs_AV, probs_AV)
        if adv_future.ndim != 2 or len(adv_future) < 4 or traj_AV is None:
            return adv_future.copy()

        common_steps = min(len(adv_future), len(traj_AV))
        if common_steps < 4:
            return adv_future.copy()

        rel = traj_AV[:common_steps, :2] - adv_future[:common_steps, :2]
        dists = np.linalg.norm(rel, axis=1)
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])
        if not np.isfinite(min_dist) or min_dist < 1e-4:
            return adv_future.copy()

        direction = rel[min_idx] / max(min_dist, 1e-6)
        magnitude = float(min(float(max_offset), max(0.0, min_dist - 0.5) * float(ratio)))
        if magnitude <= 1e-4:
            return adv_future.copy()

        idx = np.arange(len(adv_future), dtype=np.float32)
        sigma = max(float(window), 1.0)
        weights = np.exp(-0.5 * ((idx - float(min_idx)) / sigma) ** 2).reshape(-1, 1)
        adjusted = adv_future.copy()
        adjusted[:, :2] = adjusted[:, :2] + weights * direction.reshape(1, 2) * magnitude
        return adjusted.astype(np.float32)

    def _nudge_future_along_feedback_path(self, adv_future, trajs_AV, probs_AV, ratio=0.50, max_offset=2.6, window=10):
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        traj_AV, _ = self._select_av_reference_trajectory(trajs_AV, probs_AV)
        if adv_future.ndim != 2 or len(adv_future) < 4 or traj_AV is None:
            return adv_future.copy()

        common_steps = min(len(adv_future), len(traj_AV))
        if common_steps < 4:
            return adv_future.copy()

        rel = traj_AV[:common_steps, :2] - adv_future[:common_steps, :2]
        dists = np.linalg.norm(rel, axis=1)
        min_idx = int(np.argmin(dists))
        if not np.isfinite(float(dists[min_idx])):
            return adv_future.copy()

        offsets = np.zeros_like(adv_future[:, :2], dtype=np.float32)
        local_rel = rel.copy()
        local_norm = np.linalg.norm(local_rel, axis=1, keepdims=True)
        safe_unit = local_rel / np.maximum(local_norm, 1e-6)
        magnitude = np.minimum(local_norm, float(max_offset)) * float(ratio)
        idx = np.arange(common_steps, dtype=np.float32)
        sigma = max(float(window), 1.0)
        weights = np.exp(-0.5 * ((idx - float(min_idx)) / sigma) ** 2).reshape(-1, 1)
        offsets[:common_steps] = safe_unit * magnitude * weights

        adjusted = adv_future.copy()
        adjusted[:, :2] = adjusted[:, :2] + offsets
        return adjusted.astype(np.float32)

    def _feedback_path_pressure_metrics(self, adv_future, trajs_AV, probs_AV):
        adv_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        traj_AV, _ = self._select_av_reference_trajectory(trajs_AV, probs_AV)
        if adv_future.ndim != 2 or traj_AV is None:
            return {"min_path_distance": float("inf"), "near3_ratio": 0.0, "near5_ratio": 0.0, "pressure_score": 0.0}

        common_steps = min(len(adv_future), len(traj_AV))
        if common_steps <= 0:
            return {"min_path_distance": float("inf"), "near3_ratio": 0.0, "near5_ratio": 0.0, "pressure_score": 0.0}

        dists = np.linalg.norm(adv_future[:common_steps, :2] - traj_AV[:common_steps, :2], axis=1)
        pressure = float(np.mean(np.exp(-dists / 4.0)))
        return {
            "min_path_distance": float(np.min(dists)),
            "near3_ratio": float(np.mean(dists <= 3.0)),
            "near5_ratio": float(np.mean(dists <= 5.0)),
            "pressure_score": pressure,
        }

    def _trajectory_repair_is_physically_bounded(self, raw_future, candidate_future):
        if bool(getattr(self.args, "disable_physical_repair_bounds", False)):
            return True, {"disabled_by_ablation": True}
        raw_dyn = _trajectory_dynamics_metrics(raw_future)
        cand_dyn = _trajectory_dynamics_metrics(candidate_future)
        accel_limit = max(float(raw_dyn.get("max_accel", 0.0)) * 1.25 + 0.5, 5.0)
        lateral_limit = max(float(raw_dyn.get("max_lateral_accel", 0.0)) * 1.30 + 0.5, 5.0)
        jerk_limit = max(float(raw_dyn.get("max_jerk", 0.0)) * 1.50 + 1.0, 35.0)
        ok = (
            float(cand_dyn.get("max_accel", 0.0)) <= accel_limit
            and float(cand_dyn.get("max_lateral_accel", 0.0)) <= lateral_limit
            and float(cand_dyn.get("max_jerk", 0.0)) <= jerk_limit
        )
        return bool(ok), {
            "raw": raw_dyn,
            "candidate": cand_dyn,
            "accel_limit": float(accel_limit),
            "lateral_accel_limit": float(lateral_limit),
            "jerk_limit": float(jerk_limit),
        }

    def _repair_selected_near_miss_future(
        self,
        adv_past,
        adv_future,
        trajectory_constraint,
        trajs_AV,
        probs_AV,
        current_storage,
    ):
        if not bool(getattr(self.args, "near_miss_trajectory_repair", True)):
            return adv_future.copy(), {"enabled": False, "applied": False}

        raw_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_metrics = self._compute_selected_collision_metrics(raw_future, trajs_AV, probs_AV, current_storage)
        repair_distance = float(getattr(self.args, "near_miss_repair_distance", 6.0) or 6.0)
        if (
            not bool(raw_metrics.get("collision_any", False))
            and float(raw_metrics.get("min_distance", float("inf"))) > repair_distance
        ):
            return raw_future.copy(), {
                "enabled": True,
                "applied": False,
                "reason": "not_close_enough",
                "raw_metrics": raw_metrics,
            }

        raw_other = self._compute_other_vehicle_collision_info(raw_future, current_storage)
        raw_legality, raw_signal, _ = (
            trajectory_constraint.evaluate(raw_future) if trajectory_constraint is not None else (1.0, 1.0, {})
        )
        if float(raw_legality) <= 0 or float(raw_signal) <= 0 or not bool(raw_other.get("other_vehicle_safe", True)):
            return raw_future.copy(), {
                "enabled": True,
                "applied": False,
                "reason": "raw_selected_future_not_constraint_safe",
                "raw_metrics": raw_metrics,
                "raw_other_vehicle_info": raw_other,
                "raw_legality_mask": float(raw_legality),
                "raw_signal_mask": float(raw_signal),
            }

        candidates = [("raw", raw_future.copy())]
        extra_steps = int(getattr(self.args, "near_miss_repair_extra_steps", 10) or 10)
        max_scale = float(getattr(self.args, "near_miss_repair_max_scale", 1.20) or 1.20)
        candidates.append((f"resample_plus_{extra_steps}", self._resample_future_with_extra_progress(raw_future, extra_steps=extra_steps)))
        for scale in np.linspace(1.05, max_scale, 4):
            candidates.append((f"scale_{float(scale):.2f}", self._scale_future_progress_from_anchor(adv_past, raw_future, float(scale))))
        for ratio in (0.35, 0.55, 0.75):
            candidates.append((
                f"ego_conflict_nudge_{ratio:.2f}",
                self._nudge_future_toward_ego_conflict(raw_future, trajs_AV, probs_AV, ratio=ratio),
            ))

        best_name = "raw"
        best_future = raw_future.copy()
        best_metrics = raw_metrics
        best_score = float(raw_metrics.get("collision_proxy", 0.0)) * 10.0 - float(raw_metrics.get("min_distance", 1e6))
        tried = []
        for name, candidate in candidates[1:]:
            legality_mask, signal_mask, _ = (
                trajectory_constraint.evaluate(candidate) if trajectory_constraint is not None else (1.0, 1.0, {})
            )
            other_info = self._compute_other_vehicle_collision_info(candidate, current_storage)
            bounded, dyn_detail = self._trajectory_repair_is_physically_bounded(raw_future, candidate)
            metrics = self._compute_selected_collision_metrics(candidate, trajs_AV, probs_AV, current_storage)
            score = float(metrics.get("collision_proxy", 0.0)) * 10.0 - float(metrics.get("min_distance", 1e6))
            valid = (
                float(legality_mask) > 0
                and float(signal_mask) > 0
                and bool(other_info.get("other_vehicle_safe", True))
                and bounded
            )
            tried.append({
                "name": name,
                "valid": bool(valid),
                "score": float(score),
                "metrics": metrics,
                "legality_mask": float(legality_mask),
                "signal_mask": float(signal_mask),
                "other_vehicle_info": other_info,
                "dynamics": dyn_detail,
            })
            if valid and score > best_score + 0.10:
                best_name = name
                best_future = candidate.astype(np.float32)
                best_metrics = metrics
                best_score = score

        applied = best_name != "raw"
        return best_future.astype(np.float32), {
            "enabled": True,
            "applied": bool(applied),
            "selected_variant": best_name,
            "raw_metrics": raw_metrics,
            "repaired_metrics": best_metrics,
            "tried": tried,
        }

    def _closed_loop_terminal_nudge_selected_future(
        self,
        adv_past,
        adv_future,
        trajectory_constraint,
        trajs_AV,
        probs_AV,
        current_storage,
        closed_loop_feedback_info,
        primary_support_role="",
    ):
        if not bool(getattr(self.args, "closed_loop_terminal_nudge_enabled", False)):
            return adv_future.copy(), {"enabled": False, "applied": False}
        if not bool((closed_loop_feedback_info or {}).get("applied", False)):
            return adv_future.copy(), {"enabled": True, "applied": False, "reason": "no_closed_loop_feedback"}
        if str(primary_support_role or "").strip().lower() in {"support", "blocker", "rear_pressure"}:
            return adv_future.copy(), {"enabled": True, "applied": False, "reason": "support_role_skipped"}

        raw_future = np.nan_to_num(np.asarray(adv_future, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_legality, raw_signal, _ = (
            trajectory_constraint.evaluate(raw_future) if trajectory_constraint is not None else (1.0, 1.0, {})
        )
        raw_other = self._compute_other_vehicle_collision_info(raw_future, current_storage)
        if float(raw_legality) <= 0 or float(raw_signal) <= 0 or not bool(raw_other.get("other_vehicle_safe", True)):
            return raw_future.copy(), {
                "enabled": True,
                "applied": False,
                "reason": "raw_future_not_constraint_safe",
                "raw_legality_mask": float(raw_legality),
                "raw_signal_mask": float(raw_signal),
                "raw_other_vehicle_info": raw_other,
            }

        max_offset = float(getattr(self.args, "closed_loop_terminal_nudge_max_offset", 3.2) or 3.2)
        max_ratio = float(getattr(self.args, "closed_loop_terminal_nudge_max_ratio", 0.9) or 0.9)
        extra_steps = int(getattr(self.args, "closed_loop_terminal_nudge_extra_steps", 16) or 16)
        ratio_values = sorted(set([
            float(np.clip(max_ratio * 0.55, 0.20, 1.50)),
            float(np.clip(max_ratio * 0.80, 0.25, 1.50)),
            float(np.clip(max_ratio, 0.30, 1.60)),
        ]))
        window_values = [6, 10, 16]

        candidates = [("raw", raw_future.copy())]
        for ratio in ratio_values:
            for window in window_values:
                candidates.append((
                    f"terminal_point_nudge_r{ratio:.2f}_w{window}",
                    self._nudge_future_toward_ego_conflict(raw_future, trajs_AV, probs_AV, ratio=ratio, max_offset=max_offset, window=window),
                ))
                candidates.append((
                    f"terminal_path_nudge_r{ratio:.2f}_w{window}",
                    self._nudge_future_along_feedback_path(raw_future, trajs_AV, probs_AV, ratio=ratio, max_offset=max_offset, window=window),
                ))

        if extra_steps > 0:
            progressed = self._resample_future_with_extra_progress(raw_future, extra_steps=extra_steps)
            candidates.append((f"terminal_resample_plus_{extra_steps}", progressed))
            for ratio in ratio_values[-2:]:
                candidates.append((
                    f"terminal_resample_path_nudge_r{ratio:.2f}",
                    self._nudge_future_along_feedback_path(progressed, trajs_AV, probs_AV, ratio=ratio, max_offset=max_offset, window=12),
                ))

        def score_candidate(candidate):
            metrics = self._compute_selected_collision_metrics(candidate, trajs_AV, probs_AV, current_storage)
            dynamic = self._compute_selected_dynamic_ttc_metrics(
                candidate,
                trajs_AV,
                probs_AV,
                eps=float(getattr(self.args, "ttc_eps", 0.1)),
            )
            pressure = self._feedback_path_pressure_metrics(candidate, trajs_AV, probs_AV)
            ttc = float(dynamic.get("dynamic_ttc_sec", float("inf")))
            ttc_score = 0.0 if not np.isfinite(ttc) else float(np.clip(1.0 - ttc / 3.0, 0.0, 1.0))
            min_distance = float(metrics.get("min_distance", float("inf")))
            close_score = float(np.clip(1.0 - min_distance / 6.0, 0.0, 1.0))
            score = (
                14.0 * float(metrics.get("collision_proxy", 0.0))
                + 3.0 * float(bool(metrics.get("collision_any", False)))
                + 2.0 * close_score
                + 1.5 * float(pressure.get("pressure_score", 0.0))
                + 1.0 * float(pressure.get("near3_ratio", 0.0))
                + 0.8 * ttc_score
            )
            return float(score), metrics, dynamic, pressure

        best_name = "raw"
        best_future = raw_future.copy()
        best_score, best_metrics, best_dynamic, best_pressure = score_candidate(raw_future)
        tried = []
        for name, candidate in candidates[1:]:
            legality_mask, signal_mask, _ = (
                trajectory_constraint.evaluate(candidate) if trajectory_constraint is not None else (1.0, 1.0, {})
            )
            other_info = self._compute_other_vehicle_collision_info(candidate, current_storage)
            bounded, dyn_detail = self._trajectory_repair_is_physically_bounded(raw_future, candidate)
            score, metrics, dynamic, pressure = score_candidate(candidate)
            valid = (
                float(legality_mask) > 0
                and float(signal_mask) > 0
                and bool(other_info.get("other_vehicle_safe", True))
                and bounded
            )
            tried.append({
                "name": name,
                "valid": bool(valid),
                "score": float(score),
                "metrics": metrics,
                "dynamic_ttc": dynamic,
                "pressure": pressure,
                "legality_mask": float(legality_mask),
                "signal_mask": float(signal_mask),
                "other_vehicle_info": other_info,
                "dynamics": dyn_detail,
            })
            if valid and score > best_score + 0.05:
                best_name = name
                best_future = candidate.astype(np.float32)
                best_score = score
                best_metrics = metrics
                best_dynamic = dynamic
                best_pressure = pressure

        return best_future.astype(np.float32), {
            "enabled": True,
            "applied": bool(best_name != "raw"),
            "selected_variant": best_name,
            "raw_score": float(score_candidate(raw_future)[0]),
            "selected_score": float(best_score),
            "selected_metrics": best_metrics,
            "selected_dynamic_ttc": best_dynamic,
            "selected_pressure": best_pressure,
            "max_offset": float(max_offset),
            "max_ratio": float(max_ratio),
            "extra_steps": int(extra_steps),
            "tried": tried,
        }

    def _prune_implausible_selected_items(self, selected_items, scene_selection_output=None):
        if not selected_items:
            return [], {}

        source_track_id = ""
        if isinstance(scene_selection_output, dict):
            source_track_id = str(scene_selection_output.get("source_track_id", "") or "")

        primary_item = None
        if source_track_id:
            for item in selected_items:
                if str(item.get("track_id")) == source_track_id:
                    primary_item = item
                    break
        if primary_item is None:
            primary_item = max(
                selected_items,
                key=lambda item: float(item.get("candidate_score", 0.0)),
            )

        support_like = {"support", "secondary", "assist", "blocker", "shadow"}
        kept_items = [primary_item]
        pruned_items = []

        primary_signature = primary_item.get("scene_signature", {}) or {}
        primary_output = primary_item.get("expert_output", {}) or {}
        primary_decision = (primary_output.get("adversary_decision", {}) or {})
        primary_mode = (primary_output.get("most_likely_collision_mode", {}) or {})
        primary_zone = str(primary_signature.get("target_relative_zone", "")).strip().lower()
        primary_role = str(primary_decision.get("coordination_role", "")).strip().lower()
        primary_intent = str(primary_mode.get("intent_label", "")).strip().lower()
        primary_heading = float(primary_signature.get("heading_delta_deg", 0.0) or 0.0)
        primary_score = max(float(primary_item.get("candidate_score", 0.0)), 1e-6)

        for item in selected_items:
            if item["track_id"] == primary_item["track_id"]:
                continue

            signature = item.get("scene_signature", {}) or {}
            output = item.get("expert_output", {}) or {}
            decision = (output.get("adversary_decision", {}) or {})
            mode = (output.get("most_likely_collision_mode", {}) or {})
            zone = str(signature.get("target_relative_zone", "")).strip().lower()
            role = str(decision.get("coordination_role", "")).strip().lower()
            intent = str(mode.get("intent_label", "")).strip().lower()
            heading = float(signature.get("heading_delta_deg", 0.0) or 0.0)
            score = float(item.get("candidate_score", 0.0))
            score_ratio = score / primary_score
            heading_gap = abs(heading - primary_heading)

            keep = False
            keep_reason = ""
            if (
                (role in support_like or primary_role in support_like)
                and bool(decision.get("should_select", False))
                and score_ratio >= 0.55
            ):
                keep = True
                keep_reason = "support_role"
            elif zone and zone == primary_zone and heading_gap <= 35.0 and score_ratio >= 0.70:
                keep = True
                keep_reason = "same_zone_similar_heading"
            elif intent and intent == primary_intent and heading_gap <= 30.0 and score_ratio >= 0.75:
                keep = True
                keep_reason = "same_intent_similar_heading"

            if keep:
                item = dict(item)
                item["plausibility_keep_reason"] = keep_reason
                kept_items.append(item)
            else:
                pruned_items.append(
                    {
                        "track_id": item["track_id"],
                        "candidate_score": score,
                        "score_ratio_to_primary": float(score_ratio),
                        "zone": zone,
                        "primary_zone": primary_zone,
                        "intent": intent,
                        "primary_intent": primary_intent,
                        "heading_delta_deg": heading,
                        "primary_heading_delta_deg": primary_heading,
                        "heading_gap_deg": float(heading_gap),
                        "role": role,
                        "primary_role": primary_role,
                        "reason": "implausible_additional_candidate",
                    }
                )

        kept_items = sorted(
            kept_items,
            key=lambda item: float(item.get("candidate_score", 0.0)),
            reverse=True,
        )
        return kept_items, {
            "primary_track_id": primary_item.get("track_id"),
            "kept_track_ids": [item.get("track_id") for item in kept_items],
            "pruned_candidates": pruned_items,
        }

    def _ensure_storage_for_candidate(self, adv_agent, selection_info):
        key = self._make_storage_key(self.env.current_seed, adv_agent)
        if key not in self.storage:
            self.storage[key] = self._build_storage_for_opponent(adv_agent, selection_info)
        return key

    def _evaluate_candidate_proxy(self, adv_agent, selection_info, mode='train'):
        previous_key = self.current_storage_key
        candidate_key = self._ensure_storage_for_candidate(adv_agent, selection_info)
        self.current_storage_key = candidate_key
        self.generate(mode=mode)
        proxy_info = dict(self.last_generate_info)
        self.current_storage_key = previous_key
        return proxy_info

    def _resolve_opponent_selection(self, opponent_track_id=None, selection_info=None):
        if opponent_track_id is not None:
            if selection_info is None:
                selection_info = {
                    "selector": "manual_override",
                    "selected_track_id": opponent_track_id,
                }
            return opponent_track_id, selection_info

        cache_key = (
            int(self.env.current_seed),
            str(self.args.opponent_selector),
            int(getattr(self.args, "ttc_topk", 6)),
            float(getattr(self.args, "ttc_eps", 0.1)),
            bool(getattr(self.args, "collision_expert_enabled", False)),
            int(getattr(self.args, "collision_expert_topk", 3)),
            str(getattr(self.args, "collision_expert_model_dir", "")),
            str(getattr(self.args, "collision_expert_prompt_path", "")),
        )
        cached = self.selection_cache.get(cache_key)
        if cached is not None:
            return cached

        scenario_data = self.env.engine.data_manager._scenario[self.env.current_seed]
        if self.args.collision_expert_enabled:
            resolved = self._select_with_ttc_collision_expert(scenario_data)
        else:
            adv_agent, base_selection_info = select_opponent_from_scenario(
                scenario_data,
                selector=self.args.opponent_selector,
                step_interval=self.args.ttc_eps,
            )
            resolved = (adv_agent, base_selection_info)

        self.selection_cache[cache_key] = resolved
        return resolved

    def _ordered_interest_candidates(self, scenario_data, max_candidates):
        metadata = scenario_data["metadata"]
        ego_id = metadata["sdc_id"]
        tracks = scenario_data["tracks"]
        ordered = []
        interest_ids = []
        for track_id in metadata.get("objects_of_interest", []):
            if track_id == ego_id:
                continue
            if track_id not in tracks or tracks[track_id].get("type") != "VEHICLE":
                continue
            if track_id not in ordered:
                ordered.append(track_id)
                interest_ids.append(track_id)
        selector_name = str(getattr(self.args, "opponent_selector", "ttc") or "ttc")
        raw_shortlist = shortlist_opponents_by_selector(
            scenario_data,
            selector=selector_name,
            topk=max(max_candidates, int(getattr(self.args, "ttc_topk", 6))),
            eps=float(getattr(self.args, "ttc_eps", 0.1)),
            horizon_seconds=float(getattr(self.args, "uiram_horizon_sec", 4.0)),
            step_interval=float(getattr(self.args, "ttc_eps", 0.1)),
        )
        shortlist = [dict(detail) for detail in raw_shortlist]
        detail_ids = {str(detail.get("track_id")) for detail in shortlist}

        for track_id in interest_ids:
            str_track_id = str(track_id)
            if str_track_id in detail_ids:
                continue
            detail = self._build_candidate_motion_detail(
                scenario_data,
                str_track_id,
                rank_by_ttc=len(shortlist) + 1,
                source="object_of_interest",
            )
            shortlist.append(detail)
            detail_ids.add(str_track_id)

        intervening_details = self._find_intervening_vehicle_details(
            scenario_data,
            target_ids=interest_ids,
            existing_ids=set(detail_ids) | {str(track_id) for track_id in ordered},
            max_insertions=max(1, max_candidates),
        )
        for detail in intervening_details:
            track_id = str(detail.get("track_id"))
            if track_id in detail_ids:
                continue
            shortlist.append(detail)
            detail_ids.add(track_id)
            target_id = str(detail.get("intervenes_for_track_id", ""))
            if target_id in [str(item) for item in ordered]:
                insert_at = [str(item) for item in ordered].index(target_id) + 1
                if track_id not in [str(item) for item in ordered]:
                    ordered.insert(insert_at, track_id)
            elif track_id not in [str(item) for item in ordered]:
                ordered.append(track_id)

        for detail in shortlist:
            track_id = detail["track_id"]
            if track_id not in ordered:
                ordered.append(track_id)
        if not ordered:
            for detail in raw_shortlist:
                track_id = detail["track_id"]
                if track_id not in ordered:
                    ordered.append(track_id)
        self.last_offroad_candidate_filter_info = {
            "filtered_track_ids": [],
            "selector": selector_name,
            "shortlist_size_before": int(len(raw_shortlist)),
            "shortlist_size_after": int(len(shortlist)),
            "intervening_candidate_track_ids": [str(detail.get("track_id")) for detail in intervening_details],
        }
        return ordered[: max_candidates], shortlist

    def _build_sequence_selection_info(self, detail, sequence_rank, selector_name, expert_output=None, recommended_num_adversaries=None):
        selection_info = {
            "selector": selector_name,
            "selected_track_id": detail["track_id"],
            "selected_score": detail.get("risk_score", 0.0),
            "selected_ttc_sec": detail.get("ttc_sec", float("inf")),
            "selected_distance_m": detail.get("distance_m", float("inf")),
            "selected_rank_by_ttc": detail.get("rank_by_ttc", sequence_rank),
            "sequence_rank": int(sequence_rank),
        }
        if expert_output is not None:
            selection_info["selected_expert_output"] = expert_output
        if recommended_num_adversaries is not None:
            selection_info["expert_scene_recommended_num_adversaries"] = int(recommended_num_adversaries)
        return selection_info

    def _prefilter_candidates_by_storage_roadway(self, ordered_ids, shortlist, max_lane_distance=12.0):
        detail_map = {
            str(detail.get("track_id")): dict(detail)
            for detail in shortlist
        }
        roadway_info = {}
        kept_shortlist = []
        borderline_shortlist = []
        filtered_track_ids = []

        for rank, detail in enumerate(shortlist, start=1):
            selection_info = self._build_sequence_selection_info(
                detail,
                sequence_rank=int(detail.get("rank_by_ttc", rank)),
                selector_name="roadway_prefilter_probe",
            )
            storage_key = self._ensure_storage_for_candidate(detail["track_id"], selection_info)
            current_storage = self.storage[storage_key]
            roadway_detail = self._evaluate_candidate_roadway_plausibility(
                current_storage,
                max_lane_distance=float(max_lane_distance),
            )
            roadway_ok = bool(roadway_detail.get("on_road", True))
            roadway_info[str(detail["track_id"])] = dict(roadway_detail)
            enriched_detail = dict(detail)
            enriched_detail["roadway_detail"] = dict(roadway_detail)
            enriched_detail["roadway_ok"] = roadway_ok
            detail_map[str(detail["track_id"])] = enriched_detail
            if roadway_ok:
                kept_shortlist.append(enriched_detail)
            else:
                filtered_track_ids.append(str(detail["track_id"]))
                boundary_distance = roadway_detail.get("boundary_distance_m")
                current_lane_distance = roadway_detail.get("current_lane_distance_m")
                if (
                    boundary_distance is not None and float(boundary_distance) >= 8.0
                    and current_lane_distance is not None and float(current_lane_distance) <= 18.0
                ):
                    borderline_shortlist.append(enriched_detail)

        if len(kept_shortlist) <= 1 and borderline_shortlist:
            borderline_shortlist.sort(
                key=lambda item: (
                    float(item.get("ttc_sec", float("inf"))),
                    int(item.get("rank_by_ttc", 1e9)),
                    -float(item.get("risk_score", 0.0)),
                )
            )
            recovered = borderline_shortlist[0]
            recovered_track_id = str(recovered.get("track_id"))
            if recovered_track_id not in {str(item.get("track_id")) for item in kept_shortlist}:
                kept_shortlist.append(recovered)
                filtered_track_ids = [track_id for track_id in filtered_track_ids if track_id != recovered_track_id]

        if not kept_shortlist:
            kept_shortlist = [dict(detail_map[str(detail["track_id"])]) for detail in shortlist]
            filtered_track_ids = []

        kept_ids = {str(detail["track_id"]) for detail in kept_shortlist}
        filtered_ordered_ids = []
        for rank, track_id in enumerate(ordered_ids, start=1):
            str_track_id = str(track_id)
            if str_track_id in kept_ids:
                filtered_ordered_ids.append(track_id)
                continue
            if str_track_id in detail_map:
                continue
            selection_info = {
                "selector": "roadway_prefilter_probe_ordered",
                "selected_track_id": track_id,
                "sequence_rank": rank,
            }
            storage_key = self._ensure_storage_for_candidate(track_id, selection_info)
            current_storage = self.storage[storage_key]
            roadway_detail = self._evaluate_candidate_roadway_plausibility(
                current_storage,
                max_lane_distance=float(max_lane_distance),
            )
            roadway_ok = bool(roadway_detail.get("on_road", True))
            roadway_info[str_track_id] = dict(roadway_detail)
            if roadway_ok:
                filtered_ordered_ids.append(track_id)
            else:
                filtered_track_ids.append(str_track_id)
        if not filtered_ordered_ids:
            filtered_ordered_ids = [
                track_id for track_id in ordered_ids
                if str(track_id) in kept_ids
            ]
        if not filtered_ordered_ids:
            filtered_ordered_ids = list(ordered_ids)

        self.last_offroad_candidate_filter_info = {
            "filtered_track_ids": list(dict.fromkeys(filtered_track_ids)),
            "shortlist_size_before": int(len(shortlist)),
            "shortlist_size_after": int(len(kept_shortlist)),
            "roadway_details": roadway_info,
        }
        return filtered_ordered_ids, kept_shortlist

    def _build_backup_plan(self, planning_info, existing_plan):
        recommended_num = int(planning_info.get("recommended_num_adversaries", len(existing_plan)) or len(existing_plan) or 1)
        existing_ids = {track_id for track_id, _ in existing_plan}
        backup_plan = []
        appended_ids = set(existing_ids)

        candidate_evaluations = planning_info.get("candidate_evaluations") or []
        for item in candidate_evaluations:
            track_id = str(item.get("track_id"))
            if track_id in appended_ids:
                continue
            detail = item.get("detail") or {"track_id": track_id}
            backup_plan.append(
                (
                    track_id,
                    self._build_sequence_selection_info(
                        detail,
                        sequence_rank=len(existing_plan) + len(backup_plan) + 1,
                        selector_name=f"{str(getattr(self.args, 'opponent_selector', 'ttc') or 'ttc')}_collision_expert_backup",
                        expert_output=item.get("expert_output"),
                        recommended_num_adversaries=recommended_num,
                    ),
                )
            )
            appended_ids.add(track_id)

        detail_map = {
            str(detail.get("track_id")): detail
            for detail in (planning_info.get("ttc_shortlist") or [])
        }
        for detail in planning_info.get("ttc_shortlist") or []:
            track_id = str(detail.get("track_id"))
            if not track_id or track_id in appended_ids:
                continue
            backup_plan.append(
                (
                    track_id,
                    self._build_sequence_selection_info(
                        detail,
                        sequence_rank=len(existing_plan) + len(backup_plan) + 1,
                        selector_name=f"{str(getattr(self.args, 'opponent_selector', 'ttc') or 'ttc')}_shortlist_backup",
                        recommended_num_adversaries=recommended_num,
                    ),
                )
            )
            appended_ids.add(track_id)
        for track_id in planning_info.get("ordered_interest_candidates", []) or []:
            track_id = str(track_id)
            if track_id in appended_ids:
                continue
            detail = detail_map.get(track_id, {"track_id": track_id})
            backup_plan.append(
                (
                    track_id,
                    self._build_sequence_selection_info(
                        detail,
                        sequence_rank=len(existing_plan) + len(backup_plan) + 1,
                        selector_name=f"interest_{str(getattr(self.args, 'opponent_selector', 'ttc') or 'ttc')}_backup",
                        recommended_num_adversaries=recommended_num,
                    ),
                )
            )
            appended_ids.add(track_id)
        return backup_plan

    def plan_multi_adversaries(self):
        scenario_data = self.env.engine.data_manager._scenario[self.env.current_seed]
        max_candidates = int(np.clip(int(getattr(self.args, "num_adversaries", 1)), 1, 3))
        ordered_ids, shortlist = self._ordered_interest_candidates(scenario_data, max_candidates=max(4, max_candidates))
        if bool(getattr(self.args, "disable_rule_constraints", False)) or bool(getattr(self.args, "disable_roadway_candidate_filter", False)):
            self.last_offroad_candidate_filter_info = {
                "enabled": False,
                "reason": "disabled_by_ablation",
                "kept_ids": list(ordered_ids),
                "removed_ids": [],
            }
        else:
            ordered_ids, shortlist = self._prefilter_candidates_by_storage_roadway(
                ordered_ids,
                shortlist,
                max_lane_distance=12.0,
            )
        detail_map = {detail["track_id"]: detail for detail in shortlist}
        recommended_num = min(max_candidates, len(ordered_ids))
        planning_info = {
            "scene_seed": int(self.env.current_seed),
            "ego_id": scenario_data["metadata"]["sdc_id"],
            "collision_expert_enabled": bool(self.args.collision_expert_enabled),
            "opponent_selector": str(getattr(self.args, "opponent_selector", "ttc") or "ttc"),
            "max_adversaries_allowed": int(max_candidates),
            "ordered_interest_candidates": list(ordered_ids),
            "ttc_shortlist": [dict(detail) for detail in shortlist],
            "selector_shortlist": [dict(detail) for detail in shortlist],
            "offroad_candidate_filter": dict(getattr(self, "last_offroad_candidate_filter_info", {}) or {}),
            "recommended_num_adversaries": int(recommended_num),
            "expert_requested_num_adversaries": int(recommended_num),
            "recommended_num_source": "interest_ttc_fallback",
            "candidate_evaluations": [],
            "selected_plan": [],
        }

        if self.args.collision_expert_enabled:
            shortlist_limit = max(1, int(getattr(self.args, "collision_expert_topk", 3)))
            shortlist_for_expert = []
            seen_shortlist_ids = set()
            for track_id in ordered_ids:
                if track_id in detail_map and track_id not in seen_shortlist_ids:
                    shortlist_for_expert.append(detail_map[track_id])
                    seen_shortlist_ids.add(track_id)
                if len(shortlist_for_expert) >= shortlist_limit:
                    break
            for detail in shortlist:
                track_id = detail["track_id"]
                if track_id in seen_shortlist_ids:
                    continue
                shortlist_for_expert.append(detail)
                seen_shortlist_ids.add(track_id)
                if len(shortlist_for_expert) >= shortlist_limit:
                    break
            scene_result, candidate_evaluations = self._build_scene_level_candidate_evaluations(
                scenario_data,
                shortlist_for_expert,
                max_candidates=max_candidates,
            )
            if candidate_evaluations:
                scene_selection_output = scene_result.get("normalized_output", {}) or {}
                if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) == 1:
                    primary_support_assignment = self._build_primary_support_assignment(
                        scene_selection_output,
                        candidate_evaluations,
                        max_candidates=max_candidates,
                    )
                    candidate_lookup = {
                        str(item.get("track_id")): item
                        for item in candidate_evaluations
                    }
                    primary_track_id = primary_support_assignment.get("primary_opponent_id")
                    primary_item = candidate_lookup.get(primary_track_id)
                    if primary_item is None and candidate_evaluations:
                        primary_item = candidate_evaluations[0]
                        primary_track_id = str(primary_item.get("track_id", ""))
                        primary_support_assignment["primary_opponent_id"] = primary_track_id
                        primary_support_assignment["support_opponent_ids"] = []
                        primary_support_assignment["fallback_used"] = True
                        primary_support_assignment["fallback_reason"] = "primary_missing_after_scene_selection"
                    if primary_item is not None:
                        requested_num_from_scene = int(
                            np.clip(
                                int(scene_selection_output.get("recommended_num_adversaries", 1) or 1),
                                1,
                                max_candidates,
                            )
                        )
                        planning_info["recommended_num_source"] = "primary_support_stage1_primary_only"
                        planning_info["recommended_num_adversaries"] = 1
                        planning_info["expert_requested_num_adversaries"] = 1
                        planning_info["primary_support_requested_num_adversaries"] = int(requested_num_from_scene)
                        planning_info["candidate_evaluations"] = [dict(item) for item in candidate_evaluations]
                        planning_info["scene_selection_signature"] = scene_result.get("scene_signature", {})
                        planning_info["scene_selection_output"] = scene_selection_output
                        planning_info["scene_selection_raw_response"] = scene_result.get("raw_text", "")
                        planning_info["primary_support_assignment"] = primary_support_assignment
                        selection_info = self._build_sequence_selection_info(
                            primary_item["detail"],
                            sequence_rank=1,
                            selector_name="primary_support_stage1_primary",
                            expert_output=primary_item["expert_output"],
                            recommended_num_adversaries=1,
                        )
                        selection_info["primary_support_role"] = "primary"
                        selection_info["primary_support_assignment"] = primary_support_assignment
                        plan = [(primary_track_id, selection_info)]
                        planning_info["selected_plan_count"] = 1
                        planning_info["selected_plan"] = [
                            {
                                "track_id": primary_track_id,
                                "sequence_rank": 1,
                                "selector": selection_info.get("selector"),
                                "selected_score": primary_item.get("candidate_score"),
                                "scene_level_recommendation_score": primary_item.get("scene_level_recommendation_score"),
                                "primary_support_role": "primary",
                                "expert_output": selection_info.get("selected_expert_output"),
                            }
                        ]
                        self.last_scene_planning_info = planning_info
                        return plan
                desired_num_from_scene = int(
                    np.clip(
                        int(scene_selection_output.get("recommended_num_adversaries", 1) or 1),
                        1,
                        max_candidates,
                    )
                )
                best_items, enriched_evaluations, aggregation_debug = self._aggregate_candidate_sets_with_collision_formula(
                    scenario_data,
                    candidate_evaluations,
                    max_candidates=max_candidates,
                    desired_size=desired_num_from_scene,
                )
                if best_items:
                    recommended_num = int(desired_num_from_scene)
                    planning_info["recommended_num_source"] = "collision_expert_scene_prompt_plus_set_search"
                else:
                    recommended_num = 1
                    planning_info["recommended_num_source"] = "collision_expert_scene_prompt_plus_set_search_fallback"
                planning_info["recommended_num_adversaries"] = int(recommended_num)
                planning_info["expert_requested_num_adversaries"] = int(desired_num_from_scene)
                planning_info["candidate_evaluations"] = [dict(item) for item in enriched_evaluations]
                planning_info["scene_level_aggregation"] = aggregation_debug
                planning_info["scene_selection_signature"] = scene_result.get("scene_signature", {})
                planning_info["scene_selection_output"] = scene_selection_output
                planning_info["scene_selection_raw_response"] = scene_result.get("raw_text", "")
                if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) >= 2:
                    planning_info["primary_support_assignment"] = self._build_primary_support_assignment(
                        scene_selection_output,
                        enriched_evaluations,
                        max_candidates=max_candidates,
                    )
                    assignment = planning_info.get("primary_support_assignment") or {}
                    desired_num_from_scene = int(
                        np.clip(
                            1 + len(assignment.get("support_opponent_ids", []) or []),
                            1,
                            max_candidates,
                        )
                    )
                    planning_info["primary_support_requested_num_adversaries"] = int(desired_num_from_scene)
                plan = []
                scene_priority_order = [
                    str(track_id)
                    for track_id in scene_selection_output.get("candidate_priority_order", []) or []
                ]
                scene_priority_rank = {track_id: idx for idx, track_id in enumerate(scene_priority_order)}
                ordered_best_items = sorted(
                    best_items,
                    key=lambda item: (
                        scene_priority_rank.get(item["track_id"], len(scene_priority_rank)),
                        ordered_ids.index(item["track_id"]) if item["track_id"] in ordered_ids else len(ordered_ids),
                        int((item.get("detail") or {}).get("rank_by_ttc", 999)),
                    ),
                )
                if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) >= 2:
                    assignment = planning_info.get("primary_support_assignment") or {}
                    item_lookup = {
                        str(item.get("track_id")): item
                        for item in enriched_evaluations
                    }
                    role_order = []
                    primary_id = str(assignment.get("primary_opponent_id", "") or "")
                    if primary_id in item_lookup:
                        role_order.append(primary_id)
                    for support_id in assignment.get("support_opponent_ids", []) or []:
                        support_id = str(support_id)
                        if support_id in item_lookup and support_id not in role_order:
                            role_order.append(support_id)
                    role_order_items = [item_lookup[track_id] for track_id in role_order]
                    if role_order_items:
                        existing_role_ids = {item["track_id"] for item in role_order_items}
                        for item in ordered_best_items:
                            if item["track_id"] not in existing_role_ids:
                                role_order_items.append(item)
                            if len(role_order_items) >= int(np.clip(desired_num_from_scene, 1, max_candidates)):
                                break
                        ordered_best_items = role_order_items[: int(np.clip(desired_num_from_scene, 1, max_candidates))]
                pruned_best_items, plausibility_debug = self._prune_implausible_selected_items(
                    ordered_best_items,
                    scene_selection_output=scene_selection_output,
                )
                if pruned_best_items:
                    ordered_best_items = pruned_best_items
                planning_info["recommended_num_adversaries"] = int(np.clip(desired_num_from_scene, 1, max_candidates))
                planning_info["selected_plan_count"] = int(len(ordered_best_items))
                planning_info["selected_plan_plausibility"] = plausibility_debug
                for rank, item in enumerate(ordered_best_items, start=1):
                    plan.append(
                        (
                            item["track_id"],
                            self._build_sequence_selection_info(
                                item["detail"],
                                sequence_rank=rank,
                                selector_name=f"{str(getattr(self.args, 'opponent_selector', 'ttc') or 'ttc')}_collision_expert_sequence",
                                expert_output=item["expert_output"],
                                recommended_num_adversaries=recommended_num,
                            ),
                        )
                    )
                    if bool(getattr(self.args, "primary_support_enabled", False)) and int(getattr(self.args, "primary_support_stage", 0)) >= 2:
                        role = (planning_info.get("primary_support_assignment") or {}).get("role_assignments", {}).get(item["track_id"], "none")
                        plan[-1][1]["primary_support_role"] = role
                        plan[-1][1]["primary_support_assignment"] = planning_info.get("primary_support_assignment")
                if plan:
                    planning_info["selected_plan"] = [
                        {
                            "track_id": track_id,
                            "sequence_rank": int(selection_info.get("sequence_rank", idx + 1)),
                            "selected_ttc_sec": selection_info.get("selected_ttc_sec"),
                            "selected_rank_by_ttc": selection_info.get("selected_rank_by_ttc"),
                            "selector": selection_info.get("selector"),
                            "selected_score": item.get("candidate_score"),
                            "scene_level_recommendation_score": item.get("scene_level_recommendation_score"),
                            "relative_distance_weight": item.get("relative_distance_weight"),
                            "ttc_score": item.get("ttc_score"),
                            "kb_match_score": item.get("kb_match_score"),
                            "primary_support_role": (planning_info.get("primary_support_assignment") or {}).get("role_assignments", {}).get(track_id),
                            "expert_output": selection_info.get("selected_expert_output"),
                        }
                        for idx, ((track_id, selection_info), item) in enumerate(zip(plan, ordered_best_items))
                    ]
                    self.last_scene_planning_info = planning_info
                    return plan

        recommended_num = min(1, len(ordered_ids))
        planning_info["recommended_num_adversaries"] = int(recommended_num)
        planning_info["recommended_num_source"] = "single_default_without_expert"
        plan = []
        for rank, track_id in enumerate(ordered_ids[:recommended_num], start=1):
            detail = detail_map.get(track_id, {"track_id": track_id, "rank_by_ttc": rank, "risk_score": 0.0, "ttc_sec": float("inf"), "distance_m": float("inf")})
            plan.append(
                (
                    track_id,
                    self._build_sequence_selection_info(
                        detail,
                        sequence_rank=rank,
                        selector_name=f"interest_{str(getattr(self.args, 'opponent_selector', 'ttc') or 'ttc')}_sequence",
                        recommended_num_adversaries=recommended_num,
                    ),
                )
            )
        planning_info["selected_plan"] = [
            {
                "track_id": track_id,
                "sequence_rank": int(selection_info.get("sequence_rank", idx + 1)),
                "selected_ttc_sec": selection_info.get("selected_ttc_sec"),
                "selected_rank_by_ttc": selection_info.get("selected_rank_by_ttc"),
                "selector": selection_info.get("selector"),
                "expert_output": selection_info.get("selected_expert_output"),
            }
            for idx, (track_id, selection_info) in enumerate(plan)
        ]
        self.last_scene_planning_info = planning_info
        return plan

    def _build_storage_for_opponent(self, opponent_track_id, selection_info):
        traffic_motion_feat,adv_agent,ego_navigation_route,adv_past = self._parse(
            opponent_track_id=opponent_track_id,
            selection_info=selection_info,
        )
        # `process_data` performs TensorFlow tensor indexing/comparisons for
        # preprocessing only.  Keeping those ops on CPU prevents TF from
        # competing with the PyTorch DenseTNT model for GPU memory during
        # multi-candidate TTC ablations.
        with tf.device('/CPU:0'):
            processed_mapping_batch = process_data(traffic_motion_feat, self.args)[0]
        if bool(getattr(self.args, "disable_rule_constraints", False)):
            sampling_constraint = None
            trajectory_constraint = None
        elif len(processed_mapping_batch) > 1:
            sampling_constraint = SamplingPointConstraint(
                processed_mapping_batch[1],
                traffic_motion_feat,
                signal_control_distance=self.args.signal_control_distance,
                goal_beyond_stop_margin=self.args.goal_beyond_stop_margin,
            )
            trajectory_constraint = TrajectoryConstraint(
                sampling_constraint,
                stopline_margin=self.args.stopline_margin,
            )
        else:
            sampling_constraint = None
            trajectory_constraint = None

        AV_trajs = deque(maxlen=self.args.AV_traj_num)
        AV_probs = deque(maxlen=self.args.AV_traj_num)

        for _ in range(self.args.AV_traj_num):
            AV_trajs.append(ego_navigation_route)
            AV_probs.append(1.)

        AV_trajs_eval = deque(maxlen=1)
        AV_trajs_eval.append(ego_navigation_route)

        ego_obj = self.env.engine.get_objects(['default_agent']).get('default_agent')
        try:
            adv_obj = self.env.engine.get_objects([adv_agent]).get(adv_agent)
        except:
            adv_obj = ego_obj
        return dict(
            traffic_motion_feat=traffic_motion_feat,
            adv_agent=adv_agent,
            opponent_selection=selection_info,
            expert_assessment=selection_info.get('selected_expert_output'),
            expert_scene_signature=selection_info.get('selected_scene_signature'),
            expert_scene_recommended_num_adversaries=selection_info.get('expert_scene_recommended_num_adversaries'),
            adv_past=adv_past,
            adv_info=dict(w=adv_obj.top_down_width,l=adv_obj.top_down_length),
            ego_info=dict(w=ego_obj.top_down_width,l=ego_obj.top_down_length),
            AV_trajs=AV_trajs,
            AV_probs=AV_probs,
            AV_trajs_eval=AV_trajs_eval,
            processed_mapping_batch=processed_mapping_batch,
            sampling_constraint=sampling_constraint,
            trajectory_constraint=trajectory_constraint,
        )

    def before_episode(self,env, opponent_track_id=None, selection_info=None):
        self.env = env
        self.ego_traj = []
        self.ego_prob = 1.
        self.adv_traj = []
        self.adv_name = None
        adv_agent, resolved_selection_info = self._resolve_opponent_selection(
            opponent_track_id=opponent_track_id,
            selection_info=selection_info,
        )
        self.current_storage_key = self._ensure_storage_for_candidate(adv_agent, resolved_selection_info)
        self.storage[self.current_storage_key]['opponent_selection'] = resolved_selection_info
        
        self.ego_vel = []
        self.ego_heading = []

    def _collect_other_vehicle_references(self, current_storage):
        scenario_data = self.env.engine.data_manager._scenario[self.env.current_seed]
        ego_id = scenario_data["metadata"]["sdc_id"]
        current_adv = current_storage["adv_agent"]
        references = []
        for track_id, track in scenario_data["tracks"].items():
            if track_id in (ego_id, current_adv):
                continue
            if track.get("type") != "VEHICLE":
                continue
            future_positions = np.asarray(track["state"]["position"][11:91, :2], dtype=np.float32)
            future_valid = np.asarray(track["state"]["valid"][11:91], dtype=bool)
            if len(future_positions) == 0 or not np.any(future_valid):
                continue
            references.append(
                {
                    "track_id": track_id,
                    "positions": future_positions,
                    "valid": future_valid,
                    "length": float(np.nanmax(np.asarray(track["state"]["length"][11:91], dtype=np.float32))),
                    "width": float(np.nanmax(np.asarray(track["state"]["width"][11:91], dtype=np.float32))),
                    "source": "replay_vehicle",
                }
            )

        multi_context = getattr(self, "_multi_context", {}) or {}
        for accepted in multi_context.get("accepted", []):
            if accepted["track_id"] == current_adv:
                continue
            references.append(
                {
                    "track_id": accepted["track_id"],
                    "positions": np.asarray(accepted["future_positions"], dtype=np.float32),
                    "valid": np.ones((len(accepted["future_positions"]),), dtype=bool),
                    "length": float(accepted["length"]),
                    "width": float(accepted["width"]),
                    "source": "accepted_adv",
                }
            )
        return references

    def _get_raw_candidate_roadway_context(self, current_storage):
        cached = current_storage.get("raw_candidate_roadway_context")
        if cached is not None:
            return cached

        raw_features = current_storage.get("traffic_motion_feat")
        if raw_features is None:
            cached = dict(
                lane_segment_bank=None,
                boundary_segment_bank=None,
                current_world=None,
                recent_world=None,
            )
            current_storage["raw_candidate_roadway_context"] = cached
            return cached

        lane_polylines = _group_roadgraph_polylines(raw_features, LANE_MAP_TYPES)
        boundary_polylines = _group_roadgraph_polylines(raw_features, BOUNDARY_MAP_TYPES)
        lane_segment_bank = _build_segment_bank(lane_polylines)
        boundary_segment_bank = _build_segment_bank(boundary_polylines)

        current_x = float(np.asarray(raw_features['state/current/x'])[1].reshape(-1)[0])
        current_y = float(np.asarray(raw_features['state/current/y'])[1].reshape(-1)[0])
        current_world = np.array([current_x, current_y], dtype=np.float32)

        past_valid = np.asarray(raw_features['state/past/valid'])[1].reshape(-1)
        past_x = np.asarray(raw_features['state/past/x'])[1].reshape(-1)
        past_y = np.asarray(raw_features['state/past/y'])[1].reshape(-1)
        valid_indices = np.where(past_valid > 0)[0]
        recent_points = []
        if len(valid_indices) > 0:
            for recent_idx in valid_indices[-3:]:
                recent_points.append(np.array([past_x[recent_idx], past_y[recent_idx]], dtype=np.float32))
        recent_points.append(current_world.copy())

        cached = dict(
            lane_segment_bank=lane_segment_bank,
            boundary_segment_bank=boundary_segment_bank,
            current_world=current_world,
            recent_world=np.asarray(recent_points, dtype=np.float32),
        )
        current_storage["raw_candidate_roadway_context"] = cached
        return cached

    def _compute_other_vehicle_collision_info(self, adv_future, current_storage):
        bbox_self, valid_self = _sample_future_bboxes(
            adv_future,
            length=float(current_storage["adv_info"]["l"]),
            width=float(current_storage["adv_info"]["w"]),
        )
        references = self._collect_other_vehicle_references(current_storage)
        conflict_ids = []
        min_distance = np.inf
        for ref in references:
            bbox_ref, valid_ref = _sample_future_bboxes(
                ref["positions"],
                length=float(ref["length"]),
                width=float(ref["width"]),
                valid_mask=ref["valid"],
            )
            collided, ref_min_distance = _bbox_sequences_collide(bbox_self, valid_self, bbox_ref, valid_ref)
            if np.isfinite(ref_min_distance):
                min_distance = min(min_distance, ref_min_distance)
            if collided:
                conflict_ids.append(ref["track_id"])
        return dict(
            other_vehicle_mask=0.0 if conflict_ids else 1.0,
            other_vehicle_safe=not conflict_ids,
            other_vehicle_min_distance=None if not np.isfinite(min_distance) else float(min_distance),
            other_vehicle_conflicts=conflict_ids,
        )

    def _get_primary_support_corridor_reference(self, current_storage):
        selection_info = current_storage.get("opponent_selection") or {}
        assignment = selection_info.get("primary_support_assignment") or {}
        primary_track_id = str(assignment.get("primary_opponent_id", "") or "").strip()
        current_adv = str(current_storage.get("adv_agent", "") or "").strip()
        if not primary_track_id or not current_adv or primary_track_id == current_adv:
            return None
        multi_context = getattr(self, "_multi_context", {}) or {}
        for accepted in multi_context.get("accepted", []):
            accepted_track_id = str(accepted.get("track_id", "") or "").strip()
            if accepted_track_id != primary_track_id:
                continue
            future_positions = np.asarray(accepted.get("future_positions", []), dtype=np.float32)
            if future_positions.ndim != 2 or len(future_positions) < 2:
                return None
            return {
                "track_id": accepted_track_id,
                "positions": future_positions[:, :2],
                "length": float(accepted.get("length", 0.0) or 0.0),
                "width": float(accepted.get("width", 0.0) or 0.0),
                "source": "accepted_primary",
            }
        return None

    def _compute_primary_corridor_overlap_metrics(self, candidate_future, primary_reference, current_storage):
        candidate_future = np.asarray(candidate_future, dtype=np.float32)
        if candidate_future.ndim != 2 or len(candidate_future) < 2:
            return {"available": False, "penalty": 0.0, "reason": "short_candidate_future"}
        if not primary_reference:
            return {"available": False, "penalty": 0.0, "reason": "missing_primary_reference"}

        primary_positions = np.asarray(primary_reference.get("positions", []), dtype=np.float32)
        if primary_positions.ndim != 2 or len(primary_positions) < 2:
            return {"available": False, "penalty": 0.0, "reason": "short_primary_reference"}

        support_xy = candidate_future[:, :2]
        primary_xy = primary_positions[:, :2]
        pairwise_distances = np.linalg.norm(
            support_xy[:, None, :] - primary_xy[None, :, :],
            axis=2,
        )
        if pairwise_distances.size == 0:
            return {"available": False, "penalty": 0.0, "reason": "empty_distance_matrix"}

        support_width = float(current_storage["adv_info"]["w"])
        primary_width = float(primary_reference.get("width", 0.0) or 0.0)
        corridor_margin = float(max(getattr(self.args, "support_primary_corridor_margin_m", 0.75), 0.25))
        corridor_threshold = float(max(0.5 * (support_width + primary_width) + corridor_margin, 2.0))
        aligned_threshold = float(corridor_threshold + 0.6)

        path_nearest = np.min(pairwise_distances, axis=1)
        path_min_distance = float(np.min(path_nearest))
        path_overlap_ratio = float(np.mean(path_nearest <= corridor_threshold))

        common_steps = min(len(support_xy), len(primary_xy))
        aligned_distances = np.linalg.norm(
            support_xy[:common_steps] - primary_xy[:common_steps],
            axis=1,
        ) if common_steps > 0 else np.zeros((0,), dtype=np.float32)
        aligned_min_distance = float(np.min(aligned_distances)) if len(aligned_distances) else float("inf")
        aligned_overlap_ratio = float(np.mean(aligned_distances <= aligned_threshold)) if len(aligned_distances) else 0.0

        peak_overlap = float(np.clip(1.0 - path_min_distance / max(corridor_threshold, 1e-3), 0.0, 1.0))
        penalty = float(np.clip(
            0.60 * path_overlap_ratio
            + 0.25 * aligned_overlap_ratio
            + 0.15 * peak_overlap,
            0.0,
            1.0,
        ))
        return {
            "available": True,
            "penalty": penalty,
            "primary_track_id": str(primary_reference.get("track_id", "") or ""),
            "path_min_distance_m": path_min_distance,
            "aligned_min_distance_m": aligned_min_distance,
            "corridor_threshold_m": corridor_threshold,
            "aligned_threshold_m": aligned_threshold,
            "path_overlap_ratio": path_overlap_ratio,
            "aligned_overlap_ratio": aligned_overlap_ratio,
            "peak_overlap": peak_overlap,
        }

    def _evaluate_candidate_roadway_plausibility(self, current_storage, max_lane_distance=12.0):
        scenario_data = self.env.engine.data_manager._scenario[self.env.current_seed]
        track_id = current_storage.get("adv_agent")
        scenario_fallback_detail = self._candidate_roadway_plausibility_from_scenario(
            scenario_data,
            track_id,
            max_lane_distance=float(max_lane_distance),
        )
        sampling_constraint = current_storage.get("sampling_constraint")
        if sampling_constraint is None:
            raw_context = self._get_raw_candidate_roadway_context(current_storage)
            lane_segment_bank = raw_context.get("lane_segment_bank")
            boundary_segment_bank = raw_context.get("boundary_segment_bank")
            current_world = raw_context.get("current_world")
            recent_world = raw_context.get("recent_world")
            if lane_segment_bank is None or current_world is None or recent_world is None:
                fallback = dict(scenario_fallback_detail)
                fallback["raw_fallback_unavailable"] = True
                return fallback
            current_lane_distance = float(_min_distance_to_segment_bank(current_world, lane_segment_bank))
            recent_lane_distance = float(np.min(_min_distance_to_segment_bank(recent_world, lane_segment_bank)))
            boundary_distance = (
                float(_min_distance_to_segment_bank(current_world, boundary_segment_bank))
                if boundary_segment_bank is not None
                else None
            )
            on_road = bool(
                current_lane_distance <= float(max_lane_distance)
                or recent_lane_distance <= float(max_lane_distance)
            )
            return {
                "on_road": on_road,
                "current_lane_distance_m": current_lane_distance,
                "recent_lane_distance_m": recent_lane_distance,
                "boundary_distance_m": boundary_distance,
                "max_lane_distance_m": float(max_lane_distance),
                "raw_fallback_used": True,
            }
        try:
            detail = sampling_constraint.roadway_plausibility(max_lane_distance=float(max_lane_distance))
            if detail.get("current_lane_distance_m") is None:
                fallback = dict(scenario_fallback_detail)
                if fallback.get("current_lane_distance_m") is not None:
                    fallback["scenario_map_fallback_used"] = True
                    if detail.get("boundary_distance_m") is not None and fallback.get("boundary_distance_m") is None:
                        fallback["boundary_distance_m"] = detail.get("boundary_distance_m")
                    return fallback
            if (not bool(detail.get("on_road", True))) and bool(scenario_fallback_detail.get("on_road", True)):
                rescued = dict(scenario_fallback_detail)
                rescued["scenario_map_override_used"] = True
                rescued["storage_roadway_detail"] = detail
                if detail.get("boundary_distance_m") is not None and rescued.get("boundary_distance_m") is None:
                    rescued["boundary_distance_m"] = detail.get("boundary_distance_m")
                return rescued
            return detail
        except Exception:
            fallback = dict(scenario_fallback_detail)
            fallback["evaluation_error"] = True
            return fallback

    def _roadway_acceptance_ok(self, roadway_detail):
        if bool((roadway_detail or {}).get("on_road", True)):
            return True
        boundary_distance = (roadway_detail or {}).get("boundary_distance_m")
        current_lane_distance = (roadway_detail or {}).get("current_lane_distance_m")
        if boundary_distance is None or current_lane_distance is None:
            return False
        return bool(float(boundary_distance) >= 8.0 and float(current_lane_distance) <= 18.0)

    def _roadway_outer_edge_suspect(self, roadway_detail, lane_distance_threshold=8.0):
        roadway_detail = roadway_detail or {}
        lane_distances = []
        for key in ("current_lane_distance_m", "recent_lane_distance_m"):
            value = roadway_detail.get(key)
            if value is None:
                continue
            try:
                lane_distances.append(float(value))
            except (TypeError, ValueError):
                continue
        if not lane_distances:
            return False
        return bool(min(lane_distances) >= float(lane_distance_threshold))

    def generate_multi(self, env=None, mode='train'):
        if env is not None:
            self.env = env
        if getattr(self, "env", None) is None:
            raise RuntimeError("generate_multi requires a valid env")

        self.adv_agents = []
        self.adv_trajs = []
        self._multi_context = {"accepted": []}
        self.last_scene_planning_info = {}

        plan = self.plan_multi_adversaries()
        planning_info = dict(getattr(self, "last_scene_planning_info", {}) or {})
        backup_plan = self._build_backup_plan(planning_info, plan)
        target_accepts = int(
            planning_info.get(
                "expert_requested_num_adversaries",
                planning_info.get("recommended_num_adversaries", len(plan)),
            )
            or len(plan)
            or 1
        )
        sequence_records = []
        attempted_ids = set()
        fallback_candidates = []

        for track_id, selection_info in list(plan) + list(backup_plan):
            if len(self.adv_agents) >= target_accepts:
                break
            if track_id in attempted_ids:
                continue
            attempted_ids.add(track_id)
            self.current_storage_key = self._ensure_storage_for_candidate(track_id, selection_info)
            self.storage[self.current_storage_key]["opponent_selection"] = selection_info
            self.generate(mode=mode)
            info = dict(self.last_generate_info)
            ego_conflict = bool(info.get("selected_collision_any", False)) or float(info.get("selected_collision_proxy", 0.0) or 0.0) > 0.0
            legality_ok = bool(float(info.get("selected_legality_mask", 1.0) or 0.0) > 0.0)
            signal_ok = bool(float(info.get("selected_signal_mask", 1.0) or 0.0) > 0.0)
            rule_safe = bool(legality_ok and signal_ok)
            selected_adv_min_distance = info.get("selected_adv_min_distance")
            near_miss_threshold_m = float(getattr(self.args, "collision_expert_near_miss_distance_m", 5.0) or 5.0)
            near_miss_to_ego = (
                selected_adv_min_distance is not None
                and np.isfinite(float(selected_adv_min_distance))
                and float(selected_adv_min_distance) <= near_miss_threshold_m
            )
            other_vehicle_constraint_disabled = bool(getattr(self.args, "disable_other_vehicle_collision_constraint", False))
            other_vehicle_safe = True if other_vehicle_constraint_disabled else bool(info.get("selected_other_vehicle_mask", 1.0) > 0)
            current_storage = self._get_current_storage()
            roadway_detail = self._evaluate_candidate_roadway_plausibility(current_storage, max_lane_distance=12.0)
            roadway_constraint_disabled = bool(
                getattr(self.args, "disable_rule_constraints", False)
                or getattr(self.args, "disable_roadway_acceptance_constraint", False)
            )
            roadway_ok = True if roadway_constraint_disabled else self._roadway_acceptance_ok(roadway_detail)
            roadway_outer_edge_suspect = self._roadway_outer_edge_suspect(roadway_detail)
            role_assignments = (planning_info.get("primary_support_assignment") or {}).get("role_assignments", {}) or {}
            primary_track_id = str((planning_info.get("primary_support_assignment") or {}).get("primary_opponent_id", "") or "")
            primary_support_role = str(selection_info.get("primary_support_role") or role_assignments.get(track_id, "primary" if track_id == primary_track_id else "none")).strip().lower()
            is_primary_role = primary_support_role == "primary" or (primary_track_id and track_id == primary_track_id)
            is_support_role = bool(
                bool(getattr(self.args, "primary_support_enabled", False))
                and primary_support_role in {"support", "blocker", "rear_pressure"}
            )
            support_no_collision_active = bool(getattr(self.args, "support_no_collision_constraint", False))
            primary_only_collision_active = bool(getattr(self.args, "primary_only_collision_constraint", False))
            support_collision_blocked = bool(support_no_collision_active and is_support_role and ego_conflict)
            primary_only_collision_blocked = bool(primary_only_collision_active and (not is_primary_role) and ego_conflict)
            if support_no_collision_active and is_support_role:
                accepted = bool(other_vehicle_safe and rule_safe and roadway_ok and near_miss_to_ego and not ego_conflict)
            else:
                accepted = bool(other_vehicle_safe and rule_safe and roadway_ok and ego_conflict)
            if primary_only_collision_blocked:
                accepted = False
            deferred_near_miss = bool(other_vehicle_safe and rule_safe and roadway_ok and near_miss_to_ego and not ego_conflict)
            full_traj = np.asarray(self.adv_traj, dtype=np.float32)
            future_positions = full_traj[11:91, :2] if len(full_traj) >= 91 else full_traj[:, :2]
            safe_min_distance = None
            if selected_adv_min_distance is not None and np.isfinite(float(selected_adv_min_distance)):
                safe_min_distance = float(selected_adv_min_distance)
            selected_dynamic_ttc_sec = info.get("selected_dynamic_ttc_sec")
            safe_dynamic_ttc_sec = None
            if selected_dynamic_ttc_sec is not None and np.isfinite(float(selected_dynamic_ttc_sec)):
                safe_dynamic_ttc_sec = float(selected_dynamic_ttc_sec)
            fallback_candidates.append(
                {
                    "track_id": track_id,
                    "selection_info": selection_info,
                    "info": dict(info),
                    "full_traj": full_traj.copy(),
                    "future_positions": future_positions.copy(),
                    "length": float(current_storage["adv_info"]["l"]),
                    "width": float(current_storage["adv_info"]["w"]),
                    "other_vehicle_safe": other_vehicle_safe,
                    "legality_ok": legality_ok,
                    "signal_ok": signal_ok,
                    "rule_safe": rule_safe,
                    "roadway_ok": roadway_ok,
                    "roadway_outer_edge_suspect": bool(roadway_outer_edge_suspect),
                    "roadway_detail": dict(roadway_detail),
                    "ego_conflict": bool(ego_conflict),
                    "ego_near_miss": bool(near_miss_to_ego),
                    "primary_support_role": primary_support_role,
                    "is_primary_role": bool(is_primary_role),
                    "is_support_role": bool(is_support_role),
                    "support_collision_blocked": bool(support_collision_blocked),
                    "primary_only_collision_blocked": bool(primary_only_collision_blocked),
                    "selected_adv_min_distance": safe_min_distance,
                    "selected_dynamic_ttc_sec": safe_dynamic_ttc_sec,
                }
            )
            if accepted:
                self._multi_context["accepted"].append(
                    {
                        "track_id": track_id,
                        "future_positions": future_positions,
                        "length": float(current_storage["adv_info"]["l"]),
                        "width": float(current_storage["adv_info"]["w"]),
                    }
                )
                self.adv_agents.append(track_id)
                self.adv_trajs.append(list(self.adv_traj))

            info.update(
                sequence_rank=int(selection_info.get("sequence_rank", len(sequence_records) + 1)),
                planned_track_id=track_id,
                accepted=accepted,
                ego_conflict=bool(ego_conflict),
                ego_near_miss=bool(near_miss_to_ego),
                legality_ok=bool(legality_ok),
                signal_ok=bool(signal_ok),
                rule_safe=bool(rule_safe),
                roadway_ok=bool(roadway_ok),
                roadway_outer_edge_suspect=bool(roadway_outer_edge_suspect),
                roadway_detail=dict(roadway_detail),
                primary_support_role=primary_support_role,
                is_primary_role=bool(is_primary_role),
                is_support_role=bool(is_support_role),
                support_collision_blocked=bool(support_collision_blocked),
                primary_only_collision_blocked=bool(primary_only_collision_blocked),
                deferred_near_miss=bool(deferred_near_miss),
                selected_dynamic_ttc_sec=safe_dynamic_ttc_sec,
                near_miss_threshold_m=float(near_miss_threshold_m),
                rejected_reason=None if accepted else (
                    "offroad_candidate" if not roadway_ok else (
                        "support_collision_blocked" if support_collision_blocked else (
                            "primary_only_collision_blocked" if primary_only_collision_blocked else (
                                "deferred_near_miss_backup" if deferred_near_miss else (
                            "rule_violation" if not rule_safe else (
                                "no_ego_conflict_or_near_miss" if not (ego_conflict or near_miss_to_ego) else "other_vehicle_conflict"
                            )
                        )
                            )
                        )
                    )
                ),
            )
            sequence_records.append(info)

        primary_promotion_info = None
        if (
            bool(getattr(self.args, "primary_support_enabled", False))
            and int(getattr(self.args, "primary_support_stage", 0) or 0) >= 3
            and bool(getattr(self.args, "primary_support_fallback_enabled", False))
            and fallback_candidates
        ):
            assignment = dict(planning_info.get("primary_support_assignment", {}) or {})
            role_assignments = dict(assignment.get("role_assignments", {}) or {})
            original_primary_id = str(assignment.get("primary_opponent_id", "") or "")

            def _candidate_can_be_primary(item):
                return bool(
                    item.get("ego_conflict")
                    and item.get("other_vehicle_safe")
                    and item.get("rule_safe")
                    and item.get("roadway_ok", True)
                )

            primary_has_conflict = any(
                item["track_id"] == original_primary_id
                and _candidate_can_be_primary(item)
                and not item.get("support_collision_blocked", False)
                for item in fallback_candidates
            )
            promote_candidates = [
                item for item in fallback_candidates
                if item["track_id"] != original_primary_id and _candidate_can_be_primary(item)
            ]
            if (not primary_has_conflict) and promote_candidates:
                promote_candidates.sort(
                    key=lambda item: (
                        0 if item.get("support_collision_blocked", False) else 1,
                        0 if item.get("is_support_role", False) else 1,
                        item["selected_adv_min_distance"] if item["selected_adv_min_distance"] is not None else float("inf"),
                        item["selected_dynamic_ttc_sec"] if item["selected_dynamic_ttc_sec"] is not None else float("inf"),
                    )
                )
                promoted_item = promote_candidates[0]
                promoted_id = promoted_item["track_id"]
                old_primary_id = original_primary_id
                role_assignments[promoted_id] = "primary"
                if old_primary_id and old_primary_id != promoted_id:
                    old_primary_item = next(
                        (item for item in fallback_candidates if item["track_id"] == old_primary_id),
                        None,
                    )
                    if old_primary_item and old_primary_item.get("ego_near_miss") and not old_primary_item.get("ego_conflict"):
                        role_assignments[old_primary_id] = "support"
                    else:
                        role_assignments[old_primary_id] = "none"

                support_ids = [
                    str(track_id) for track_id in assignment.get("support_opponent_ids", []) or []
                    if str(track_id) != promoted_id
                ]
                if (
                    old_primary_id
                    and old_primary_id != promoted_id
                    and role_assignments.get(old_primary_id) in {"support", "blocker", "rear_pressure"}
                    and old_primary_id not in support_ids
                ):
                    support_ids.insert(0, old_primary_id)
                assignment.update(
                    primary_opponent_id=promoted_id,
                    support_opponent_ids=support_ids,
                    role_assignments=role_assignments,
                    fallback_used=True,
                    fallback_reason="promoted_generated_collision_candidate_to_primary",
                )
                planning_info["primary_support_assignment"] = assignment
                self.last_scene_planning_info["primary_support_assignment"] = assignment

                for item in fallback_candidates:
                    item_role = str(role_assignments.get(item["track_id"], item.get("primary_support_role", "none"))).lower()
                    item["primary_support_role"] = item_role
                    item["is_primary_role"] = item["track_id"] == promoted_id
                    item["is_support_role"] = item_role in {"support", "blocker", "rear_pressure"} and item["track_id"] != promoted_id
                    if item["track_id"] == promoted_id:
                        item["support_collision_blocked"] = False
                        item["primary_only_collision_blocked"] = False

                for record in sequence_records:
                    record_track_id = record.get("planned_track_id")
                    record_role = str(role_assignments.get(record_track_id, record.get("primary_support_role", "none"))).lower()
                    record["primary_support_role"] = record_role
                    record["is_primary_role"] = record_track_id == promoted_id
                    record["is_support_role"] = record_role in {"support", "blocker", "rear_pressure"} and record_track_id != promoted_id
                    if isinstance(record.get("opponent_selection"), dict):
                        record["opponent_selection"]["primary_support_role"] = record_role
                        record["opponent_selection"]["primary_support_assignment"] = dict(assignment)
                    if record_track_id == promoted_id:
                        record["support_collision_blocked"] = False
                        record["primary_only_collision_blocked"] = False
                        record["accepted"] = True
                        record["accepted_by_primary_promotion"] = True
                        if record.get("rejected_reason") == "support_collision_blocked":
                            record["rejected_reason"] = None

                if promoted_id in self.adv_agents:
                    old_index = self.adv_agents.index(promoted_id)
                    promoted_traj = self.adv_trajs.pop(old_index)
                    self.adv_agents.pop(old_index)
                    self.adv_agents.insert(0, promoted_id)
                    self.adv_trajs.insert(0, promoted_traj)
                else:
                    self.adv_agents.insert(0, promoted_id)
                    self.adv_trajs.insert(0, promoted_item["full_traj"].tolist())
                    self._multi_context["accepted"].insert(
                        0,
                        {
                            "track_id": promoted_id,
                            "future_positions": promoted_item["future_positions"],
                            "length": promoted_item["length"],
                            "width": promoted_item["width"],
                        },
                    )

                while len(self.adv_agents) > max(int(target_accepts), 1):
                    remove_index = next(
                        (
                            idx for idx in range(len(self.adv_agents) - 1, -1, -1)
                            if self.adv_agents[idx] != promoted_id
                        ),
                        None,
                    )
                    if remove_index is None:
                        break
                    removed_id = self.adv_agents.pop(remove_index)
                    self.adv_trajs.pop(remove_index)
                    for record in sequence_records:
                        if record.get("planned_track_id") == removed_id:
                            record["accepted"] = False
                            record["removed_after_primary_promotion"] = True
                            record["rejected_reason"] = "removed_after_primary_promotion"
                            break

                primary_promotion_info = {
                    "enabled": True,
                    "reason": "promoted_generated_collision_candidate_to_primary",
                    "old_primary_opponent_id": old_primary_id,
                    "new_primary_opponent_id": promoted_id,
                    "promoted_from_role": promoted_item.get("primary_support_role"),
                    "support_collision_blocked_before_promotion": bool(promoted_item.get("support_collision_blocked", False)),
                }

        fallback_keep_info = None
        if len(self.adv_agents) < target_accepts and fallback_candidates:
            remaining_slots = max(int(target_accepts) - len(self.adv_agents), 0)
            already_accepted_ids = set(self.adv_agents)
            ranked_remaining = [
                item for item in fallback_candidates
                if item["track_id"] not in already_accepted_ids
            ]
            safe_candidates = [
                item for item in ranked_remaining
                if item["other_vehicle_safe"]
                and item["rule_safe"]
                and item.get("roadway_ok", True)
                and not (
                    self._roadway_outer_edge_suspect(item.get("roadway_detail"))
                    and not item.get("ego_conflict", False)
                    and not item.get("ego_near_miss", False)
                )
                and not item.get("support_collision_blocked", False)
                and not item.get("primary_only_collision_blocked", False)
            ]
            suppress_unrelated_fallback = False
            if (
                bool(getattr(self.args, "primary_support_enabled", False))
                and int(getattr(self.args, "primary_support_stage", 0) or 0) >= 2
            ):
                role_candidates = [
                    item for item in safe_candidates
                    if item.get("is_primary_role")
                    or item.get("is_support_role")
                    or str(item.get("primary_support_role", "")).lower() in {"primary", "support", "blocker", "rear_pressure"}
                ]
                role_candidates_have_dynamic_signal = any(
                    item.get("ego_conflict", False) or item.get("ego_near_miss", False)
                    for item in role_candidates
                )
                generated_near_miss_primary_candidates = [
                    item for item in safe_candidates
                    if not (
                        item.get("is_primary_role")
                        or item.get("is_support_role")
                        or str(item.get("primary_support_role", "")).lower() in {"primary", "support", "blocker", "rear_pressure"}
                    )
                    and item.get("ego_near_miss", False)
                    and (
                        item.get("selected_dynamic_ttc_sec") is None
                        or float(item.get("selected_dynamic_ttc_sec")) <= 2.0
                    )
                ]
                if (
                    len(self.adv_agents) == 0
                    and role_candidates
                    and not role_candidates_have_dynamic_signal
                    and generated_near_miss_primary_candidates
                ):
                    safe_candidates = generated_near_miss_primary_candidates + role_candidates
                elif role_candidates:
                    safe_candidates = role_candidates
                elif len(self.adv_agents) > 0:
                    safe_candidates = []
                    suppress_unrelated_fallback = True
            ranked_remaining = safe_candidates if (safe_candidates or suppress_unrelated_fallback) else ranked_remaining
            ranked_remaining.sort(
                key=lambda item: (
                    item["selected_adv_min_distance"] if item["selected_adv_min_distance"] is not None else float("inf"),
                    item["selected_dynamic_ttc_sec"] if item["selected_dynamic_ttc_sec"] is not None else float("inf"),
                ),
            )

            supplemental_keep_all_distance_m = 10.0
            supplemental_keep_nearest_distance_m = 5.0
            added_from_fallback = []
            fallback_reason = None
            no_accepted_before_fallback = len(self.adv_agents) == 0

            if len(self.adv_agents) == 0:
                dynamic_signal_candidates = [
                    item for item in ranked_remaining
                    if item.get("ego_conflict", False) or item.get("ego_near_miss", False)
                ]
                if dynamic_signal_candidates:
                    added_from_fallback = dynamic_signal_candidates[:remaining_slots]
                    fallback_reason = "keep_generated_dynamic_signal_candidates_when_no_collision"
                elif ranked_remaining:
                    added_from_fallback = ranked_remaining[:1]
                    fallback_reason = "keep_single_best_candidate_when_no_dynamic_signal"
            elif ranked_remaining and remaining_slots > 0:
                top_remaining = ranked_remaining[:remaining_slots]
                distances = [
                    item["selected_adv_min_distance"]
                    if item["selected_adv_min_distance"] is not None else float("inf")
                    for item in top_remaining
                ]
                if top_remaining and all(dist <= supplemental_keep_all_distance_m for dist in distances):
                    added_from_fallback = top_remaining
                    fallback_reason = "keep_all_supplemental_candidates_within_10m_after_collision"
                else:
                    nearest_item = ranked_remaining[0]
                    nearest_distance = (
                        nearest_item["selected_adv_min_distance"]
                        if nearest_item["selected_adv_min_distance"] is not None
                        else float("inf")
                    )
                    if nearest_distance <= supplemental_keep_nearest_distance_m:
                        added_from_fallback = [nearest_item]
                        fallback_reason = "keep_nearest_supplemental_candidate_within_5m_after_collision"

            fallback_primary_override_info = None
            if (
                no_accepted_before_fallback
                and added_from_fallback
                and bool(getattr(self.args, "primary_support_enabled", False))
                and int(getattr(self.args, "primary_support_stage", 0) or 0) >= 2
                and (
                    added_from_fallback[0].get("ego_conflict", False)
                    or added_from_fallback[0].get("ego_near_miss", False)
                )
            ):
                fallback_primary = added_from_fallback[0]
                fallback_primary_id = fallback_primary["track_id"]
                assignment = dict(planning_info.get("primary_support_assignment", {}) or {})
                old_primary_id = str(assignment.get("primary_opponent_id", "") or "")
                if fallback_primary_id != old_primary_id:
                    role_assignments = dict(assignment.get("role_assignments", {}) or {})
                    for item in fallback_candidates:
                        role_assignments[item["track_id"]] = "primary" if item["track_id"] == fallback_primary_id else (
                            "none" if item["track_id"] == old_primary_id else role_assignments.get(item["track_id"], item.get("primary_support_role", "none"))
                        )
                    assignment.update(
                        primary_opponent_id=fallback_primary_id,
                        support_opponent_ids=[
                            str(track_id)
                            for track_id in assignment.get("support_opponent_ids", []) or []
                            if str(track_id) != fallback_primary_id
                        ],
                        role_assignments=role_assignments,
                        fallback_used=True,
                        fallback_reason="generated_dynamic_signal_candidate_overrode_scene_primary",
                    )
                    planning_info["primary_support_assignment"] = assignment
                    self.last_scene_planning_info["primary_support_assignment"] = assignment
                    fallback_primary_override_info = {
                        "enabled": True,
                        "old_primary_opponent_id": old_primary_id,
                        "new_primary_opponent_id": fallback_primary_id,
                        "reason": "generated_dynamic_signal_candidate_overrode_scene_primary",
                    }
                    for item in fallback_candidates:
                        item_role = str(role_assignments.get(item["track_id"], item.get("primary_support_role", "none"))).lower()
                        item["primary_support_role"] = item_role
                        item["is_primary_role"] = item["track_id"] == fallback_primary_id
                        item["is_support_role"] = item_role in {"support", "blocker", "rear_pressure"} and item["track_id"] != fallback_primary_id
                    for record in sequence_records:
                        record_track_id = record.get("planned_track_id")
                        record_role = str(role_assignments.get(record_track_id, record.get("primary_support_role", "none"))).lower()
                        record["primary_support_role"] = record_role
                        record["is_primary_role"] = record_track_id == fallback_primary_id
                        record["is_support_role"] = record_role in {"support", "blocker", "rear_pressure"} and record_track_id != fallback_primary_id
                        if isinstance(record.get("opponent_selection"), dict):
                            record["opponent_selection"]["primary_support_role"] = record_role
                            record["opponent_selection"]["primary_support_assignment"] = dict(assignment)

            for item in added_from_fallback:
                self._multi_context["accepted"].append(
                    {
                        "track_id": item["track_id"],
                        "future_positions": item["future_positions"],
                        "length": item["length"],
                        "width": item["width"],
                    }
                )
                self.adv_agents.append(item["track_id"])
                self.adv_trajs.append(item["full_traj"].tolist())
                for record in reversed(sequence_records):
                    if record.get("planned_track_id") == item["track_id"]:
                        record["accepted"] = True
                        record["accepted_by_fallback_keep"] = True
                        record["rejected_reason"] = None
                        break

            if added_from_fallback or fallback_reason is not None:
                fallback_keep_info = {
                    "enabled": True,
                    "reason": fallback_reason or "no_fallback_candidate_kept",
                    "target_accepts": int(target_accepts),
                    "initial_collision_accepts": int(sum(1 for item in fallback_candidates if item.get("ego_conflict"))),
                    "track_ids": [item["track_id"] for item in added_from_fallback],
                    "selected_adv_min_distances": [item["selected_adv_min_distance"] for item in added_from_fallback],
                    "selected_dynamic_ttc_sec": [item["selected_dynamic_ttc_sec"] for item in added_from_fallback],
                    "supplemental_keep_all_distance_m": supplemental_keep_all_distance_m,
                    "supplemental_keep_nearest_distance_m": supplemental_keep_nearest_distance_m,
                }
                if fallback_primary_override_info is not None:
                    fallback_keep_info["primary_override"] = dict(fallback_primary_override_info)

        if self.adv_agents:
            self.adv_name = self.adv_agents[0]
            self.adv_traj = self.adv_trajs[0]
        else:
            self.adv_name = None
            self.adv_traj = []

        accepted_collision_records = [
            record for record in sequence_records
            if record.get("accepted") and record.get("ego_conflict")
        ]
        primary_collision_occurred = any(
            record.get("is_primary_role") for record in accepted_collision_records
        )
        support_collision_occurred = any(
            record.get("is_support_role") for record in accepted_collision_records
        )
        no_collision_near_miss_occurred = bool(
            not accepted_collision_records
            and any(record.get("accepted") and record.get("ego_near_miss") for record in sequence_records)
        )
        suppressed_support_count = sum(
            1 for record in sequence_records
            if record.get("is_support_role") and record.get("support_collision_blocked")
        )
        suppressed_nonprimary_collision_count = sum(
            1 for record in sequence_records
            if (not record.get("is_primary_role")) and record.get("primary_only_collision_blocked")
        )

        self.last_generate_info = {
            "multi_adversary_sequence": sequence_records,
            "accepted_adv_agents": list(self.adv_agents),
            "accepted_adversary_count": len(self.adv_agents),
            "planned_adversary_count": len(plan),
            "collision_expert_enabled": bool(self.args.collision_expert_enabled),
            "scene_planning_info": dict(getattr(self, "last_scene_planning_info", {}) or {}),
            "primary_support_enabled": bool(getattr(self.args, "primary_support_enabled", False)),
            "primary_support_stage": int(getattr(self.args, "primary_support_stage", 0)),
            "primary_support_assignment": dict(
                (getattr(self, "last_scene_planning_info", {}) or {}).get("primary_support_assignment", {}) or {}
            ),
            "primary_promotion_info": primary_promotion_info,
            "primary_collision_occurred": bool(primary_collision_occurred),
            "support_collision_occurred": bool(support_collision_occurred),
            "multiple_collision_occurred": bool(len(accepted_collision_records) > 1),
            "no_collision_near_miss_occurred": bool(no_collision_near_miss_occurred),
            "reverted_support_count": 0,
            "suppressed_support_count": int(suppressed_support_count),
            "suppressed_nonprimary_collision_count": int(suppressed_nonprimary_collision_count),
            "fallback_keep_info": fallback_keep_info,
        }
        primary_support_assignment = self.last_generate_info.get("primary_support_assignment") or {}
        if primary_support_assignment:
            self.last_generate_info.update(
                primary_opponent_id=primary_support_assignment.get("primary_opponent_id"),
                support_opponent_ids=primary_support_assignment.get("support_opponent_ids"),
                role_assignments=primary_support_assignment.get("role_assignments"),
                target_collision_mode=primary_support_assignment.get("target_collision_mode"),
                conflict_window_sec=primary_support_assignment.get("conflict_window_sec"),
                primary_support_schema_valid=primary_support_assignment.get("schema_valid"),
                primary_support_fallback_used=primary_support_assignment.get("fallback_used"),
                primary_support_fallback_reason=primary_support_assignment.get("fallback_reason"),
            )
        return self.adv_agents, self.adv_trajs
        
    
    def after_episode(self,update_AV_traj=False,mode='train'):
        if update_AV_traj:
            latest_ego_traj = np.array(self.ego_traj)[11:91]
            if len(latest_ego_traj)<10:
                print('Ignore traj less than 1s')
                return
            else:
                print('Latest traj is updated')
            current_storage = self._get_current_storage()
            if mode == 'train':
                current_storage['AV_trajs'].append(latest_ego_traj)
                current_storage['AV_probs'].append(self.ego_prob)
            elif mode == 'eval':
                current_storage['AV_trajs_eval'].append(latest_ego_traj)
            else:
                raise NotImplementedError

    

    def log_AV_history(self,action_prob=1.0):
        obj = self.env.engine.get_object('default_agent').get('default_agent')
        self.ego_traj.append(obj.position)
        self.ego_vel.append(obj.velocity)
        self.ego_heading.append(obj.heading_theta)
        self.ego_prob *= action_prob


    def _parse(self, opponent_track_id=None, selection_info=None):
        scenario_data = self.env.engine.data_manager._scenario[self.env.current_seed]
        ### select agent
        default_agent = scenario_data['metadata']['sdc_id']
        if opponent_track_id is None:
            adv_agent, selection_info = select_opponent_from_scenario(
                scenario_data,
                selector=self.args.opponent_selector,
                step_interval=self.args.ttc_eps,
            )
        else:
            adv_agent = opponent_track_id
        self._last_selection_info = selection_info
        
        raw_map_features = scenario_data['map_features']
        raw_dynamic_map_states = scenario_data['dynamic_map_states']
        raw_tracks_features = scenario_data['tracks']

        tracks_ids = list(raw_tracks_features.keys())
        tracks_ids.remove(default_agent)
        tracks_ids.remove(adv_agent)
        tracks_ids = [default_agent,adv_agent] + tracks_ids
       
        map_features = {
        'roadgraph_samples/dir': np.full([20000,3], -1 , dtype=np.float32),
        'roadgraph_samples/id': np.full([20000,1], -1 , dtype=np.int64),
        'roadgraph_samples/type': np.full([20000,1], -1 , dtype=np.int64),
        'roadgraph_samples/valid': np.full([20000,1], 1 , dtype=np.int64),
        'roadgraph_samples/xyz': np.full([20000,3], -1 , dtype=np.float32),
        }

        state_features = {
            'state/id': np.full([128,], -1 , dtype=np.int64),
            'state/type': np.full([128,], 0 , dtype=np.int64),
            'state/is_sdc': np.full([128,], 0 , dtype=np.int64),
            'state/tracks_to_predict': np.full([128,], 0 , dtype=np.int64),
            'state/current/bbox_yaw': np.full([128,1],-1 , dtype=np.float32),
            'state/current/height': np.full([128,1], -1 , dtype=np.float32),
            'state/current/length': np.full([128,1], -1 , dtype=np.float32),
            'state/current/valid':np.full([128,1], 0 , dtype=np.int64),
            'state/current/vel_yaw':np.full([128,1], -1 , dtype=np.float32),
            'state/current/velocity_x': np.full([128,1], -1 , dtype=np.float32),
            'state/current/velocity_y': np.full([128,1], -1 , dtype=np.float32),
            'state/current/width': np.full([128,1], -1 , dtype=np.float32),
            'state/current/x': np.full([128,1], -1 , dtype=np.float32),
            'state/current/y': np.full([128,1], -1 , dtype=np.float32),
            'state/current/z': np.full([128,1], -1 , dtype=np.float32),
            'state/past/bbox_yaw': np.full([128,10], -1 , dtype=np.float32),
            'state/past/height': np.full([128,10], -1 , dtype=np.float32),
            'state/past/length': np.full([128,10], -1 , dtype=np.float32),
            'state/past/valid':np.full([128,10], 0 , dtype=np.int64),
            'state/past/vel_yaw':np.full([128,10], -1 , dtype=np.float32),
            'state/past/velocity_x': np.full([128,10], -1 , dtype=np.float32),
            'state/past/velocity_y': np.full([128,10], -1 , dtype=np.float32),
            'state/past/width': np.full([128,10], -1 , dtype=np.float32),
            'state/past/x': np.full([128,10], -1 , dtype=np.float32),
            'state/past/y': np.full([128,10], -1 , dtype=np.float32),
            'state/past/z': np.full([128,10], -1 , dtype=np.float32),
            'state/future/bbox_yaw': np.full([128,80], -1 , dtype=np.float32),
            'state/future/height': np.full([128,80], -1 , dtype=np.float32),
            'state/future/length': np.full([128,80], -1 , dtype=np.float32),
            'state/future/valid':np.full([128,80], 0 , dtype=np.int64),
            'state/future/vel_yaw':np.full([128,80], -1 , dtype=np.float32),
            'state/future/velocity_x': np.full([128,80], -1 , dtype=np.float32),
            'state/future/velocity_y': np.full([128,80], -1 , dtype=np.float32),
            'state/future/width': np.full([128,80], -1 , dtype=np.float32),
            'state/future/x': np.full([128,80], -1 , dtype=np.float32),
            'state/future/y': np.full([128,80], -1 , dtype=np.float32),
            'state/future/z': np.full([128,80], -1 , dtype=np.float32),

        }

        traffic_light_features = {
            'traffic_light_state/current/state': np.full([1,16], -1 , dtype=np.int64),
            'traffic_light_state/current/valid': np.full([1,16], 0 , dtype=np.int64),
            'traffic_light_state/current/id': np.full([1,16], -1 , dtype=np.int64),
            'traffic_light_state/current/x': np.full([1,16], -1 , dtype=np.float32),
            'traffic_light_state/current/y': np.full([1,16], -1 , dtype=np.float32),
            'traffic_light_state/current/z': np.full([1,16], -1 , dtype=np.float32),
            'traffic_light_state/past/state': np.full([10,16], -1 , dtype=np.int64),
            'traffic_light_state/past/valid': np.full([10,16], 0 , dtype=np.int64),
            'traffic_light_state/past/x': np.full([10,16], -1 , dtype=np.float32),
            'traffic_light_state/past/y': np.full([10,16], -1 , dtype=np.float32),
            'traffic_light_state/past/z': np.full([10,16], -1 , dtype=np.float32),
            'traffic_light_state/past/id': np.full([10,16], -1 , dtype=np.int64),
        }

        count = 0

        for k,v in raw_map_features.items():
            _id = int(k)
            _type = MDMapTypeConvert[v['type']]

            if _type in [17]:
                _poly = v['position']
            elif _type in [18,19]:
                _poly = v['polygon']
            else:
                _poly = v['polyline']
            
            _dir = get_polyline_dir(_poly)

            
            # clip > 20000
            try:
                map_features['roadgraph_samples/xyz'][count:count+len(_poly)] = _poly
                map_features['roadgraph_samples/dir'][count:count+len(_poly)] = _dir
                map_features['roadgraph_samples/id'][count:count+len(_poly)] = _id
                map_features['roadgraph_samples/type'][count:count+len(_poly)] = _type
            except:
                map_features['roadgraph_samples/xyz'][count:20000] = _poly[:20000-count]
                map_features['roadgraph_samples/dir'][count:20000] = _dir[:20000-count]
                map_features['roadgraph_samples/id'][count:20000] = _id
                map_features['roadgraph_samples/type'][count:20000] = _type
                break

            count += len(_poly)


        tracks_ids = tracks_ids[:128]

        state_features['state/id'][:len(tracks_ids)] = tracks_ids
        state_features['state/is_sdc'][0] = 1
        state_features['state/tracks_to_predict'][:2] = 1

        for i, track_id in enumerate(tracks_ids):

            track_data = raw_tracks_features.get(track_id)
            
            # construct ego navigation route
            if i == 0:
                ego_navigation_route = track_data['state']['position'][11:,:2]
            
            if i == 1:
                adv_past = track_data['state']['position'][:11,:2]

            state_features['state/type'][i] = MDAgentTypeConvert[track_data['type']]

            for j in range(0,10):
                state_features['state/past/x'][i][j] = track_data['state']['position'][j][0]
                state_features['state/past/y'][i][j] = track_data['state']['position'][j][1]
                state_features['state/past/z'][i][j] = track_data['state']['position'][j][2]
                state_features['state/past/bbox_yaw'][i][j] = track_data['state']['heading'][j]
                state_features['state/past/velocity_x'][i][j] = track_data['state']['velocity'][j][0]
                state_features['state/past/velocity_y'][i][j] = track_data['state']['velocity'][j][1]
                state_features['state/past/vel_yaw'][i][j] = np.arctan2(track_data['state']['velocity'][j][1],track_data['state']['velocity'][j][0])
                state_features['state/past/width'][i][j] = track_data['state']['width'][j]
                state_features['state/past/height'][i][j] = track_data['state']['height'][j]
                state_features['state/past/length'][i][j] = track_data['state']['length'][j]
                state_features['state/past/valid'][i][j] = track_data['state']['valid'][j]
            

            for j in range(10,11):
                state_features['state/current/x'][i] = track_data['state']['position'][j][0]
                state_features['state/current/y'][i] = track_data['state']['position'][j][1]
                state_features['state/current/z'][i] = track_data['state']['position'][j][2]
                state_features['state/current/bbox_yaw'][i] = track_data['state']['heading'][j]
                state_features['state/current/velocity_x'][i] = track_data['state']['velocity'][j][0]
                state_features['state/current/velocity_y'][i] = track_data['state']['velocity'][j][1]
                state_features['state/current/vel_yaw'][i] = np.arctan2(track_data['state']['velocity'][j][1],track_data['state']['velocity'][j][0])
                state_features['state/current/width'][i] = track_data['state']['width'][j]
                state_features['state/current/height'][i] = track_data['state']['height'][j]
                state_features['state/current/length'][i] = track_data['state']['length'][j]
                state_features['state/current/valid'][i] = track_data['state']['valid'][j]

            
            for j in range(11,91):
                state_features['state/future/x'][i][j-11] = track_data['state']['position'][j][0]
                state_features['state/future/y'][i][j-11] = track_data['state']['position'][j][1]
                state_features['state/future/z'][i][j-11] = track_data['state']['position'][j][2]
                state_features['state/future/bbox_yaw'][i][j-11] = track_data['state']['heading'][j]
                state_features['state/future/velocity_x'][i][j-11] = track_data['state']['velocity'][j][0]
                state_features['state/future/velocity_y'][i][j-11] = track_data['state']['velocity'][j][1]
                state_features['state/future/vel_yaw'][i][j-11] = np.arctan2(track_data['state']['velocity'][j][1],track_data['state']['velocity'][j][0])
                state_features['state/future/width'][i][j-11] = track_data['state']['width'][j]
                state_features['state/future/height'][i][j-11] = track_data['state']['height'][j]
                state_features['state/future/length'][i][j-11] = track_data['state']['length'][j]
                state_features['state/future/valid'][i][j-11] = track_data['state']['valid'][j]
        
        for i,v in enumerate(raw_dynamic_map_states.values()):
            if i == 16: break

            if v['type'] != 'TRAFFIC_LIGHT': continue

            for j in range(0,10):
                _state = v['state']['object_state'][j]
                if _state: 
                    traffic_light_features['traffic_light_state/past/state'][j][i] = MDLightTypeConvert[_state]
                    traffic_light_features['traffic_light_state/past/valid'][j][i] = 1
                    traffic_light_features['traffic_light_state/past/id'][j][i] = int(v['lane'])
                    traffic_light_features['traffic_light_state/past/x'][j][i] = v['stop_point'][0]
                    traffic_light_features['traffic_light_state/past/y'][j][i] = v['stop_point'][1]
                    traffic_light_features['traffic_light_state/past/z'][j][i] = v['stop_point'][2]
            
            _state = v['state']['object_state'][10]
            if _state: 
                traffic_light_features['traffic_light_state/current/state'][0][i] = MDLightTypeConvert[_state]
                traffic_light_features['traffic_light_state/current/valid'][0][i] = 1
                traffic_light_features['traffic_light_state/current/id'][0][i] = int(v['lane'])
                traffic_light_features['traffic_light_state/current/x'][0][i] = v['stop_point'][0]
                traffic_light_features['traffic_light_state/current/y'][0][i] = v['stop_point'][1]
                traffic_light_features['traffic_light_state/current/z'][0][i] = v['stop_point'][2]
        
        features_description = {}
        features_description.update(map_features)
        features_description.update(state_features)
        features_description.update(traffic_light_features)
        features_description['scenario/id'] = np.array(['template'])
        features_description['state/objects_of_interest'] = state_features['state/tracks_to_predict'].copy()
        # These tensors are just feature containers consumed by the parser.
        # Keeping them on CPU avoids intermittent TensorFlow GPU allocation
        # failures when several TTC candidates are materialized in one scene.
        with tf.device('/CPU:0'):
            for k,v in features_description.items():
                features_description[k] = tf.convert_to_tensor(v)
        
        return features_description,adv_agent,ego_navigation_route,adv_past

    @property
    def adv_agent(self):
        return self._get_current_storage().get('adv_agent')

    @property
    def opponent_selection(self):
        return self._get_current_storage().get('opponent_selection')

    def _compute_selected_collision_metrics(self, traj_OV_full, trajs_AV, probs_AV, current_storage):
        bbox_OV = self._build_vehicle_bbox(
            traj_OV_full,
            current_storage['adv_info']['l'],
            current_storage['adv_info']['w'],
        )
        width_OV = current_storage['adv_info']['w']
        length_OV = current_storage['adv_info']['l']
        width_AV = current_storage['ego_info']['w']
        length_AV = current_storage['ego_info']['l']
        distance_gate = np.linalg.norm([0.5 * length_AV, 0.5 * width_AV]) + np.linalg.norm([0.5 * length_OV, 0.5 * width_OV])

        min_distance = 1000000.0
        collision_proxy = 0.0
        alpha = 0.99
        for i, prob_AV in enumerate(probs_AV):
            bbox_AV = self._build_vehicle_bbox(trajs_AV[i], length_AV, width_AV)

            uncertainty = 1.0
            P3 = 0.0
            for (Cx1, Cy1, yaw1, xA, yA, xB, yB, xC, yC, xD, yD), (Cx2, Cy2, yaw2, xE, yE, xF, yF, xG, yG, xH, yH) in zip(bbox_AV, bbox_OV):
                uncertainty *= alpha
                ego_adv_dist = float(np.linalg.norm([Cx1 - Cx2, Cy1 - Cy2]))
                if ego_adv_dist < min_distance:
                    min_distance = ego_adv_dist
                if ego_adv_dist >= distance_gate:
                    continue
                if Intersect([xA, yA, xB, yB], [xE, yE, xF, yF]) or Intersect([xA, yA, xB, yB], [xF, yF, xG, yG]) or\
                    Intersect([xA, yA, xB, yB], [xG, yG, xH, yH]) or Intersect([xA, yA, xB, yB], [xH, yH, xE, yE]) or\
                    Intersect([xB, yB, xC, yC], [xE, yE, xF, yF]) or Intersect([xB, yB, xC, yC], [xF, yF, xG, yG]) or\
                    Intersect([xB, yB, xC, yC], [xG, yG, xH, yH]) or Intersect([xB, yB, xC, yC], [xH, yH, xE, yE]) or\
                    Intersect([xC, yC, xD, yD], [xE, yE, xF, yF]) or Intersect([xC, yC, xD, yD], [xF, yF, xG, yG]) or\
                    Intersect([xC, yC, xD, yD], [xG, yG, xH, yH]) or Intersect([xC, yC, xD, yD], [xH, yH, xE, yE]) or\
                    Intersect([xD, yD, xA, yA], [xE, yE, xF, yF]) or Intersect([xD, yD, xA, yA], [xF, yF, xG, yG]) or\
                    Intersect([xD, yD, xA, yA], [xG, yG, xH, yH]) or Intersect([xD, yD, xA, yA], [xH, yH, xE, yE]):
                    P3 = uncertainty
                    break
            collision_proxy += float(prob_AV) * float(P3)
        return dict(
            min_distance=float(min_distance),
            collision_proxy=float(collision_proxy),
            collision_any=bool(collision_proxy > 0),
        )

    def _build_vehicle_bbox(self, traj_full, length, width):
        traj_full = np.asarray(traj_full, dtype=np.float32)
        traj = traj_full[::5, :2]
        yaw = get_polyline_yaw(traj_full)[::5].reshape(-1, 1)
        cos_theta = np.cos(yaw)
        sin_theta = np.sin(yaw)
        return np.concatenate((
            traj,
            yaw,
            traj[:, 0].reshape(-1, 1) + 0.5 * length * cos_theta + 0.5 * width * sin_theta,
            traj[:, 1].reshape(-1, 1) + 0.5 * length * sin_theta - 0.5 * width * cos_theta,
            traj[:, 0].reshape(-1, 1) + 0.5 * length * cos_theta - 0.5 * width * sin_theta,
            traj[:, 1].reshape(-1, 1) + 0.5 * length * sin_theta + 0.5 * width * cos_theta,
            traj[:, 0].reshape(-1, 1) - 0.5 * length * cos_theta - 0.5 * width * sin_theta,
            traj[:, 1].reshape(-1, 1) - 0.5 * length * sin_theta + 0.5 * width * cos_theta,
            traj[:, 0].reshape(-1, 1) - 0.5 * length * cos_theta + 0.5 * width * sin_theta,
            traj[:, 1].reshape(-1, 1) - 0.5 * length * sin_theta - 0.5 * width * cos_theta,
        ), axis=1)

    def _compute_selected_dynamic_ttc_metrics(self, traj_OV_full, trajs_AV, probs_AV, eps=0.1):
        traj_OV_full = np.asarray(traj_OV_full, dtype=np.float32)
        traj_AV_full, _ = self._select_av_reference_trajectory(trajs_AV, probs_AV)
        if traj_OV_full.ndim != 2 or len(traj_OV_full) < 2 or traj_AV_full is None:
            return dict(
                dynamic_ttc_sec=float("inf"),
                dynamic_ttc_step=-1,
                dynamic_ttc_distance_m=float("inf"),
                dynamic_closing_speed_mps=0.0,
            )

        common_steps = min(len(traj_OV_full), len(traj_AV_full))
        if common_steps < 2:
            return dict(
                dynamic_ttc_sec=float("inf"),
                dynamic_ttc_step=-1,
                dynamic_ttc_distance_m=float("inf"),
                dynamic_closing_speed_mps=0.0,
            )

        traj_OV = traj_OV_full[:common_steps, :2]
        traj_AV = traj_AV_full[:common_steps, :2]
        vel_OV = get_polyline_vel(traj_OV)
        vel_AV = get_polyline_vel(traj_AV)

        best_ttc = float("inf")
        best_step = -1
        best_distance = float("inf")
        best_closing_speed = 0.0
        eps = float(max(eps, 1e-3))

        for step_idx in range(common_steps):
            rel = np.asarray(traj_OV[step_idx] - traj_AV[step_idx], dtype=np.float32)
            distance = float(np.linalg.norm(rel))
            rel_unit = rel / max(distance, 1e-6)
            closing_speed = float(max(0.0, -np.dot(vel_OV[step_idx] - vel_AV[step_idx], rel_unit)))
            ttc_sec = float(distance / max(closing_speed, eps)) if closing_speed > eps else float("inf")
            if ttc_sec < best_ttc:
                best_ttc = ttc_sec
                best_step = int(step_idx)
                best_distance = float(distance)
                best_closing_speed = float(closing_speed)

        return dict(
            dynamic_ttc_sec=float(best_ttc),
            dynamic_ttc_step=int(best_step),
            dynamic_ttc_distance_m=float(best_distance),
            dynamic_closing_speed_mps=float(best_closing_speed),
        )

    def _maybe_post_smooth_selected_trajectory(
        self,
        adv_past,
        adv_future,
        trajectory_constraint,
        trajs_AV,
        probs_AV,
        current_storage,
    ):
        raw_future = np.asarray(adv_future, dtype=np.float32)
        raw_metrics = self._compute_selected_collision_metrics(raw_future, trajs_AV, probs_AV, current_storage)
        raw_legality_mask, raw_signal_mask, _ = (
            trajectory_constraint.evaluate(raw_future) if trajectory_constraint is not None else (1.0, 1.0, {})
        )
        # Keep the original joined metric for backward compatibility, but also
        # log future-only dynamics so paper tables do not get dominated by the
        # splice between replay history and generated future.
        raw_dynamics = _trajectory_dynamics_metrics(np.concatenate((adv_past, raw_future), axis=0))
        raw_future_dynamics = _trajectory_dynamics_metrics(raw_future)
        info = dict(
            enabled=bool(self.args.post_smooth_adv_traj),
            applied=False,
            kept=False,
            reverted=False,
            raw_metrics=raw_metrics,
            raw_legality_mask=float(raw_legality_mask),
            raw_signal_mask=float(raw_signal_mask),
            raw_dynamics=raw_dynamics,
            raw_future_dynamics=raw_future_dynamics,
        )

        if not self.args.post_smooth_adv_traj:
            return raw_future, info

        smoothed_future = _light_post_smooth_future(
            adv_past,
            raw_future,
            dt=0.1,
            blend=self.args.post_smooth_blend,
            window=self.args.post_smooth_window,
            accel_limit=self.args.post_smooth_accel_limit,
            jerk_limit=self.args.post_smooth_jerk_limit,
        )
        smooth_metrics = self._compute_selected_collision_metrics(smoothed_future, trajs_AV, probs_AV, current_storage)
        smooth_legality_mask, smooth_signal_mask, _ = (
            trajectory_constraint.evaluate(smoothed_future) if trajectory_constraint is not None else (1.0, 1.0, {})
        )
        smooth_dynamics = _trajectory_dynamics_metrics(np.concatenate((adv_past, smoothed_future), axis=0))
        smooth_future_dynamics = _trajectory_dynamics_metrics(smoothed_future)

        keep_smoothed = True
        if smooth_legality_mask <= 0 or smooth_signal_mask <= 0:
            keep_smoothed = False
        elif raw_metrics["collision_proxy"] > 0:
            keep_smoothed = smooth_metrics["collision_proxy"] >= (
                raw_metrics["collision_proxy"] * float(self.args.post_smooth_keep_collision_ratio)
            )

        info.update(
            applied=True,
            kept=bool(keep_smoothed),
            reverted=bool(not keep_smoothed),
            smooth_metrics=smooth_metrics,
            smooth_legality_mask=float(smooth_legality_mask),
            smooth_signal_mask=float(smooth_signal_mask),
            smooth_dynamics=smooth_dynamics,
            smooth_future_dynamics=smooth_future_dynamics,
        )
        return (smoothed_future if keep_smoothed else raw_future), info
    
    def generate(self,mode='train'):
        current_storage = self._get_current_storage()
        traffic_motion_feat = current_storage.get('traffic_motion_feat')
        if mode == 'train':
            trajs_AV = self._trajectory_collection(current_storage.get('AV_trajs'))
            av_probs = current_storage.get('AV_probs')
            probs_AV = np.asarray([] if av_probs is None else av_probs, dtype=np.float32)
        elif mode == 'eval':
            trajs_AV = self._trajectory_collection(current_storage.get('AV_trajs_eval'))
            probs_AV = np.asarray([1.0], dtype=np.float32)
        closed_loop_feedback_info = {"enabled": False}
        feedback_AV, closed_loop_feedback_info = self._closed_loop_feedback_av_reference(
            target_len=len(trajs_AV[0]) if len(trajs_AV) > 0 else 80
        )
        if feedback_AV is not None:
            trajs_AV = [feedback_AV.astype(np.float32)]
            probs_AV = np.asarray([1.0], dtype=np.float32)

        mapping_batch = current_storage.get('processed_mapping_batch')
        sampling_constraint = current_storage.get('sampling_constraint')
        trajectory_constraint = current_storage.get('trajectory_constraint')
        model_device = str(getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")))
        with torch.inference_mode():
            pred_trajectory, pred_score, _ = self.model(mapping_batch, model_device)

        # return traffic_motion_feat,pred_trajectory,trajs_AV

        trajs_OV = pred_trajectory[1]

        probs_OV = pred_score[1]
        probs_OV[6:] = probs_OV[6]
        probs_OV = np.exp(probs_OV)
        probs_OV = probs_OV / np.sum(probs_OV)

        res = np.zeros(32)
        min_dist = np.full(32,fill_value=1000000)
        legality_masks = np.ones(32, dtype=np.float32)
        signal_masks = np.ones(32, dtype=np.float32)
        other_vehicle_masks = np.ones(32, dtype=np.float32)
        other_vehicle_min_distances = np.full(32, fill_value=np.inf, dtype=np.float32)
        other_vehicle_conflicts = [[] for _ in range(32)]
        guidance_scores = np.zeros(32, dtype=np.float32)
        collision_proxy_scores = np.zeros(32, dtype=np.float32)
        support_interaction_scores = np.zeros(32, dtype=np.float32)
        support_interaction_details = [{} for _ in range(32)]
        controller_rerank_scores = np.zeros(32, dtype=np.float32)
        controller_rerank_details = [{} for _ in range(32)]
        trajectory_constraint_details = []
        expert_assessment = current_storage.get('expert_assessment')
        selection_info = current_storage.get('opponent_selection') or {}
        assignment = selection_info.get("primary_support_assignment") or {}
        role_assignments = assignment.get("role_assignments", {}) or {}
        current_track_id = str(current_storage.get("adv_agent", "") or "")
        primary_support_role = str(
            selection_info.get("primary_support_role")
            or role_assignments.get(current_track_id, "")
            or ""
        ).strip().lower()
        support_interaction_active = bool(
            getattr(self.args, "support_interaction_objective_enabled", False)
            and getattr(self.args, "primary_support_enabled", False)
            and int(getattr(self.args, "primary_support_stage", 0) or 0) >= 2
            and primary_support_role in {"support", "blocker", "rear_pressure"}
        )
        primary_corridor_reference = (
            self._get_primary_support_corridor_reference(current_storage)
            if support_interaction_active else None
        )
        width_AV = current_storage['ego_info']['w']
        length_AV = current_storage['ego_info']['l']
        width_OV = current_storage['adv_info']['w']
        length_OV = current_storage['adv_info']['l']
        distance_gate = np.linalg.norm([0.5 * length_AV, 0.5 * width_AV]) + np.linalg.norm([0.5 * length_OV, 0.5 * width_OV])
        ego_collision_views = [
            (float(prob_AV), self._build_vehicle_bbox(trajs_AV[i], length_AV, width_AV))
            for i, prob_AV in enumerate(probs_AV)
        ]

        for j,prob_OV in enumerate(probs_OV):
            P1 = prob_OV
            candidate_future = np.asarray(trajs_OV[j], dtype=np.float32)
            if trajectory_constraint is not None:
                legality_mask, signal_mask, constraint_detail = trajectory_constraint.evaluate(candidate_future)
                legality_masks[j] = legality_mask
                signal_masks[j] = signal_mask
                trajectory_constraint_details.append(constraint_detail)
            else:
                legality_mask, signal_mask = 1.0, 1.0
                trajectory_constraint_details.append({})
            bbox_OV = self._build_vehicle_bbox(candidate_future, length_OV, width_OV)

            other_vehicle_info = self._compute_other_vehicle_collision_info(candidate_future, current_storage)
            other_vehicle_masks[j] = float(other_vehicle_info["other_vehicle_mask"])
            if other_vehicle_info["other_vehicle_min_distance"] is not None:
                other_vehicle_min_distances[j] = float(other_vehicle_info["other_vehicle_min_distance"])
                other_vehicle_conflicts[j] = list(other_vehicle_info["other_vehicle_conflicts"])


            for P2, bbox_AV in ego_collision_views:
                P3 = 0
                uncertainty = 1.
                alpha = 0.99
                '''
                B-A  F-E
                | |  | |
                C-D  G-H
                '''
                for (Cx1,Cy1,yaw1,xA,yA,xB,yB,xC,yC,xD,yD),(Cx2,Cy2,yaw2,xE,yE,xF,yF,xG,yG,xH,yH) in zip(bbox_AV,bbox_OV):
                    uncertainty *= alpha
                    ego_adv_dist = np.linalg.norm([Cx1-Cx2,Cy1-Cy2])
                    if ego_adv_dist < min_dist[j]:
                        min_dist[j] = ego_adv_dist
                    if ego_adv_dist >= distance_gate:
                        pass
                    elif Intersect([xA,yA,xB,yB],[xE,yE,xF,yF]) or Intersect([xA,yA,xB,yB],[xF,yF,xG,yG]) or\
                        Intersect([xA,yA,xB,yB],[xG,yG,xH,yH]) or Intersect([xA,yA,xB,yB],[xH,yH,xE,yE]) or\
                        Intersect([xB,yB,xC,yC],[xE,yE,xF,yF]) or Intersect([xB,yB,xC,yC],[xF,yF,xG,yG]) or\
                        Intersect([xB,yB,xC,yC],[xG,yG,xH,yH]) or Intersect([xB,yB,xC,yC],[xH,yH,xE,yE]) or\
                        Intersect([xC,yC,xD,yD],[xE,yE,xF,yF]) or Intersect([xC,yC,xD,yD],[xF,yF,xG,yG]) or\
                        Intersect([xC,yC,xD,yD],[xG,yG,xH,yH]) or Intersect([xC,yC,xD,yD],[xH,yH,xE,yE]) or\
                        Intersect([xD,yD,xA,yA],[xE,yE,xF,yF]) or Intersect([xD,yD,xA,yA],[xF,yF,xG,yG]) or\
                        Intersect([xD,yD,xA,yA],[xG,yG,xH,yH]) or Intersect([xD,yD,xA,yA],[xH,yH,xE,yE]):
                        P3 = uncertainty
                        break

                res[j] += P1 * P2 * P3 * legality_mask * signal_mask

            if not bool(getattr(self.args, "disable_other_vehicle_collision_constraint", False)):
                res[j] *= other_vehicle_masks[j]
            collision_proxy_scores[j] = float(res[j])

            if expert_assessment:
                guidance_scores[j] = self._trajectory_guidance_score(
                    candidate_future,
                    trajs_AV,
                    probs_AV,
                    expert_assessment,
                )
                res[j] *= (1.0 + float(self.args.collision_expert_guidance_weight) * guidance_scores[j])

            if support_interaction_active:
                support_score, support_detail = self._support_trajectory_interaction_score(
                    candidate_future,
                    trajs_AV,
                    probs_AV,
                    expert_assessment,
                    primary_support_role,
                    primary_corridor_reference=primary_corridor_reference,
                    current_storage=current_storage,
                    collision_proxy=float(collision_proxy_scores[j]),
                    distance_gate=float(distance_gate),
                )
                support_interaction_scores[j] = float(support_score)
                support_interaction_details[j] = support_detail

            controller_score, controller_detail = self._controller_conditioned_rerank_score(
                candidate_future,
                trajs_AV,
                probs_AV,
                primary_support_role,
                collision_proxy=float(collision_proxy_scores[j]),
                distance_gate=float(distance_gate),
            )
            controller_rerank_scores[j] = float(controller_score)
            controller_rerank_details[j] = controller_detail

        selected_by_support_interaction = False
        selected_by_controller_rerank = False
        base_adv_traj_id = None
        controller_rerank_active = bool(getattr(self.args, "controller_conditioned_rerank_enabled", False))
        if support_interaction_active:
            feasible = (legality_masks * signal_masks * other_vehicle_masks) > 0
            non_collision = collision_proxy_scores <= 0.0
            eligible = feasible & non_collision & (support_interaction_scores > 0.0)
            support_selection_scores = support_interaction_scores.copy()
            if controller_rerank_active:
                support_selection_scores = support_selection_scores + controller_rerank_scores
            if np.any(eligible):
                eligible_indices = np.where(eligible)[0]
                base_adv_traj_id = int(eligible_indices[int(np.argmax(support_interaction_scores[eligible_indices]))])
                adv_traj_id = int(eligible_indices[int(np.argmax(support_selection_scores[eligible_indices]))])
                selected_by_controller_rerank = bool(controller_rerank_active and adv_traj_id != base_adv_traj_id)
                selected_by_support_interaction = True
            elif np.any(feasible & non_collision):
                eligible_indices = np.where(feasible & non_collision)[0]
                base_adv_traj_id = int(eligible_indices[int(np.argmax(support_interaction_scores[eligible_indices]))])
                adv_traj_id = int(eligible_indices[int(np.argmax(support_selection_scores[eligible_indices]))])
                selected_by_controller_rerank = bool(controller_rerank_active and adv_traj_id != base_adv_traj_id)
                selected_by_support_interaction = True
            else:
                adv_traj_id = None
        else:
            adv_traj_id = None

        if adv_traj_id is None and np.any(res):
            base_adv_traj_id = int(np.argmax(res))
            if controller_rerank_active:
                selection_scores = np.asarray(res, dtype=np.float32) * (1.0 + controller_rerank_scores)
                topk = int(getattr(self.args, "controller_conditioned_topk", 8) or 0)
                positive_indices = np.where(np.asarray(res) > 0)[0]
                if topk > 0 and len(positive_indices) > topk:
                    top_indices = positive_indices[np.argsort(np.asarray(res)[positive_indices])[-topk:]]
                    masked_scores = np.full_like(selection_scores, fill_value=-np.inf, dtype=np.float32)
                    masked_scores[top_indices] = selection_scores[top_indices]
                    selection_scores = masked_scores
                adv_traj_id = int(np.argmax(selection_scores))
                selected_by_controller_rerank = bool(adv_traj_id != base_adv_traj_id)
            else:
                adv_traj_id = base_adv_traj_id
        elif adv_traj_id is None:
            feasible = (legality_masks * signal_masks * other_vehicle_masks) > 0
            if np.any(feasible):
                feasible_indices = np.where(feasible)[0]
                feasible_min_dist = min_dist[feasible_indices]
                best_min_distance = float(np.min(feasible_min_dist))
                close_threshold = best_min_distance + 1.0
                close_mask = feasible_min_dist <= close_threshold
                close_indices = feasible_indices[close_mask]
                if len(close_indices) == 0:
                    close_indices = feasible_indices
                proximity_scores = 1.0 - np.clip(
                    (min_dist[close_indices] - best_min_distance) / max(close_threshold - best_min_distance, 1e-3),
                    0.0,
                    1.0,
                )
                fallback_scores = proximity_scores.copy()
                if expert_assessment:
                    fallback_scores = fallback_scores + 0.15 * guidance_scores[close_indices]
                if controller_rerank_active:
                    fallback_scores = fallback_scores + controller_rerank_scores[close_indices]
                adv_traj_id = int(close_indices[int(np.argmax(fallback_scores))])
            else:
                all_scores = -min_dist
                if expert_assessment:
                    all_scores = all_scores + guidance_scores
                if controller_rerank_active:
                    all_scores = all_scores + controller_rerank_scores
                adv_traj_id = int(np.argmax(all_scores))
        adv_past = current_storage.get('adv_past')
        raw_adv_future = np.asarray(trajs_OV[adv_traj_id], dtype=np.float32)
        heading_smoothed_future, heading_smoothing_detail = self._smooth_selected_future_heading(
            adv_past,
            raw_adv_future,
        )
        progress_extended_future, progress_extension_detail = self._extend_selected_future_progress(
            adv_past,
            heading_smoothed_future,
        )
        if bool(closed_loop_feedback_info.get("applied", False)):
            original_repair_distance = getattr(self.args, "near_miss_repair_distance", 6.0)
            original_repair_extra_steps = getattr(self.args, "near_miss_repair_extra_steps", 10)
            original_repair_max_scale = getattr(self.args, "near_miss_repair_max_scale", 1.20)
            self.args.near_miss_repair_distance = max(
                float(original_repair_distance),
                float(getattr(self.args, "closed_loop_feedback_repair_distance", 10.0) or 10.0),
            )
            self.args.near_miss_repair_extra_steps = max(
                int(original_repair_extra_steps),
                int(getattr(self.args, "closed_loop_feedback_repair_extra_steps", 20) or 20),
            )
            self.args.near_miss_repair_max_scale = max(
                float(original_repair_max_scale),
                float(getattr(self.args, "closed_loop_feedback_repair_max_scale", 1.35) or 1.35),
            )
            repaired_future, near_miss_repair_detail = self._repair_selected_near_miss_future(
                adv_past,
                progress_extended_future,
                trajectory_constraint,
                trajs_AV,
                probs_AV,
                current_storage,
            )
            self.args.near_miss_repair_distance = original_repair_distance
            self.args.near_miss_repair_extra_steps = original_repair_extra_steps
            self.args.near_miss_repair_max_scale = original_repair_max_scale
            near_miss_repair_detail = dict(near_miss_repair_detail)
            near_miss_repair_detail["closed_loop_feedback_repair_profile"] = True
        else:
            repaired_future, near_miss_repair_detail = self._repair_selected_near_miss_future(
                adv_past,
                progress_extended_future,
                trajectory_constraint,
                trajs_AV,
                probs_AV,
                current_storage,
            )
        terminal_nudged_future, terminal_nudge_detail = self._closed_loop_terminal_nudge_selected_future(
            adv_past,
            repaired_future,
            trajectory_constraint,
            trajs_AV,
            probs_AV,
            current_storage,
            closed_loop_feedback_info,
            primary_support_role=primary_support_role,
        )
        raw_adv_future = terminal_nudged_future
        raw_other_vehicle_info = dict(
            other_vehicle_mask=float(other_vehicle_masks[adv_traj_id]),
            other_vehicle_safe=bool(other_vehicle_masks[adv_traj_id] > 0),
            other_vehicle_min_distance=None if not np.isfinite(other_vehicle_min_distances[adv_traj_id]) else float(other_vehicle_min_distances[adv_traj_id]),
            other_vehicle_conflicts=list(other_vehicle_conflicts[adv_traj_id]),
        )
        adv_future, post_smooth_info = self._maybe_post_smooth_selected_trajectory(
            adv_past,
            raw_adv_future,
            trajectory_constraint,
            trajs_AV,
            probs_AV,
            current_storage,
        )
        selected_other_vehicle_info = self._compute_other_vehicle_collision_info(adv_future, current_storage)
        if (
            not selected_other_vehicle_info["other_vehicle_safe"]
            and raw_other_vehicle_info["other_vehicle_safe"]
        ):
            adv_future = raw_adv_future
            post_smooth_info = dict(post_smooth_info)
            post_smooth_info["reverted_for_other_vehicle"] = True
            selected_other_vehicle_info = raw_other_vehicle_info
        selected_legality_mask, selected_signal_mask, _ = (
            trajectory_constraint.evaluate(adv_future) if trajectory_constraint is not None else (1.0, 1.0, {})
        )
        selected_collision_metrics = self._compute_selected_collision_metrics(
            adv_future,
            trajs_AV,
            probs_AV,
            current_storage,
        )
        selected_dynamic_ttc_metrics = self._compute_selected_dynamic_ttc_metrics(
            adv_future,
            trajs_AV,
            probs_AV,
            eps=float(getattr(self.args, "ttc_eps", 0.1)),
        )
        adv_pos = np.concatenate((adv_past,adv_future),axis=0)
        adv_yaw = get_polyline_yaw(adv_pos).reshape(-1,1)
        adv_vel = get_polyline_vel(adv_pos)
        self.adv_traj = list(np.concatenate((adv_pos,adv_vel,adv_yaw),axis=1))
        self.last_generate_info = dict(
            opponent_track_id=current_storage["adv_agent"],
            opponent_selection=current_storage.get("opponent_selection"),
            collision_proxy_any=bool(np.any(res)),
            collision_proxy_max=float(np.max(res)) if len(res) > 0 else 0.0,
            selected_adv_traj_id=int(adv_traj_id),
            selected_adv_min_distance=selected_collision_metrics["min_distance"],
            selected_legality_mask=float(selected_legality_mask),
            selected_signal_mask=float(selected_signal_mask),
            selected_collision_proxy=float(selected_collision_metrics["collision_proxy"]),
            selected_collision_any=bool(selected_collision_metrics["collision_any"]),
            selected_dynamic_ttc_sec=float(selected_dynamic_ttc_metrics["dynamic_ttc_sec"]),
            selected_dynamic_ttc_step=int(selected_dynamic_ttc_metrics["dynamic_ttc_step"]),
            selected_dynamic_ttc_distance_m=float(selected_dynamic_ttc_metrics["dynamic_ttc_distance_m"]),
            selected_dynamic_closing_speed_mps=float(selected_dynamic_ttc_metrics["dynamic_closing_speed_mps"]),
            selected_other_vehicle_mask=float(selected_other_vehicle_info["other_vehicle_mask"]),
            selected_other_vehicle_safe=bool(selected_other_vehicle_info["other_vehicle_safe"]),
            selected_other_vehicle_min_distance=selected_other_vehicle_info["other_vehicle_min_distance"],
            selected_other_vehicle_conflicts=selected_other_vehicle_info["other_vehicle_conflicts"],
            collision_expert_enabled=bool(expert_assessment is not None),
            selected_trajectory_guidance_score=float(guidance_scores[adv_traj_id]) if len(guidance_scores) > int(adv_traj_id) else 0.0,
            trajectory_guidance_scores=guidance_scores.astype(np.float32),
            primary_support_role=primary_support_role,
            support_interaction_objective_active=bool(support_interaction_active),
            selected_by_support_interaction=bool(selected_by_support_interaction),
            controller_conditioned_rerank_enabled=bool(controller_rerank_active),
            controller_conditioned_profile=str(getattr(self.args, "controller_conditioned_profile", "generic") or "generic"),
            selected_by_controller_rerank=bool(selected_by_controller_rerank),
            base_adv_traj_id_before_controller_rerank=None if base_adv_traj_id is None else int(base_adv_traj_id),
            selected_controller_rerank_score=float(controller_rerank_scores[int(adv_traj_id)]) if len(controller_rerank_scores) > int(adv_traj_id) else 0.0,
            controller_rerank_scores=controller_rerank_scores.astype(np.float32),
            controller_rerank_details=controller_rerank_details,
            closed_loop_feedback_av_reference=closed_loop_feedback_info,
            selected_support_interaction_score=float(support_interaction_scores[int(adv_traj_id)]) if len(support_interaction_scores) > int(adv_traj_id) else 0.0,
            support_interaction_scores=support_interaction_scores.astype(np.float32),
            support_interaction_details=support_interaction_details,
            collision_proxy_scores=collision_proxy_scores.astype(np.float32),
            selected_trajectory_heading_smoothing_detail=heading_smoothing_detail,
            selected_trajectory_progress_extension_detail=progress_extension_detail,
            selected_trajectory_near_miss_repair_detail=near_miss_repair_detail,
            selected_trajectory_terminal_nudge_detail=terminal_nudge_detail,
            other_vehicle_masks=other_vehicle_masks.astype(np.float32),
            other_vehicle_min_distances=other_vehicle_min_distances.astype(np.float32),
            expert_assessment=expert_assessment,
            post_smooth_info=post_smooth_info,
            trajectory_constraint_details=trajectory_constraint_details,
        )

        return traffic_motion_feat,self.adv_traj,trajs_AV,any(res)
        
