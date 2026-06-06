# -*- coding: utf-8 -*-

# =====================================
# @Time    : 2021/11/12
# @Author  : Chen Chen (Tsinghua Univ.)
# @FileName: PODAR.py
# =====================================

from dataclasses import dataclass, field
import numpy as np
from shapely.geometry import Polygon
from math import cos, sin, pi, atan2, sqrt
from typing import List, Tuple
import pickle
try:
    from RiskPerception.perception import RiskPerceptionCalculator
except Exception:
    class RiskPerceptionCalculator:
        """Fallback used when the original UIRAM perception package is unavailable."""

        def calculate_risk_field(self, ego):
            return None

        def get_risk_field_bounds(self, risk_field):
            return {
                "x_min": -float("inf"),
                "x_max": float("inf"),
                "y_min": -float("inf"),
                "y_max": float("inf"),
            }
import pickle
from sklearn.preprocessing import StandardScaler
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mod_prediction"))

try:
    from mod_prediction.main import WaleNet
except Exception:
    class WaleNet:
        """Fallback predictor for CAT-only UIRAM ranking experiments."""

        def __init__(self, *args, **kwargs):
            pass

        def step(self, *args, **kwargs):
            return {}

# ---- Stochastic controls for smoothness ----
RNG_SEED = 2025
RNG = np.random.default_rng(RNG_SEED)

MC_SAMPLES = 500


def _cat_track_state(track, index):
    state = track["state"]
    position = np.asarray(state["position"][index][:2], dtype=np.float64)
    velocity = np.asarray(state["velocity"][index][:2], dtype=np.float64)
    heading = float(np.asarray(state["heading"][index], dtype=np.float64))
    return position, velocity, heading


def _cat_track_valid(track, index):
    valid = track["state"]["valid"]
    return 0 <= index < len(valid) and bool(valid[index])


def _cat_future_arrays(track, start_index, horizon_steps, step_interval):
    state = track["state"]
    max_index = len(state["valid"])
    positions = []
    velocities = []
    headings = []
    last_position, last_velocity, last_heading = _cat_track_state(track, start_index)
    for offset in range(horizon_steps):
        idx = start_index + offset
        if idx < max_index and bool(state["valid"][idx]):
            position, velocity, heading = _cat_track_state(track, idx)
        else:
            dt = max(0, idx - start_index) * step_interval
            position = last_position + last_velocity * dt
            velocity = last_velocity
            heading = last_heading
        positions.append(position)
        velocities.append(velocity)
        headings.append(heading)
    return (
        np.asarray(positions, dtype=np.float64),
        np.asarray(velocities, dtype=np.float64),
        np.asarray(headings, dtype=np.float64),
    )


def _current_ttc(ego_pos, ego_vel, obj_pos, obj_vel, eps):
    rel = obj_pos - ego_pos
    distance = float(np.linalg.norm(rel))
    rel_unit = rel / max(distance, 1e-6)
    closing_speed = float(max(0.0, -np.dot(obj_vel - ego_vel, rel_unit)))
    ttc_sec = float(distance / max(closing_speed, eps)) if closing_speed > eps else float("inf")
    return distance, closing_speed, ttc_sec


def score_cat_scenario_pair(
    scenario_data,
    candidate_track_id,
    horizon_steps=40,
    step_interval=0.1,
    eps=0.1,
):
    """Compute a lightweight UIRAM-style risk score for a CAT/WOMD scenario pair.

    This CAT adapter keeps the core UIRAM idea: risk is high when the predicted
    interaction has large collision damage, small spatial separation, near-term
    timing, and high overlap probability. It avoids CommonRoad/WaleNet-only
    dependencies so that UIRAM can be used as a drop-in opponent selector.
    """
    metadata = scenario_data["metadata"]
    tracks = scenario_data["tracks"]
    ego_id = metadata["sdc_id"]
    current_time_index = int(metadata.get("current_time_index", 10))
    if ego_id not in tracks or candidate_track_id not in tracks:
        raise ValueError("Ego or candidate track is missing")

    ego_track = tracks[ego_id]
    obj_track = tracks[candidate_track_id]
    if not _cat_track_valid(ego_track, current_time_index):
        raise ValueError(f"Ego track {ego_id} is invalid at index {current_time_index}")
    if not _cat_track_valid(obj_track, current_time_index):
        raise ValueError(f"Candidate track {candidate_track_id} is invalid at index {current_time_index}")

    ego_pos0, ego_vel0, ego_heading0 = _cat_track_state(ego_track, current_time_index)
    obj_pos0, obj_vel0, obj_heading0 = _cat_track_state(obj_track, current_time_index)
    distance, closing_speed, ttc_sec = _current_ttc(ego_pos0, ego_vel0, obj_pos0, obj_vel0, eps)

    ego_pos, ego_vel, _ = _cat_future_arrays(ego_track, current_time_index, horizon_steps, step_interval)
    obj_pos, obj_vel, _ = _cat_future_arrays(obj_track, current_time_index, horizon_steps, step_interval)

    rel_pos = obj_pos - ego_pos
    center_dist = np.linalg.norm(rel_pos, axis=1)
    rel_unit = rel_pos / np.maximum(center_dist[:, None], 1e-6)
    rel_vel = obj_vel - ego_vel
    closing_curve = np.maximum(0.0, -np.sum(rel_vel * rel_unit, axis=1))
    abs_speed_curve = np.linalg.norm(ego_vel, axis=1) + np.linalg.norm(obj_vel, axis=1)

    # UIRAM/PODAR-style damage, spatial attenuation and temporal attenuation.
    damage = 2.0 * np.log1p(0.5 * (0.7 * closing_curve + 0.3 * abs_speed_curve) + 0.9)
    combined_radius = 0.5 * np.sqrt(4.5 ** 2 + 1.8 ** 2) + 0.5 * np.sqrt(4.5 ** 2 + 1.8 ** 2)
    clearance = np.maximum(center_dist - combined_radius, 0.0)
    time_t = np.arange(len(center_dist), dtype=np.float64) * step_interval
    weight_t = 0.4 / (time_t + 0.4)
    distance_attenuation = 0.25 / (clearance + 0.25)
    overlap_probability = np.exp(-np.square(clearance / 2.5))
    risk_curve = damage * (0.5 * distance_attenuation + 0.5 * overlap_probability) * weight_t
    if len(risk_curve) > 2:
        risk_curve[1:-1] = 0.25 * risk_curve[:-2] + 0.5 * risk_curve[1:-1] + 0.25 * risk_curve[2:]

    max_risk_step = int(np.argmax(risk_curve)) if len(risk_curve) else 0
    min_distance_step = int(np.argmin(center_dist)) if len(center_dist) else 0
    max_risk = float(np.max(risk_curve)) if len(risk_curve) else 0.0
    min_distance = float(center_dist[min_distance_step]) if len(center_dist) else float("inf")
    collision_margin = float(np.min(center_dist - combined_radius)) if len(center_dist) else float("inf")

    return {
        "track_id": candidate_track_id,
        "ego_id": ego_id,
        "current_time_index": current_time_index,
        "distance_m": distance,
        "closing_speed_mps": closing_speed,
        "ttc_sec": ttc_sec,
        "ego_speed_mps": float(np.linalg.norm(ego_vel0)),
        "candidate_speed_mps": float(np.linalg.norm(obj_vel0)),
        "heading_delta_deg": float(abs(np.degrees(np.arctan2(np.sin(obj_heading0 - ego_heading0), np.cos(obj_heading0 - ego_heading0))))),
        "risk_score": max_risk,
        "uiram_risk": max_risk,
        "uiram_risk_pro": float(np.max(damage * overlap_probability * weight_t)) if len(risk_curve) else 0.0,
        "uiram_max_risk_step": max_risk_step,
        "uiram_min_distance_step": min_distance_step,
        "uiram_min_distance_m": min_distance,
        "uiram_collision_margin_m": collision_margin,
        "uiram_predicted_collision": bool(collision_margin <= 0.0),
        "selector_source": "UIRAM.cat_adapter",
    }


def rank_cat_scenario_candidates(
    scenario_data,
    topk=6,
    eps=0.1,
    horizon_seconds=4.0,
    step_interval=0.1,
):
    """Rank valid CAT/WOMD vehicle candidates with the UIRAM-style risk score."""
    metadata = scenario_data["metadata"]
    tracks = scenario_data["tracks"]
    ego_id = metadata["sdc_id"]
    current_time_index = int(metadata.get("current_time_index", 10))
    horizon_steps = max(2, int(round(float(horizon_seconds) / max(float(step_interval), 1e-6))) + 1)

    candidate_details = []
    for track_id, track in tracks.items():
        if track_id == ego_id:
            continue
        if track.get("type") != "VEHICLE":
            continue
        if not _cat_track_valid(track, current_time_index):
            continue
        try:
            candidate_details.append(
                score_cat_scenario_pair(
                    scenario_data,
                    track_id,
                    horizon_steps=horizon_steps,
                    step_interval=step_interval,
                    eps=eps,
                )
            )
        except Exception:
            continue

    if not candidate_details:
        raise ValueError("No valid vehicle candidates available for UIRAM opponent selection")

    candidate_details.sort(
        key=lambda detail: (
            -float(detail.get("uiram_risk", detail.get("risk_score", 0.0))),
            float(detail.get("uiram_min_distance_m", detail.get("distance_m", float("inf")))),
            bool(np.isinf(float(detail.get("ttc_sec", float("inf"))))),
            float(detail.get("ttc_sec", float("inf"))),
        )
    )
    for rank, detail in enumerate(candidate_details, start=1):
        detail["rank_by_uiram"] = rank
        # Keep legacy field names so downstream CAT/Collision Expert code can
        # consume UIRAM ranking without touching trajectory generation logic.
        detail["rank_by_ttc"] = rank
    return candidate_details[: max(1, int(topk))]

class Veh_obj:
    """Basic class of a object
    risk will be assessed and saved to each instance of this class
    """
    def __init__(self, type='car', x0=0., y0=0., speed=0., phi0=0., a0=0., phi_a0=0.,
                 mass=-1., sensitive=-1., length=-1., width=-1., max_dece=7.5,
                 vehicle_id=-1, scenario=None, time_step=0):
        # basic information
        self.type = type  # vehicle type, determine shapes and sensitive 
        self.x0 = x0  # position X, unit: m
        self.y0 = y0  # position Y, unit: m
        self.speed = speed  # speed, unit: m/s
        self.phi0 = phi0  # heading angle, to right is zero. unit: rad
        self.a0 = a0  # acceleration, unit: m/s^2
        self.phi_a0 = phi_a0  # yaw rate, unit: rad/s
        self.mass = mass  # mass, unit: ton
        self.sensitive = sensitive  # how vulnerable the obj is
        self.length = length  # shape L
        self.width = width  # shape W
        self.max_dece = max_dece  # maximum deceleration values, unit: m/s^2
        
        # 添加车辆ID和CommonRoad相关信息
        self.vehicle_id = vehicle_id  # 车辆ID
        self.scenario = scenario  # CommonRoad场景对象
        self.time_step = time_step  # 当前时间步
        
        # intermediate variables from trajectory prediction
        self.x_pred = np.ndarray(0, )  # predicted position X
        self.y_pred = np.ndarray(0, )  # predicted position Y
        self.v_pred = np.ndarray(0, )  # predicted speed
        self.phi_pred = np.ndarray(0, )  # predicted heading angle 
        self.a_pred = np.ndarray(0, )  # predicted acceleration
        
        # 添加不确定性相关字段
        self.pred_cov = np.ndarray(0, )  # prediction covariance matrices (n_steps, 2, 2)
        self.pred_variance = np.ndarray(0, )  # prediction variance (n_steps, 2)
        self.pred_std = np.ndarray(0, )  # prediction standard deviation (n_steps, 2)
        
        self.virtual_center_x = np.ndarray(0, )  
        self.virtual_center_y = np.ndarray(0, )
        
        # results of risk assessment
        self.risk = 0.  # final determined risk values, scalar
        self.collided = False  # if will be a collision in predicted horizon
        self.rc = False  # if a collision occurs at current (real collision)
        
        # 碰撞概率相关字段
        self.collision_prob = np.ndarray(0, )  # collision probability at each time step
        self.risk_pro = 0.  # risk combined with collision probability
        
        # intermediate variables from risk assessment
        self.future_position = []  # list of Shapely Polygon obj. to calculate the minimum distance between ego and surr. veh.
        self.risk_curve = np.ndarray(0, )  # predicted risk values in predicted horizon
        self.dis_t = np.ndarray(0, )  # distance between ego and surr. veh. in predicted horizon
        self.damage = np.ndarray(0, )  # predicted collision damage in predicted horizon
        self.dis_de_curve = np.ndarray(0, )  # spatial attenuation curve in predicted horizon
        self.weight_t = np.ndarray(0, )  # temporal attenuation curve in predicted horizon
        self.delta_v = np.ndarray(0, )  # speed differences in predicted horizon
        self.abs_v = np.ndarray(0, )  # speed amplitude of the two vehicle in predicted horizon
        self.attention = 1  # useless
        self.max_risk_step = None  # the index of maximum risk value in risk_curve
        
        # used for render: draw a rectangle to represent a vehicle (use matplotlib)
        self.rect_x = None  # left-bottom point X
        self.rect_y = None  # left-bottom point Y
        self.rect_phi = None
        
        # 调用初始化方法设置默认参数
        self.__post_init__()  

    def __post_init__(self):
        """set default parameters
        """
        assert self.type in ['car', 'tru', 'bic', 'ped'], "vehicle type should be one of {'car', 'tru', 'bic', 'ped'}"
        if self.type == 'car':
            if self.mass == -1.: self.mass = 1.0
            if self.sensitive == -1.: self.sensitive = 1
            if self.length == -1.: self.length = 4.5
            if self.width == -1.: self.width = 1.8
        elif self.type == 'tru':
            if self.mass == -1.: self.mass = 2.0
            if self.sensitive == -1.: self.sensitive = 1
            if self.length == -1.: self.length = 6
            if self.width == -1.: self.width = 1.9
        elif self.type == 'bic':
            if self.mass == -1.: self.mass = 1.4
            if self.sensitive == -1.: self.sensitive = 2
            if self.length == -1.: self.length = 1.65
            if self.width == -1.: self.width = 0.7
        elif self.type == 'ped':
            if self.mass == -1.: self.mass = 1.4
            if self.sensitive == -1.: self.sensitive = 3
            if self.length == -1.: self.length = 0.6
            if self.width == -1.: self.width = 0.6
    
    def update(self, **kwargs):
        """update related parameters during calculation
        """
        for key, val in kwargs.items():
            assert key in vars(self), '{} is not a class attr'.format(key)
            exec("self.{0}=val".format(key), {'self': self, 'val': val})

    def init_rect(self):
        veh_beta = atan2(self.width / 2, self.length / 2)
        veh_r = np.sqrt(self.width ** 2 + self.length ** 2) / 2
        self.rect_x = self.x0 - veh_r * cos(self.phi0 + veh_beta)
        self.rect_y = self.y0 - veh_r * sin(self.phi0 + veh_beta)
        self.rect_phi = self.phi0 / pi * 180.

@dataclass
class Vehicles:
    """used to deal risk assessment for vehicles"""
    vehicles: List[Veh_obj] = field(default_factory=list)  # 存储所有车辆
    ego_id: int = 0  # ego车辆的索引，默认为第一辆
    step_interval: float = 0.1
    scenario: object = None  # CommonRoad场景
    wale_net_predictor: object = None  # WaleNet预测器
    risk_calculator: object = None  # 风险感知计算器
    ego_risk_field: object = None  # ego车辆的安全域
    use_ego_safety_filter: bool = True  # False/True if chose the filter
    use_collision_prob_risk: bool = True  # True: use collision probability risk, False: use traditional risk
    
    def __post_init__(self):
        """初始化 WaleNet 预测器和风险感知计算器"""
        if self.scenario is not None:
            self.wale_net_predictor = WaleNet(self.scenario, mpl_backend="Agg")
        self.risk_calculator = RiskPerceptionCalculator()
    
    def load_scenario_vehicles(self, scenario, time_step=0):
        """从CommonRoad场景加载所有车辆"""
        self.scenario = scenario
        self.vehicles.clear()
        
        # 初始化 WaleNet 预测器
        self.wale_net_predictor = WaleNet(scenario, mpl_backend="Agg")
        
        # 初始化风险感知计算器
        self.risk_calculator = RiskPerceptionCalculator()
        
        # 获取所有动态障碍物
        obstacle_ids = list(scenario._dynamic_obstacles.keys())
        obstacle_ids.sort()  # 确保第一辆车是ego
        
        for i, obs_id in enumerate(obstacle_ids):
            vehicle = scenario._dynamic_obstacles[obs_id]
            current_state = vehicle.prediction.trajectory.state_list[time_step]
            
            # 获取车辆状态信息
            x0 = current_state.position[0]
            y0 = current_state.position[1]
            speed = current_state.velocity
            phi0 = current_state.orientation
            a0 = getattr(current_state, 'acceleration', 0.0)
            phi_a0 = getattr(current_state, 'yaw_rate', 0.0)
            
            # 创建 Veh_obj 实例
            veh = Veh_obj(
                type='car',
                x0=x0,
                y0=y0,
                speed=speed,
                phi0=phi0,
                a0=a0,
                phi_a0=phi_a0,
                vehicle_id=obs_id,
                scenario=scenario,
                time_step=time_step
            )
            
            self.vehicles.append(veh)
            # print(f"加载车辆 ID={obs_id}: 位置({x0:.2f}, {y0:.2f}), 速度{speed:.2f}, 角度{phi0:.2f}")
        
        # 设置第一辆车为ego
        if self.vehicles:
            self.ego_id = 0
            # 更新ego车辆的安全域
            self._update_ego_risk_field()
            # print(f"加载了 {len(self.vehicles)} 辆车, Ego车辆ID: {self.vehicles[0].vehicle_id}")
    
    def _update_ego_risk_field(self):
        """更新ego车辆的安全域"""
        if self.ego is not None and self.risk_calculator is not None:
            self.ego_risk_field = self.risk_calculator.calculate_risk_field(self.ego)
    
    def _is_in_ego_risk_perception_range(self, vehicle):
        """判断车辆是否在ego的风险感知范围内"""
        if self.ego_risk_field is None:
            return True  # 如果没有安全域，默认包含所有车辆
        
        # 获取安全域边界
        risk_bounds = self.risk_calculator.get_risk_field_bounds(self.ego_risk_field)
        
        # 检查车辆位置是否在边界内
        if not (risk_bounds['x_min'] <= vehicle.x0 <= risk_bounds['x_max'] and 
                risk_bounds['y_min'] <= vehicle.y0 <= risk_bounds['y_max']):
            # 如果不在边界内，检查车辆航向射线是否与安全域相交
            if not self._ray_intersects_risk_field(vehicle.x0, vehicle.y0, vehicle.phi0, risk_bounds):
                return False
        
        return True
    
    def _ray_intersects_risk_field(self, veh_x, veh_y, veh_theta, bounds):
        """检查车辆发出的射线是否与ego安全域相交"""
        ray_dx = cos(veh_theta)
        ray_dy = sin(veh_theta)
    
        if abs(ray_dx) < 1e-10:
            ray_dx = 1e-10 if ray_dx >= 0 else -1e-10
        if abs(ray_dy) < 1e-10:
            ray_dy = 1e-10 if ray_dy >= 0 else -1e-10
        
        t_x_min = (bounds['x_min'] - veh_x) / ray_dx
        t_x_max = (bounds['x_max'] - veh_x) / ray_dx
        t_y_min = (bounds['y_min'] - veh_y) / ray_dy
        t_y_max = (bounds['y_max'] - veh_y) / ray_dy
        
        if t_x_min > t_x_max:
            t_x_min, t_x_max = t_x_max, t_x_min
        if t_y_min > t_y_max:
            t_y_min, t_y_max = t_y_min, t_y_max
        
        t_enter = max(t_x_min, t_y_min)
        t_exit = min(t_x_max, t_y_max)
        
        return t_enter <= t_exit and t_exit >= 0
    
    @property
    def ego(self):
        """获取ego车辆"""
        if self.vehicles and 0 <= self.ego_id < len(self.vehicles):
            return self.vehicles[self.ego_id]
        return None
    
    @property
    def obj(self):
        """获取周边车辆列表（除ego外的所有车辆），可选择是否基于ego安全域进行筛选"""
        if not self.vehicles or self.ego is None:
            return []
        
        # 筛选所有非ego车辆
        all_other_vehicles = []
        for i, veh in enumerate(self.vehicles):
            if i != self.ego_id:  # 排除ego车辆
                all_other_vehicles.append(veh)
        
        # 如果不使用安全域筛选，直接返回所有车辆
        if not self.use_ego_safety_filter:
            print(f"Safety domain filtering disabled, returning all {len(all_other_vehicles)} vehicles")
            return all_other_vehicles
            
        # 使用安全域筛选
        print("Safety domain filtering enabled")

        # now = time.time()
        self._update_ego_risk_field()
        
        # 筛选在ego安全域范围内的车辆
        filtered_vehicles = []
        for veh in all_other_vehicles:
            # 判断车辆是否在ego的风险感知范围内
            if self._is_in_ego_risk_perception_range(veh):
                filtered_vehicles.append(veh)
            else:
                print(f"Vehicle {veh.vehicle_id} at ({veh.x0:.1f}, {veh.y0:.1f}) is outside ego risk perception range, filtering out...")
        # fil = time.time() - now
        # print(f"filter execution time: {fil:.6f} seconds")
        
        print(f"Filtered vehicles: {len(filtered_vehicles)}/{len(all_other_vehicles)} vehicles")
        return filtered_vehicles
    
    def predict_all_trajectories(self):
        """使用 WaleNet 预测所有车辆的轨迹"""
        if not self.wale_net_predictor or not self.vehicles:
            return
        
        # 获取所有车辆ID
        all_ids = [veh.vehicle_id for veh in self.vehicles]
        
        # 使用 WaleNet 进行预测
        predictions = self.wale_net_predictor.step(self.vehicles[0].time_step, all_ids)
        
        # 将预测结果更新到对应的车辆对象
        for veh in self.vehicles:
            if veh.vehicle_id in predictions:
                pred_data = predictions[veh.vehicle_id]
                positions = pred_data['pos_list']
                covariances = pred_data['cov_list']
                
                if len(positions) > 0:
                    # 限制预测长度为40个时间步
                    max_pred_length = 40
                    positions = positions[:max_pred_length]
                    covariances = covariances[:max_pred_length]
                    
                    # 更新预测轨迹
                    veh.x_pred = positions[:, 0]
                    veh.y_pred = positions[:, 1]
                    veh.pred_cov = covariances
                    
                    # 计算方差和标准差
                    veh.pred_variance = np.diagonal(covariances, axis1=1, axis2=2)
                    veh.pred_std = np.sqrt(veh.pred_variance)
                    
                    # 计算速度和角度（基于位置差分）
                    if len(positions) > 1:
                        dx = np.diff(positions[:, 0])
                        dy = np.diff(positions[:, 1])
                        dt = self.step_interval
                        
                        v_pred = np.sqrt(dx**2 + dy**2) / dt
                        phi_pred = np.arctan2(dy, dx)
                        
                        # 补齐数组长度，确保长度为40
                        veh.v_pred = np.concatenate([[veh.speed], v_pred])[:max_pred_length]
                        veh.phi_pred = np.concatenate([[veh.phi0], phi_pred])[:max_pred_length]
                    else:
                        veh.v_pred = np.array([veh.speed])
                        veh.phi_pred = np.array([veh.phi0])
                    
                    # 设置加速度（简单差分）
                    if len(veh.v_pred) > 1:
                        a_pred = np.diff(veh.v_pred) / dt
                        veh.a_pred = np.concatenate([[veh.a0], a_pred])[:max_pred_length]
                    else:
                        veh.a_pred = np.array([veh.a0])
    
    def estimate_risk(self):
        """估算风险"""
        if not self.vehicles or self.ego is None:
            return (0, 0, 0, 0)
        
        # 首先预测所有车辆的轨迹
        # now = time.time()
        self.predict_all_trajectories()
        # pre = time.time() - now
        # print(f"predict execution time: {pre:.6f} seconds")
        
        # 为所有车辆生成future_position
        for veh in self.vehicles:
            if len(veh.x_pred) > 0:
                get_future_position_shapely(veh, ego_flag=(veh == self.ego))
        
        # 计算ego与其他车辆的风险
        ego_veh = self.ego
        other_vehs = self.obj
        
        if not other_vehs:
            return (0, 0, 0, 0)
        
        for other_veh in other_vehs:
            if len(other_veh.future_position) > 0:
                get_risk_to_obj(ego_veh, other_veh, self.step_interval, self.use_collision_prob_risk)
        
        # 汇总风险结果
        risk_ = [r.risk for r in other_vehs]
        risk_pro_ = [r.risk_pro for r in other_vehs]  # 包含碰撞概率的风险
        collided_ = [r.collided for r in other_vehs]
        rc_ = [r.rc for r in other_vehs]
        risk = np.max(risk_) if risk_ else 0
        risk_pro = np.max(risk_pro_) if risk_pro_ else 0  # 最大概率风险
        collided = True if np.sum(collided_) > 0 else False
        rc = True if np.sum(rc_) > 0 else False
        
        return (risk, collided, rc, risk_, risk_pro)
    
    def reset(self):
        self.vehicles.clear()
        self.ego_id = 0
        self.scenario = None
        self.wale_net_predictor = None
        self.ego_risk_field = None
    
    def set_safety_filter(self, enable_filter: bool):
        self.use_ego_safety_filter = enable_filter
        print(f"Ego safety domain filtering: {'enabled' if enable_filter else 'disabled'}")
    
    def set_risk_calculation_mode(self, use_collision_prob: bool):
        self.use_collision_prob_risk = use_collision_prob
        mode_name = "collision probability based" if use_collision_prob else "traditional distance-time based"
        print(f"Risk calculation mode set to: {mode_name}")


def traj_predition_walenet(veh: Veh_obj, vehicles_manager: Vehicles):
    """使用 WaleNet 预测轨迹（替代原来的 LightGBM 预测）
    
    Parameters
    ----------
    veh : Veh_obj
        车辆对象
    vehicles_manager : Vehicles
        车辆管理器，包含WaleNet预测器
    """
    if vehicles_manager.wale_net_predictor is None:
        print("WaleNet预测器未初始化")
        return
    
    # 通过车辆管理器统一预测所有车辆的轨迹
    vehicles_manager.predict_all_trajectories()


def get_future_position_shapely(veh: Veh_obj, ego_flag=False):
    """get Shapely instance to calculate relative distance

    Parameters
    ----------
    veh : Veh_obj
    ego_flag : bool, optional
        to determine if the veh is ego vehicle, due to the virtual_center are not the same, by default False
    """
    traj_x_true, traj_y_true, traj_heading_true, veh_w, veh_l = \
        veh.x_pred, veh.y_pred, veh.phi_pred, veh.width, veh.length
    assert len(traj_x_true) > 0, 'there is no predicted traj'
    shapely_results = []
    beta = atan2(veh_w / 2, veh_l / 2)  # vehicle center-four point angle
    r = sqrt(pow(veh_w, 2) + pow(veh_l, 2)) / 2  # rotation radius

    x_c1 = traj_x_true + r * np.cos(beta + traj_heading_true)  # top-left
    y_c1 = traj_y_true + r * np.sin(beta + traj_heading_true)
    x_c2 = traj_x_true + r * np.cos(beta - traj_heading_true)  # top-right
    y_c2 = traj_y_true - r * np.sin(beta - traj_heading_true)
    x_c5 = traj_x_true - r * np.cos(beta - traj_heading_true)  # bottom-left
    y_c5 = traj_y_true + r * np.sin(beta - traj_heading_true)
    x_c6 = traj_x_true - r * np.cos(beta + traj_heading_true)  # bottom-right
    y_c6 = traj_y_true - r * np.sin(beta + traj_heading_true)

    for i in range(len(traj_x_true)):
        shapely_results.append(Polygon(((x_c1[i], y_c1[i]),
                                        (x_c2[i], y_c2[i]),
                                        (x_c6[i], y_c6[i]),
                                        (x_c5[i], y_c5[i]))))
        
    if ego_flag:  # if is ego vehicle, get  centers of rear/front bumper
        virtual_center_x = [traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * 1,
                            traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * -1]
        virtual_center_y = [traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * 1,
                            traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * -1]
    else:  # if is surr. vehicle, get the center of rear bumper
        virtual_center_x = traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * -1
        virtual_center_y = traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * -1
    
    veh.update(future_position=shapely_results, virtual_center_x=virtual_center_x, virtual_center_y=virtual_center_y)
    

def calculate_collision_probability(ego: Veh_obj, obj: Veh_obj, time_steps: int):
    """Calculate collision probability using uncertainty integration
    
    Based on the formula from the paper:
    P_collision = 1 - ∏(1 - P_overlap(t)) for t=1 to T
    
    Where P_overlap(t) = ∫∫ N(x; μ_obj,t, Σ_obj,t) dx over R_ego(t) ∩ R_obj(t)
    
    Parameters
    ----------
    ego : Veh_obj
        Ego vehicle object with prediction uncertainties
    obj : Veh_obj  
        Object vehicle with prediction uncertainties
    time_steps : int
        Number of time steps to consider
        
    Returns
    -------
    np.array
        Collision probability for each time step
    """
    from scipy.stats import multivariate_normal
    from scipy.integrate import dblquad
    import warnings
    warnings.filterwarnings('ignore')
    
    collision_probs = []
    
    # Get minimum length to ensure arrays are consistent
    min_length = min(
        len(ego.x_pred) if len(ego.x_pred) > 0 else time_steps,
        len(obj.x_pred) if len(obj.x_pred) > 0 else time_steps,
        len(ego.pred_cov) if len(ego.pred_cov) > 0 else time_steps,
        len(obj.pred_cov) if len(obj.pred_cov) > 0 else time_steps,
        time_steps
    )
    ini_distance = None
    z = RNG.standard_normal((MC_SAMPLES, 2))
    base_z = np.vstack([z, -z])
    ema = None
    alpha = 0.7
    for t in range(min_length):
        try:
            # Get vehicle positions at time t
            ego_pos = np.array([ego.x_pred[t], ego.y_pred[t]]) if len(ego.x_pred) > t else np.array([ego.x0, ego.y0])
            obj_pos = np.array([obj.x_pred[t], obj.y_pred[t]]) if len(obj.x_pred) > t else np.array([obj.x0, obj.y0])
            
            # Get covariance matrices at time t
            ego_cov = ego.pred_cov[t] if len(ego.pred_cov) > t and ego.pred_cov[t].shape == (2, 2) else np.eye(2) * 0.1
            obj_cov = obj.pred_cov[t] if len(obj.pred_cov) > t and obj.pred_cov[t].shape == (2, 2) else np.eye(2) * 0.1
            
            # Ensure covariance matrices are positive definite
            ego_cov = make_positive_definite(ego_cov)
            obj_cov = make_positive_definite(obj_cov)
            
            # Simple approximation: use distance-based overlap probability
            distance = np.linalg.norm(ego_pos - obj_pos)
            
            # Vehicle size consideration
            ego_radius = np.sqrt(ego.length**2 + ego.width**2) / 2
            obj_radius = np.sqrt(obj.length**2 + obj.width**2) / 2
            collision_threshold = ego_radius + obj_radius
            
            if distance < collision_threshold + 80:
                overlap_prob = calculate_overlap_probability(
                    ego_pos, obj_pos, ego_cov, obj_cov, ego_radius, obj_radius, base_z=base_z
                )
            else:
                combined_cov = ego_cov + obj_cov
                combined_std = np.sqrt(np.trace(combined_cov))
                overlap_prob = np.exp(-0.5 * (distance / (combined_std + 1e-6)) ** 2)
                overlap_prob = np.clip(overlap_prob, 0.0, 1.0)

            ego_heading = (
                ego.phi_pred[t] if hasattr(ego, "phi_pred") and len(ego.phi_pred) > t
                else getattr(ego, "phi0", 0.0)
            )
            h_vec   = np.array([np.cos(ego_heading), np.sin(ego_heading)])
            perp    = np.array([-h_vec[1], h_vec[0]])                       
            rel     = obj_pos - ego_pos

            l_distance = abs(np.dot(rel, h_vec))  
            w_distance = abs(np.dot(rel, perp))   

            if ini_distance is None:
                ini_distance = l_distance
            # overlap_prob = np.clip(overlap_prob, 0.001, 1.0)
            overlap_prob *= ( np.exp(-(w_distance / 1.8)))  # (np.exp(-np.log(2.0) * l_distance / 25.0)) *           
            # overlap_prob = np.clip(overlap_prob, 0.001, 1.0)
            # overlap_prob *= np.exp(-(distance / collision_threshold))
            overlap_prob *= np.exp(-(t / 4))
            ema = overlap_prob if ema is None else (alpha * ema + (1.0 - alpha) * overlap_prob)
            overlap_prob = ema
            v_ref = float(ego.v_pred[0]) if len(getattr(ego, 'v_pred', [])) > 0 else float(getattr(ego, 'speed', 0.0))
            v_ref = max(v_ref, 1e-3) 
            # '''attention enhance'''
            # if 25.0 < ini_distance <= 77.0:
            #     segments = np.clip((ini_distance - 25.0) / 25.0, 0.0, 2.0) 
            #     scale_5 = 5.0 ** segments
            # else:
            #     scale_5 = 1.0
            # overlap_prob *= scale_5
            collision_probs.append(overlap_prob)
            
        except Exception as e:
            # Fallback to simple distance-based probability
            distance = np.linalg.norm(ego_pos - obj_pos) if 'ego_pos' in locals() and 'obj_pos' in locals() else 10.0
            collision_threshold = 5.0  # Default threshold
            overlap_prob = max(0.0, 1.0 - distance / collision_threshold)
            collision_probs.append(overlap_prob)
    
    collision_probs = np.clip(collision_probs, 1e-4, 1.0)
    return np.array(collision_probs)

    # # Convert to cumulative collision probability: P_collision = 1 - ∏(1 - P_overlap(t))
    # collision_probs = np.array(collision_probs)
    # cumulative_prob = 1.0 - np.prod(1.0 - collision_probs + 1e-10)  # Add small epsilon to avoid log(0)
    
    # # Return time-series collision probabilities
    # cumulative_probs = []
    # running_prob = 1.0
    # for prob in collision_probs:
    #     running_prob *= (1.0 - prob)
    #     cumulative_probs.append(1.0 - running_prob)
    
    # return np.array(cumulative_probs)


def make_positive_definite(matrix, min_eigenval=1e-6):
    """Ensure a matrix is positive definite by adjusting eigenvalues"""
    try:
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, min_eigenval)
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    except:
        return np.eye(matrix.shape[0]) * min_eigenval


def calculate_overlap_probability(ego_pos, obj_pos, ego_cov, obj_cov, ego_radius, obj_radius):
    """Calculate overlap probability for close vehicles using Gaussian approximation"""
    
    # from scipy.stats import multivariate_normal
    # n_samples = 100 
    # ego_dist = multivariate_normal(mean=ego_pos, cov=ego_cov)
    # obj_dist = multivariate_normal(mean=obj_pos, cov=obj_cov)
    # ego_samples = ego_dist.rvs(size=n_samples)  # shape: (n_samples, 2)
    # obj_samples = obj_dist.rvs(size=n_samples)  # shape: (n_samples, 2)
    
    # if n_samples == 1:
    #     ego_samples = ego_samples.reshape(1, -1)
    #     obj_samples = obj_samples.reshape(1, -1)
    # distances = np.linalg.norm(ego_samples - obj_samples, axis=1)
    
    # collision_threshold = ego_radius + obj_radius
    # collision_count = np.sum(distances < collision_threshold)
    # overlap_prob = collision_count / n_samples
    # overlap_prob = np.clip(overlap_prob, 0.0, 1.0)
    # return overlap_prob

    if base_z is None:
        z = RNG.standard_normal((MC_SAMPLES, 2))
        base_z = np.vstack([z, -z])  # antithetic pairs

    L_e = np.linalg.cholesky(ego_cov + 1e-9 * np.eye(2))
    L_o = np.linalg.cholesky(obj_cov + 1e-9 * np.eye(2))

    ego_samples = ego_pos + base_z @ L_e.T
    obj_samples = obj_pos + base_z @ L_o.T

    distances = np.linalg.norm(ego_samples - obj_samples, axis=1)
    collision_threshold = ego_radius + obj_radius

    overlap_prob = np.mean(distances < collision_threshold)
    return float(np.clip(overlap_prob, 0.0, 1.0))


def get_risk_to_obj(ego: Veh_obj, obj: Veh_obj, step_interval: float = 0.1, use_collision_prob: bool = True): # 应用碰撞可能性 True/False
    """risk assessment for ego vehicle and one surr. veh.

    Parameters
    ----------
    ego : Veh_obj
    obj : Veh_obj
    step_interval : float, optional, by default 0.1
    use_collision_prob : bool, optional, by default True
        If True, use collision probability based risk: risk = damage * collision_prob
        If False, use traditional distance-time based risk: risk = damage * (dis_de_curve * weight_t)
    """
    t_step = int(4. / step_interval)
    dis_t = []
    assert len(obj.future_position) > 0, 'Should get future position first'
    assert len(ego.future_position) > 0, 'Ego should have future position first'
    
    # 确保两个车辆的未来位置数组长度一致
    min_length = min(len(ego.future_position), len(obj.future_position))
    max_steps = min(t_step + 1, min_length)
    
    for i in range(max_steps):  # get the distances in predicted horizon
        try:
            distance = ego.future_position[i].distance(obj.future_position[i])
            dis_t.append(distance)
        except IndexError:
            print(f"Warning: Index {i} out of range. Ego length: {len(ego.future_position)}, Obj length: {len(obj.future_position)}")
            break
    
    if len(dis_t) == 0:
        print("Warning: No distance data calculated, setting default values")
        dis_t = [10.0]  # 默认距离值
    
    dis_t = np.array(dis_t)

    # 确保速度和角度数组长度一致
    min_vel_length = min(len(ego.v_pred), len(obj.v_pred), len(ego.phi_pred), len(obj.phi_pred))
    actual_steps = min(len(dis_t), min_vel_length)
    
    # 截取数组到一致的长度
    ego_v = ego.v_pred[:actual_steps]
    obj_v = obj.v_pred[:actual_steps]
    ego_phi = ego.phi_pred[:actual_steps]
    obj_phi = obj.phi_pred[:actual_steps]
    dis_t = dis_t[:actual_steps]

    vx0, vx1 = ego_v * np.cos(ego_phi), obj_v * np.cos(obj_phi)  # velocity vector for each veh
    vy0, vy1 = ego_v * np.sin(ego_phi), obj_v * np.sin(obj_phi)
    vec_v_x = vx1 - vx0  # relative velocity vector 
    vec_v_y = vy1 - vy0
    
    # ego vehicle use the front and rear points and other vehicle use the rear point
    # 确保 virtual_center 数组长度正确
    ego_center_len = len(ego.virtual_center_x[0]) if isinstance(ego.virtual_center_x, list) and len(ego.virtual_center_x) > 0 else len(ego.virtual_center_x)
    obj_center_len = len(obj.virtual_center_x)
    min_center_length = min(ego_center_len, obj_center_len, actual_steps)
    

    ego_front_x = ego.virtual_center_x[0][:min_center_length]
    ego_front_y = ego.virtual_center_y[0][:min_center_length]
    ego_rear_x = ego.virtual_center_x[1][:min_center_length]
    ego_rear_y = ego.virtual_center_y[1][:min_center_length]
    
    obj_x = obj.virtual_center_x[:min_center_length]
    obj_y = obj.virtual_center_y[:min_center_length]
    
    vec_dir_x_f = ego_front_x - obj_x  # relative position vector
    vec_dir_y_f = ego_front_y - obj_y
    vec_dir_x_r = ego_rear_x - obj_x
    vec_dir_y_r = ego_rear_y - obj_y

    
    modd_f = np.linalg.norm([vec_dir_x_f, vec_dir_y_f], axis=0) + 0.00001  
    modd_r = np.linalg.norm([vec_dir_x_r, vec_dir_y_r], axis=0) + 0.00001
    vec_dir_x_f, vec_dir_y_f = vec_dir_x_f / modd_f, vec_dir_y_f / modd_f  # normed relative distance vector
    vec_dir_x_r, vec_dir_y_r = vec_dir_x_r / modd_r, vec_dir_y_r / modd_r
    
    # now = time.time()
    # 确保速度向量和方向向量长度一致
    min_final_length = min(len(vec_v_x), len(vec_dir_x_f))
    vec_v_x = vec_v_x[:min_final_length]
    vec_v_y = vec_v_y[:min_final_length]
    vec_dir_x_f = vec_dir_x_f[:min_final_length]
    vec_dir_y_f = vec_dir_y_f[:min_final_length]
    vec_dir_x_r = vec_dir_x_r[:min_final_length]
    vec_dir_y_r = vec_dir_y_r[:min_final_length]
    
    delta_v_f = vec_v_x * vec_dir_x_f + vec_v_y * vec_dir_y_f  # inner product
    delta_v_r = vec_v_x * vec_dir_x_r + vec_v_y * vec_dir_y_r
    
    delta_v = np.maximum(delta_v_f, delta_v_r)  # relative speed
    
    abs_v = ego_v[:min_final_length] + obj_v[:min_final_length]  # speed amplitude

    alpha = 0.5  # used to scale the risk
    beta = 0.9
    closing_v = np.maximum(delta_v, 0.1)
    v_ = closing_v * 0.7 + abs_v * 0.3
    damage = (ego.mass * ego.sensitive + obj.mass * obj.sensitive) * np.log1p(v_ * alpha + beta) # 0.5*m*v^2

    # 确保时间数组长度与其他数组一致
    time_steps = len(dis_t)
    time_t = np.linspace(0, 4, time_steps)
    time_de_curve = 0.4 / (time_t + 0.4)
    weight_t = time_de_curve
    dis_t[dis_t < 0] = 0
    dis_de_curve = 0.25 / (dis_t + 0.25)  # spatial attenuation curve
    
    # 确保所有数组长度一致
    min_risk_length = min(len(damage), len(dis_de_curve), len(weight_t))
    damage = damage[:min_risk_length]
    dis_de_curve = dis_de_curve[:min_risk_length]
    weight_t = weight_t[:min_risk_length]
    # dam = time.time() - now
    # print(f"Damage collision execution time: {dam:.6f} seconds")

    # Calculate collision probability using uncertainty first
    # now = time.time()
    collision_prob = calculate_collision_probability(ego, obj, min_risk_length)
    # col = time.time() - now
    # print(f"Calculate collision execution time: {col:.6f} seconds")

    # Choose risk calculation method based on parameter
    if use_collision_prob:
        # Use collision probability based risk calculation
        risk = damage * collision_prob
        risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        risk_pro = np.max(risk) if len(risk) > 0 else 0.0
    else:
        # Use traditional distance-time based risk calculation  
        risk = damage * (dis_de_curve * weight_t)
        risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        risk_pro = np.max(risk) if len(risk) > 0 else 0.0    
    
    if len(risk) > 0 and np.sum(np.where(risk >= 0)[0]) > 0:  # if the estimated damage values exist at least one positive
        risk_tmp = np.max(risk)  # use the max value
        max_risk_step = int(np.where(risk == risk_tmp)[0].min())  # find the index
    else:  # if all the estimated damage are negative, meaning the obj is moving far away from host vehicle
        if len(risk) > 0:
            if use_collision_prob:
                # For collision probability method, use reduced risk for negative cases
                risk = damage * collision_prob * 0.1
                risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
            else:
                # For traditional method, use original fallback calculation
                risk = damage * (1 + 1 - (dis_de_curve * weight_t)) * 0.1
                risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
            risk_tmp = np.max(risk)  # modified, 20220104
            max_risk_step = int(np.where((risk) == risk_tmp)[0].min()) if len(risk) > 0 else 0
        else:
            risk_tmp = 0.0
            max_risk_step = 0
    
    if len(dis_t) > 0 and min(dis_t) <= 0:  # if there exist a collision in predicted horizon
        collision_indices = np.where(dis_t <= 0)[0]
        if len(collision_indices) > 0 and np.min(collision_indices) != 0:  # if no collision occurs at present
            obj.update(collided=True, rc=False)  # predicted collision
        else:
            obj.update(collided=True, rc=True)  # actual collision
    else:
        obj.update(collided=False, rc=False)  # no collision
    
    final_length = min(len(risk), len(damage), len(dis_de_curve), len(weight_t), len(delta_v), len(abs_v), len(dis_t), len(collision_prob))
    
    obj.update(risk=risk_tmp, max_risk_step=max_risk_step, 
               risk_curve=risk[:final_length], 
               damage=damage[:final_length], 
               dis_de_curve=dis_de_curve[:final_length], 
               weight_t=weight_t[:final_length], 
               delta_v=delta_v[:final_length],
               abs_v=abs_v[:final_length], 
               dis_t=dis_t[:final_length],
               collision_prob=collision_prob[:final_length],
               risk_pro=risk_pro)  # risk_pro contains the selected risk calculation result


if __name__ == '__main__':
    # Simple test with safety domain filtering options and risk calculation modes
    from commonroad.common.file_reader import CommonRoadFileReader
    
    scenario_path = "/home/pc/00-wangch/PODAR_v0.0.1-master/Wale-Net/commonroad-scenarios/scenarios/recorded/hand-crafted/ZAM_Tjunction-1_1_T-1.xml"
    scenario, _ = CommonRoadFileReader(scenario_path).open()
    
    vehicles = Vehicles()
    vehicles.load_scenario_vehicles(scenario, time_step=0)
    
    print(f"Loaded {len(vehicles.vehicles)} vehicles")
    print(f"Ego vehicle ID: {vehicles.ego.vehicle_id if vehicles.ego else 'None'}")
    
    # Test with safety domain filtering enabled (default)
    print("\n=== With Safety Domain Filtering (Default) ===")
    filtered_vehicles = vehicles.obj
    print(f"Filtered vehicles: {len(filtered_vehicles)}")
    
    # Test with safety domain filtering disabled
    print("\n=== Without Safety Domain Filtering ===")
    vehicles.set_safety_filter(False)
    all_vehicles = vehicles.obj
    print(f"All vehicles: {len(all_vehicles)}")
    
    # Re-enable filtering
    print("\n=== Re-enable Safety Domain Filtering ===")
    vehicles.set_safety_filter(True)
    filtered_vehicles_again = vehicles.obj
    print(f"Filtered vehicles again: {len(filtered_vehicles_again)}")
    
    # Test risk calculation modes
    print("\n=== Test Risk Calculation Modes ===")
    print("Default: Collision probability based risk")
    
    print("\nSwitching to traditional distance-time based risk:")
    vehicles.set_risk_calculation_mode(False)
    
    print("\nSwitching back to collision probability based risk:")
    vehicles.set_risk_calculation_mode(True)
    
    print(vehicles)
    
