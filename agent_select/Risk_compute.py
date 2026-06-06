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
import time
import sys
import os


# ---- Stochastic controls for smoothness ----
RNG_SEED = 2025
RNG = np.random.default_rng(RNG_SEED)

MC_SAMPLES = 500

@dataclass
class Veh_obj:
    """Basic class of a object risk will be assessed and saved to each instance of this class"""

    # ===== basic information =====
    type: str = 'car'         # vehicle type, determine shapes and sensitive
    x0: float = 0.            # position X, unit: m
    y0: float = 0.            # position Y, unit: m
    speed: float = 0.         # speed, unit: m/s
    phi0: float = 0.          # heading angle, to right is zero. unit: rad
    a0: float = 0.            # acceleration, unit: m/s^2
    phi_a0: float = 0.        # yaw rate, nuit: rad/s
    mass: float = -1.         # mass, unit: ton
    sensitive: float = -1.    # how vulnerable the obj is
    length: float = -1.       # shape L
    width: float = -1.        # shape W
    max_dece: float = 7.5     # maximum deceleration values, unit: m/s^2

    # ===== intermediate variables from trajectory prediction =====
    x_pred: np.ndarray = field(default_factory=lambda: np.empty(0))    # predicted position X
    y_pred: np.ndarray = field(default_factory=lambda: np.empty(0))    # predicted position Y
    v_pred: np.ndarray = field(default_factory=lambda: np.empty(0))    # predicted speed
    phi_pred: np.ndarray = field(default_factory=lambda: np.empty(0))  # predicted heading angle

    # ---- Uncertainty (new) ----
    pred_cov: np.ndarray = field(default_factory=lambda: np.empty(0))       # (n_steps, 2, 2)
    pred_variance: np.ndarray = field(default_factory=lambda: np.empty(0))  # (n_steps, 2)
    pred_std: np.ndarray = field(default_factory=lambda: np.empty(0))       # (n_steps, 2)

    # surrogate point: for surr. veh., it is the center of rear bumper; for ego veh., it is the centers of rear/front bumper
    virtual_center_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    virtual_center_y: np.ndarray = field(default_factory=lambda: np.empty(0))

    # ===== results of risk assessment =====
    risk: float = 0.                # final determined risk values, scalar
    risk_pro: float = 0.            # risk combined with collision probability (max over horizon)
    collided: bool = False          # if will be a collision in predicted horizon
    rc: bool = False                # if a collision occurs at current (real collision)
    collision_prob: np.ndarray = field(default_factory=lambda: np.empty(0))  # time-series collision probability

    # ===== intermediate variables from risk assessment =====
    future_position: List[Polygon] = field(default_factory=list)  # list of Shapely Polygon obj.
    risk_curve: np.ndarray = field(default_factory=lambda: np.empty(0))     # predicted risk values in predicted horizon
    dis_t: np.ndarray = field(default_factory=lambda: np.empty(0))          # distance between ego and surr. veh. in predicted horizon
    damage: np.ndarray = field(default_factory=lambda: np.empty(0))         # predicted collision damage in predicted horizon
    dis_de_curve: np.ndarray = field(default_factory=lambda: np.empty(0))   # spatial attenuation curve in predicted horizon
    weight_t: np.ndarray = field(default_factory=lambda: np.empty(0))       # temporal attenuation curve in predicted horizon
    delta_v: np.ndarray = field(default_factory=lambda: np.empty(0))        # speed differences in predicted horizon
    abs_v: np.ndarray = field(default_factory=lambda: np.empty(0))          # speed amplitude of the two vehicle in predicted horizon
    attention: float = 1                         # useless
    max_risk_step: int = None                    # the index of maximum risk value in risk_curve

    # used for render: draw a rectangle to represent a vehicle (use matplotlib)
    rect_x: float = None                          # left-bottom point X
    rect_y: float = None                          # left-bottom point Y
    rect_phi: float = None                        # degree

    def __post_init__(self):
        """set default parameters """
        assert self.type in ['car', 'tru', 'bic', 'ped'], "vehicle type should be one of {'car', 'tru', 'bic', 'ped'}"
        if self.type == 'car':
            if self.mass == -1.: self.mass = 1.8
            if self.sensitive == -1.: self.sensitive = 1
            if self.length == -1.: self.length = 4.5
            if self.width == -1.: self.width = 1.8
        elif self.type == 'tru':
            if self.mass == -1.: self.mass = 4.5
            if self.sensitive == -1.: self.sensitive = 1
            if self.length == -1.: self.length = 6
            if self.width == -1.: self.width = 1.9
        elif self.type == 'bic':
            if self.mass == -1.: self.mass = 0.09
            if self.sensitive == -1.: self.sensitive = 50
            if self.length == -1.: self.length = 1.65
            if self.width == -1.: self.width = 0.7
        elif self.type == 'ped':
            if self.mass == -1.: self.mass = 0.07
            if self.sensitive == -1.: self.sensitive = 50
            if self.length == -1.: self.length = 0.6
            if self.width == -1.: self.width = 0.6

    def update(self, **kwargs):
        """update related parameters during calculation """
        for key, val in kwargs.items():
            assert key in vars(self), '{} is not a class attr'.format(key)
            exec("self.{0}=val".format(key), {'self': self, 'val': val})

    def init_rect(self):
        '''计算绘图用初始位置矩形参数'''
        veh_beta = atan2(self.width / 2, self.length / 2)
        veh_r = np.sqrt(self.width ** 2 + self.length ** 2) / 2
        self.rect_x = self.x0 - veh_r * cos(self.phi0 + veh_beta)
        self.rect_y = self.y0 - veh_r * sin(self.phi0 + veh_beta)
        self.rect_phi = self.phi0 / pi * 180.


@dataclass
class Vehicles:
    """used to deal risk assessment for ego vehicle """
    ego: Veh_obj = field(default_factory=Veh_obj)
    obj: List[Veh_obj] = field(default_factory=list)
    step_interval: float = 0.1

    def set_ego(self, type, **kwargs):
        """set ego vehicle information """
        _o = Veh_obj(type=type)
        for key, val in kwargs.items():
            assert key in vars(_o), '{} is not a class attr'.format(key)
            exec("_o.{0}={1}".format(key, val))
        traj_predition(_o, step_interval=self.step_interval)
        get_future_position_shapely(_o, ego_flag=True)
        _o.init_rect()
        self.ego = _o

    def add_obj(self, type, **kwargs):
        """add surr. vehicle """
        _o = Veh_obj(type=type)
        for key, val in kwargs.items():
            assert key in vars(_o), '{0} is not a class attr'.format(key)
            exec("_o.{0}={1}".format(key, val))
        traj_predition(_o, step_interval=self.step_interval)
        get_future_position_shapely(_o)
        assert self.ego.type is not None, 'Please add a ego vehicle first'
        # 默认使用碰撞概率法
        get_risk_to_obj(self.ego, _o, step_interval=self.step_interval, use_collision_prob=True)
        _o.init_rect()
        self.obj.append(_o)

    def update_obj(self, objID, **kwargs):
        """update surr. vehicle """
        _o = self.obj[objID]
        for key, val in kwargs.items():
            assert key in vars(_o), '{0} is not a class attr'.format(key)
            exec("_o.{0}={1}".format(key, val))
        traj_predition(_o, step_interval=self.step_interval)
        get_future_position_shapely(_o)
        assert self.ego.type is not None, 'Please add a ego vehicle first'
        get_risk_to_obj(self.ego, _o, step_interval=self.step_interval, use_collision_prob=True)

    def reset(self):
        self.ego: Veh_obj = field(default_factory=Veh_obj)
        self.obj.clear()

    def estimate_risk(self) -> Tuple[float, bool, bool]:
        """run the risk evaluation
        Returns
        -------
        Tuple[risk, if_pred_colli, if_true_colli]
        """
        if len(self.obj) == 0:
            return (0, 0, 0)  # no surrounding vehicle
        risk_ = [r.risk for r in self.obj]
        collided_ = [r.collided for r in self.obj]
        rc_ = [r.rc for r in self.obj]
        risk = np.max(risk_) if len(risk_) > 0 else 0.0
        collided = True if np.sum(collided_) > 0 else False
        rc = True if np.sum(rc_) > 0 else False
        return (risk, collided, rc)

    def get_risk_in_stru(self):
        _ = []
        for ov in self.obj:
            _.append([
                self.ego.speed, sqrt(ov.x0 ** 2 + ov.y0 ** 2), ov.type,
                ov.phi0, ov.phi0 / pi * 180, ov.x0, ov.y0, ov.speed, ov.speed * 3.6,
                ov.risk, ov.risk_curve, ov.collided, ov.rc
            ])
        # columns=['ego_speed', 'r', 'type', 'phi', 'phi_de', 'x', 'y', 'ov_speed', 'ov_speed_km', 'risk', 'risk_curve', 'collided', 'rc']
        return _


def traj_predition(veh: Veh_obj, step_interval=0.1):
    """predict the future position and heading angle of an object
    prediciton horzion is 4 second
    """
    x, y, v, phi, a, a_v = veh.x0, veh.y0, veh.speed, veh.phi0, veh.a0, veh.phi_a0
    t_pre = np.linspace(0, 4, int(4 / step_interval + 1))
    v_pre = v + a * t_pre  # predict speed
    v_pre[v_pre < 0] = 0   # do not accept reversing when acceleration is negative
    phi_pre = phi + a_v * t_pre  # predict heading angle
    if len(phi_pre[np.where(v_pre == 0)]) != 0:  # fix heading angle when vehicle is stop
        phi_pre[np.where(v_pre == 0)] = phi_pre[np.min(np.where(v_pre == 0)) - 1]
    x_pre, y_pre = [x], [y]  # initial prediction xy
    for i in range(int(4 / step_interval)):
        x_pre.append(x_pre[i] + (v_pre[i] * step_interval + 0.5 * a * step_interval ** 2) * cos(phi_pre[i]))
        y_pre.append(y_pre[i] + (v_pre[i] * step_interval + 0.5 * a * step_interval ** 2) * sin(phi_pre[i]))
    veh.update(x_pred=np.array(x_pre), y_pred=np.array(y_pre), v_pred=v_pre, phi_pred=phi_pre)


    if veh.pred_cov.size == 0:
        n = len(veh.x_pred)
        if n > 0:
            # —— 可调参数（比你之前更“保守/更大”）——
            kL_base   = 0.30   # 长向基线(×车长)  ↑
            kW_base   = 0.35   # 横向基线(×车宽)  ↑
            kV_long   = 0.06   # 速度→长向std
            kV_lat    = 0.03   # 速度→横向std
            kT_long   = 0.30   # 时间扩散→长向std ↑
            kT_lat    = 0.30   # 时间扩散→横向std ↑
            kappa_lat = 0.60   # 曲率→横向std
            kS_long   = 0.020  # 累计行驶距离→长向std (m std / m 路程) ★关键
            kS_lat    = 0.010  # 累计行驶距离→横向std
            # 尺寸相关的最小std下限（避免过小导致概率骤降）
            min_long_frac = 0.20   # ≥ 0.2×车长
            min_lat_frac  = 0.20   # ≥ 0.2×车宽
            eps = 1e-6

            t_pre  = np.linspace(0, 4, n)
            v_pre  = veh.v_pred[:n]
            phi_pre= veh.phi_pred[:n]

            # 累计行驶距离（沿轨迹长度）：用于让远处步的协方差更大
            dx = np.diff(veh.x_pred[:n], prepend=veh.x_pred[0])
            dy = np.diff(veh.y_pred[:n], prepend=veh.y_pred[0])
            s_cum = np.cumsum(np.hypot(dx, dy))  # 每个步的累计路程

            # 近似曲率 κ = yaw_rate / speed（低速保护）
            yaw_rate = veh.phi_a0
            kappa = np.abs(yaw_rate) / np.maximum(v_pre, 0.1)

            covs = np.zeros((n, 2, 2))
            for i in range(n):
                # —— 轨迹坐标系(切向/法向)下的 std 组成：车身尺寸基线 + 速度 + 时间 + 曲率 + 路程膨胀 —— 
                sigma_long = (
                    kL_base * veh.length
                    + kV_long * v_pre[i]
                    + kT_long * np.sqrt(t_pre[i] + eps)
                    + kS_long * s_cum[i]            # ★ 路程越大，长向不确定性越大
                )
                sigma_lat = (
                    kW_base * veh.width
                    + kV_lat  * v_pre[i]
                    + kT_lat  * np.sqrt(t_pre[i] + eps)
                    + kappa_lat * kappa[i]
                    + kS_lat  * s_cum[i]            # 横向也随路程适度膨胀
                )

                # 尺寸相关的下限（比固定0.05更稳）：避免std太小
                sigma_long = max(sigma_long, min_long_frac * veh.length)
                sigma_lat  = max(sigma_lat,  min_lat_frac  * veh.width)

                Sigma_body = np.array([[sigma_long**2, 0.0],
                                       [0.0,           sigma_lat**2]])

                # 旋转回世界坐标
                c, s = np.cos(phi_pre[i]), np.sin(phi_pre[i])
                R = np.array([[c, -s],
                              [s,  c]])
                covs[i] = R @ Sigma_body @ R.T

            veh.pred_cov = covs
            veh.pred_variance = np.diagonal(veh.pred_cov, axis1=1, axis2=2)
            veh.pred_std = np.sqrt(veh.pred_variance)


    # if veh.pred_cov.size == 0:
    #     # 生成一个较小的不确定性，防止后续概率计算退化
    #     n = len(veh.x_pred)
    #     if n > 0:
    #         cov = np.array([[0.1, 0.0], [0.0, 0.1]])
    #         veh.pred_cov = np.repeat(cov[None, :, :], n, axis=0)
    #         veh.pred_variance = np.diagonal(veh.pred_cov, axis1=1, axis2=2)
    #         veh.pred_std = np.sqrt(veh.pred_variance)


def get_future_position_shapely(veh: Veh_obj, ego_flag=False):
    """get Shapely instance to calculate relative distance"""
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
        shapely_results.append(Polygon(((x_c1[i], y_c1[i]), (x_c2[i], y_c2[i]), (x_c6[i], y_c6[i]), (x_c5[i], y_c5[i]))))

    if ego_flag:
        # if is ego vehicle, get centers of rear/front bumper
        virtual_center_x = [
            traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * 1,
            traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * -1
        ]
        virtual_center_y = [
            traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * 1,
            traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * -1
        ]
    else:
        # if is surr. vehicle, get the center of rear bumper
        virtual_center_x = traj_x_true + veh_l / 2 * np.cos(traj_heading_true) * -1
        virtual_center_y = traj_y_true + veh_l / 2 * np.sin(traj_heading_true) * -1

    veh.update(future_position=shapely_results, virtual_center_x=virtual_center_x, virtual_center_y=virtual_center_y)


# =========================
# New helpers for probability
# =========================
def make_positive_definite(matrix, min_eigenval=1e-6):
    """Ensure a matrix is positive definite by adjusting eigenvalues"""
    try:
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, min_eigenval)
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    except Exception:
        return np.eye(matrix.shape[0]) * min_eigenval


def calculate_overlap_probability(ego_pos, obj_pos, ego_cov, obj_cov, ego_radius, obj_radius, base_z=None):
    """Calculate overlap probability for close vehicles using Gaussian approximation"""
    # from scipy.stats import multivariate_normal
    # n_samples = 1000
    # ego_dist = multivariate_normal(mean=ego_pos, cov=ego_cov)
    # obj_dist = multivariate_normal(mean=obj_pos, cov=obj_cov)

    # ego_samples = ego_dist.rvs(size=n_samples)
    # obj_samples = obj_dist.rvs(size=n_samples)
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


def calculate_collision_probability(ego: Veh_obj, obj: Veh_obj, time_steps: int):
    """Time-series collision probability with uncertainty"""
    import warnings
    warnings.filterwarnings('ignore')

    collision_probs = []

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
            ego_pos = np.array([ego.x_pred[t], ego.y_pred[t]]) if len(ego.x_pred) > t else np.array([ego.x0, ego.y0])
            obj_pos = np.array([obj.x_pred[t], obj.y_pred[t]]) if len(obj.x_pred) > t else np.array([obj.x0, obj.y0])

            ego_cov = ego.pred_cov[t] if len(ego.pred_cov) > t and getattr(ego.pred_cov[t], 'shape', (0, 0)) == (2, 2) else np.eye(2) * 0.1
            obj_cov = obj.pred_cov[t] if len(obj.pred_cov) > t and getattr(obj.pred_cov[t], 'shape', (0, 0)) == (2, 2) else np.eye(2) * 0.1

            ego_cov = make_positive_definite(ego_cov)
            obj_cov = make_positive_definite(obj_cov)

            distance = np.linalg.norm(ego_pos - obj_pos)
            ego_radius = np.sqrt(ego.length ** 2 + ego.width ** 2) / 2
            obj_radius = np.sqrt(obj.length ** 2 + obj.width ** 2) / 2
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

            overlap_prob *= ( np.exp(-(w_distance / 5)))  # (np.exp(-np.log(2.0) * l_distance / 25.0)) *           

            overlap_prob *= np.exp(-(t / 4))
            ema = overlap_prob if ema is None else (alpha * ema + (1.0 - alpha) * overlap_prob)
            overlap_prob = ema
            v_ref = float(ego.v_pred[0]) if len(getattr(ego, 'v_pred', [])) > 0 else float(getattr(ego, 'speed', 0.0))
            v_ref = max(v_ref, 1e-3) 
            '''attention enhance'''
            if 25.0 < ini_distance <= 77.0:
                segments = np.clip((ini_distance - 25.0) / 25.0, 0.0, 2.0) 
                scale_5 = 5.0 ** segments
            else:
                scale_5 = 1.0
            overlap_prob *= scale_5
            collision_probs.append(overlap_prob)
        except Exception:
            # fallback: simple distance-based probability
            distance = np.linalg.norm(ego_pos - obj_pos) if 'ego_pos' in locals() and 'obj_pos' in locals() else 10.0
            collision_threshold = 5.0
            overlap_prob = max(0.0, 1.0 - distance / collision_threshold)
            collision_probs.append(overlap_prob)

    collision_probs = np.clip(collision_probs, 1e-4, 1.0)
    return np.array(collision_probs)

    # # Convert to cumulative probability over time
    # collision_probs = np.array(collision_probs)
    # running_prob = 1.0
    # cumulative_probs = []
    # for prob in collision_probs:
    #     running_prob *= (1.0 - prob)
    #     cumulative_probs.append(1.0 - running_prob)
    # return np.array(cumulative_probs)


# =========================
# UPDATED risk function
# =========================
def get_risk_to_obj(ego: Veh_obj, obj: Veh_obj, step_interval: float = 0.1, use_collision_prob: bool = True):
    """risk assessment for ego vehicle and one surr. veh.

    If use_collision_prob is True:
        risk = damage * collision_prob
    Else:
        risk = damage * (dis_de_curve * weight_t)
    """
    t_step = int(4. / step_interval)
    dis_t = []

    assert len(obj.future_position) > 0, 'Should get future position first'
    assert len(ego.future_position) > 0, 'Ego should have future position first'

    # ---- ensure same horizon length for future_position ----
    min_length = min(len(ego.future_position), len(obj.future_position))
    max_steps = min(t_step + 1, min_length)
    for i in range(max_steps):
        try:
            distance = ego.future_position[i].distance(obj.future_position[i])
            dis_t.append(distance)
        except IndexError:
            break

    if len(dis_t) == 0:
        # fallback
        dis_t = [10.0]
    dis_t = np.array(dis_t)

    # ---- ensure speed/heading arrays lengths ----
    min_vel_length = min(len(ego.v_pred), len(obj.v_pred), len(ego.phi_pred), len(obj.phi_pred))
    actual_steps = min(len(dis_t), min_vel_length)

    ego_v = ego.v_pred[:actual_steps]
    obj_v = obj.v_pred[:actual_steps]
    ego_phi = ego.phi_pred[:actual_steps]
    obj_phi = obj.phi_pred[:actual_steps]
    dis_t = dis_t[:actual_steps]

    # ---- relative velocity vectors ----
    vx0, vx1 = ego_v * np.cos(ego_phi), obj_v * np.cos(obj_phi)
    vy0, vy1 = ego_v * np.sin(ego_phi), obj_v * np.sin(obj_phi)
    vec_v_x = vx1 - vx0
    vec_v_y = vy1 - vy0

    # ---- virtual center vectors (front & rear for ego; rear for obj) ----
    ego_center_len = len(ego.virtual_center_x[0]) if isinstance(ego.virtual_center_x, list) and len(ego.virtual_center_x) > 0 else len(ego.virtual_center_x)
    obj_center_len = len(obj.virtual_center_x)
    min_center_length = min(ego_center_len, obj_center_len, actual_steps)

    ego_front_x = ego.virtual_center_x[0][:min_center_length]
    ego_front_y = ego.virtual_center_y[0][:min_center_length]
    ego_rear_x = ego.virtual_center_x[1][:min_center_length]
    ego_rear_y = ego.virtual_center_y[1][:min_center_length]
    obj_x = obj.virtual_center_x[:min_center_length]
    obj_y = obj.virtual_center_y[:min_center_length]

    vec_dir_x_f = ego_front_x - obj_x
    vec_dir_y_f = ego_front_y - obj_y
    vec_dir_x_r = ego_rear_x - obj_x
    vec_dir_y_r = ego_rear_y - obj_y

    modd_f = np.linalg.norm([vec_dir_x_f, vec_dir_y_f], axis=0) + 1e-5
    modd_r = np.linalg.norm([vec_dir_x_r, vec_dir_y_r], axis=0) + 1e-5
    vec_dir_x_f, vec_dir_y_f = vec_dir_x_f / modd_f, vec_dir_y_f / modd_f
    vec_dir_x_r, vec_dir_y_r = vec_dir_x_r / modd_r, vec_dir_y_r / modd_r

    # keep same length with velocity vectors
    min_final_length = min(len(vec_v_x), len(vec_dir_x_f))
    vec_v_x = vec_v_x[:min_final_length]
    vec_v_y = vec_v_y[:min_final_length]
    vec_dir_x_f = vec_dir_x_f[:min_final_length]
    vec_dir_y_f = vec_dir_y_f[:min_final_length]
    vec_dir_x_r = vec_dir_x_r[:min_final_length]
    vec_dir_y_r = vec_dir_y_r[:min_final_length]

    delta_v_f = vec_v_x * vec_dir_x_f + vec_v_y * vec_dir_y_f
    delta_v_r = vec_v_x * vec_dir_x_r + vec_v_y * vec_dir_y_r
    delta_v = np.maximum(delta_v_f, delta_v_r)
    abs_v = ego_v[:min_final_length] + obj_v[:min_final_length]

    # ---- damage model (aligned to the upper code) ----
    alpha = 0.5  # used to scale the risk
    beta = 0.9
    closing_v = np.maximum(delta_v, 0.1)
    v_ = closing_v * 0.7 + abs_v * 0.3
    damage = (ego.mass * ego.sensitive + obj.mass * obj.sensitive) * np.log1p(v_ * v_ * alpha + beta)

    # ---- time & distance attenuation ----
    time_steps = len(damage)
    time_t = np.linspace(0, 4, time_steps) if time_steps > 0 else np.array([])
    time_de_curve = 0.4 / (time_t + 0.4) if time_steps > 0 else np.array([])
    weight_t = time_de_curve

    dis_t = dis_t[:time_steps]
    dis_t[dis_t < 0] = 0
    dis_de_curve = 0.25 / (dis_t + 0.25) if time_steps > 0 else np.array([])

    # ---- collision probability (time-series) ----
    collision_prob = calculate_collision_probability(ego, obj, time_steps) if time_steps > 0 else np.array([])

    # ---- choose risk formulation ----
    if use_collision_prob:
        risk = damage * collision_prob
        risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        risk_pro = np.max(risk) if len(risk) > 0 else 0.0
    else:
        risk = damage * (dis_de_curve * weight_t)
        risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        risk_pro = np.max(risk) if len(risk) > 0 else 0.0

    # ---- fallback when all negative or empty ----
    if len(risk) > 0 and np.sum(np.where(risk >= 0)[0]) > 0:
        risk_tmp = np.max(risk)
        max_risk_step = int(np.where(risk == risk_tmp)[0].min())
    elif len(risk) > 0:
        if use_collision_prob:
            risk = damage * collision_prob * 0.1
            risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        else:
            risk = damage * (1 + 1 - (dis_de_curve * weight_t)) * 0.1
            risk[1:-1] = 0.25 * risk[:-2] + 0.5 * risk[1:-1] + 0.25 * risk[2:]
        risk_tmp = np.max(risk)
        max_risk_step = int(np.where(risk == risk_tmp)[0].min())
    else:
        risk_tmp = 0.0
        max_risk_step = 0

    # ---- collision flags ----
    if len(dis_t) > 0 and np.min(dis_t) <= 0:
        collision_indices = np.where(dis_t <= 0)[0]
        if len(collision_indices) > 0 and np.min(collision_indices) != 0:
            obj.update(collided=True, rc=False)  # predicted collision
        else:
            obj.update(collided=True, rc=True)   # actual collision
    else:
        obj.update(collided=False, rc=False)

    # ---- trim all to same final length for storage ----
    final_length = min(
        len(risk), len(damage), len(dis_de_curve), len(weight_t),
        len(delta_v), len(abs_v), len(dis_t), len(collision_prob)
    ) if len(risk) > 0 else 0

    obj.update(
        risk=risk_tmp,
        risk_pro=risk_pro,
        max_risk_step=max_risk_step,
        risk_curve=risk[:final_length] if final_length > 0 else np.ndarray(0,),
        damage=damage[:final_length] if final_length > 0 else np.ndarray(0,),
        dis_de_curve=dis_de_curve[:final_length] if final_length > 0 else np.ndarray(0,),
        weight_t=weight_t[:final_length] if final_length > 0 else np.ndarray(0,),
        delta_v=delta_v[:final_length] if final_length > 0 else np.ndarray(0,),
        abs_v=abs_v[:final_length] if final_length > 0 else np.ndarray(0,),
        dis_t=dis_t[:final_length] if final_length > 0 else np.ndarray(0,),
        collision_prob=collision_prob[:final_length] if final_length > 0 else np.ndarray(0,)
    )


if __name__ == '__main__':
    vehicles = Vehicles()
    vehicles.reset()
    print(vehicles)
