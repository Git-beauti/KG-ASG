import numpy as np

from metadrive.utils.math import wrap_to_pi

from control_algo.base_controller import BaseEgoController


class CruiseController(BaseEgoController):
    name = "cruise"

    def __init__(
        self,
        seed=0,
        target_speed_kmh=35.0,
        heading_gain=1.0,
        stanley_gain=0.75,
        speed_gain=0.8,
        lookahead_time=0.6,
        min_lookahead_m=4.0,
        max_lookahead_m=12.0,
        speed_softening=1.0,
    ):
        super().__init__(seed=seed)
        self.target_speed_kmh = float(target_speed_kmh)
        self.heading_gain = float(heading_gain)
        self.stanley_gain = float(stanley_gain)
        self.speed_gain = float(speed_gain)
        self.lookahead_time = float(lookahead_time)
        self.min_lookahead_m = float(min_lookahead_m)
        self.max_lookahead_m = float(max_lookahead_m)
        self.speed_softening = float(speed_softening)

    def _resolve_target_lane(self, vehicle):
        navigation = getattr(vehicle, "navigation", None)
        ref_lanes = list(getattr(navigation, "current_ref_lanes", []) or [])
        if vehicle.lane in ref_lanes:
            return vehicle.lane
        if ref_lanes:
            return min(ref_lanes, key=lambda lane: abs(lane.local_coordinates(vehicle.position)[1]))
        return getattr(vehicle, "lane", None)

    def act(self, env=None, observation=None):
        active_env = env or self.env
        vehicle = active_env.vehicle
        target_lane = self._resolve_target_lane(vehicle)
        if target_lane is None:
            return self.clip_action([0.0, 0.2])

        longitudinal, lateral = target_lane.local_coordinates(vehicle.position)
        speed_m_s = float(np.linalg.norm(vehicle.velocity))
        lookahead_m = np.clip(speed_m_s * self.lookahead_time, self.min_lookahead_m, self.max_lookahead_m)
        lookahead_long = min(longitudinal + lookahead_m, target_lane.length)
        target_heading = target_lane.heading_theta_at(lookahead_long)
        heading_error = wrap_to_pi(target_heading - vehicle.heading_theta)

        # Standard Stanley lateral control: heading correction plus
        # a speed-normalized cross-track term.
        cross_track_term = np.arctan2(-self.stanley_gain * lateral, speed_m_s + self.speed_softening)
        steering = self.heading_gain * heading_error + cross_track_term

        speed_error = self.target_speed_kmh - float(vehicle.speed_km_h)
        throttle = self.speed_gain * speed_error / max(self.target_speed_kmh, 1.0)

        # Slow down during large heading/cross-track deviations to avoid
        # aggressive steering with unrealistic speed.
        if abs(lateral) > 2.5 or abs(heading_error) > 0.35:
            throttle = min(throttle, 0.2)
        return self.clip_action([steering, throttle])
