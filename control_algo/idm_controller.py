from metadrive.policy.idm_policy import IDMPolicy

from control_algo.base_controller import BaseEgoController
from control_algo.cruise_controller import CruiseController


class IDMController(BaseEgoController):
    name = "idm"

    def __init__(self, seed=0):
        super().__init__(seed=seed)
        self.policy = None
        self.fallback_controller = CruiseController(seed=seed, target_speed_kmh=30.0)
        self.fallback_count = 0

    def reset(self, env, initial_observation=None):
        super().reset(env, initial_observation=initial_observation)
        self.policy = IDMPolicy(env.vehicle, random_seed=self.seed)
        self.fallback_controller.reset(env, initial_observation=initial_observation)
        self.fallback_count = 0

    def act(self, env=None, observation=None):
        if self.policy is None:
            raise RuntimeError("IDMController.reset() must be called before act().")
        try:
            action = self.policy.act()
        except Exception:
            self.fallback_count += 1
            action = self.fallback_controller.act(env or self.env, observation=observation)
        return self.clip_action(action)
