from metadrive.examples import expert

from control_algo.base_controller import BaseEgoController


class ExpertController(BaseEgoController):
    name = "expert"

    def __init__(self, seed=0, deterministic=True):
        super().__init__(seed=seed)
        self.deterministic = deterministic

    def act(self, env=None, observation=None):
        active_env = env or self.env
        action = expert(active_env.vehicle, deterministic=self.deterministic)
        return self.clip_action(action)
