import numpy as np


class BaseEgoController:
    name = "base"

    def __init__(self, seed=0):
        self.seed = int(seed)
        self.env = None

    def reset(self, env, initial_observation=None):
        self.env = env

    def act(self, env=None, observation=None):
        raise NotImplementedError

    @staticmethod
    def clip_action(action):
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
