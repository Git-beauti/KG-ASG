from control_algo.cruise_controller import CruiseController
from control_algo.expert_controller import ExpertController
from control_algo.idm_controller import IDMController


CONTROLLER_FACTORIES = {
    "expert": lambda seed=0: ExpertController(seed=seed),
    "idm": lambda seed=0: IDMController(seed=seed),
    "cruise": lambda seed=0: CruiseController(seed=seed),
}


def available_controller_names():
    return tuple(CONTROLLER_FACTORIES.keys())


def build_ego_controller(name, seed=0):
    if name not in CONTROLLER_FACTORIES:
        raise ValueError(f"Unsupported ego controller: {name}")
    return CONTROLLER_FACTORIES[name](seed=seed)
