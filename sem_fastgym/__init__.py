"""SEM-FASTGym (Focus and Astigmation Gym): offline SEM digital twin and RL environment."""

from sem_fastgym.actions import Action, ActionSet, get_action_set
from sem_fastgym.benchmark import evaluate_controller
from sem_fastgym.env import PlainTrajectoryWrapper, SEMGridEnv
from sem_fastgym.gym_env import SEMFastGym, register_gym_env
from sem_fastgym.simulator import EpisodeDone, EpisodeResult, SEMSimulator

__version__ = "1.0.0"

register_gym_env()

__all__ = [
    "__version__",
    "SEMSimulator",
    "SEMFastGym",
    "EpisodeDone",
    "EpisodeResult",
    "evaluate_controller",
    "SEMGridEnv",
    "PlainTrajectoryWrapper",
    "Action",
    "ActionSet",
    "get_action_set",
]
