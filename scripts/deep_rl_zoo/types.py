"""Common types"""
import abc

from typing import NamedTuple, Text, Mapping, Iterable, Optional, Any
import numpy as np

Action = int


class TimeStep(NamedTuple):
    """Environment timestep"""

    observation: Optional[np.ndarray]
    reward: Optional[float]
    done: Optional[bool]
    first: Optional[bool]
    info: Optional[
        Mapping[Text, Any]
    ]


class Agent(abc.ABC):
    """Agent interface."""

    agent_name: str
    step_t: int

    @abc.abstractmethod
    def step(self, timestep: TimeStep) -> Action:
        """Selects action given timestep and potentially learns."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Resets the agent's episodic state such as frame stack and action repeat.

        This method should be called at the beginning of every episode.
        """

    @property
    @abc.abstractmethod
    def statistics(self) -> Mapping[Text, float]:
        """Returns current agent statistics as a dictionary."""


class Learner(abc.ABC):
    """Learner interface."""

    agent_name: str
    step_t: int

    @abc.abstractmethod
    def step(self) -> Iterable[Mapping[Text, float]]:
        """Increment learner step, and potentially do a update when called.

        Yields:
            learner statistics if network parameters update occurred, otherwise None.
        """

    @abc.abstractmethod
    def reset(self) -> None:
        """Should be called at the beginning of every iteration."""

    @abc.abstractmethod
    def received_item_from_queue(self, item: Any) -> None:
        """Received item send by actors through multiprocessing queue."""

    @property
    @abc.abstractmethod
    def statistics(self) -> Mapping[Text, float]:
        """Returns current agent statistics as a dictionary."""
