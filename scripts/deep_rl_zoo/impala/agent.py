"""IMPALA agent class.

From the paper "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures"
https://arxiv.org/abs/1802.01561.


Code based on a combination of the following sources:
https://github.com/deepmind/scalable_agent
https://github.com/facebookresearch/torchbeast
"""
from typing import Iterable, Mapping, Optional, Tuple, NamedTuple, Text
import multiprocessing
import numpy as np
import torch
from torch import nn

from deep_rl_zoo import vtrace
from deep_rl_zoo import base
from deep_rl_zoo import distributions
from deep_rl_zoo.networks.policy import ImpalaActorCriticNetworkInputs
import deep_rl_zoo.replay as replay_lib
import deep_rl_zoo.types as types_lib
import deep_rl_zoo.policy_gradient as rl

torch.autograd.set_detect_anomaly(True)

HiddenState = Tuple[torch.Tensor, torch.Tensor]


class ImpalaTransition(NamedTuple):
    """
    s_t, r_t, done are the tuple from env.step().

    a_t, logits_t are from actor.act(), with input s_t.

    last_action is the last agent the agent took, before in s_t.
    """

    s_t: Optional[np.ndarray]
    r_t: Optional[float]
    done: Optional[bool]
    a_t: Optional[int]
    logits_t: Optional[np.ndarray]
    last_action: Optional[int]
    init_h: Optional[np.ndarray]
    init_c: Optional[np.ndarray]


TransitionStructure = ImpalaTransition(
    s_t=None,
    r_t=None,
    done=None,
    a_t=None,
    logits_t=None,
    last_action=None,
    init_h=None,
    init_c=None,
)


class Actor(types_lib.Agent):
    """IMPALA actor"""

    def __init__(
        self,
        rank: int,
        unroll_length: int,
        data_queue: multiprocessing.Queue,
        policy_network: torch.nn.Module,
        device: torch.device,
        shared_params: dict,
    ) -> None:
        """
        Args:
            rank: the rank for the actor.
            unroll_length: how many agent time step to unroll.
            data_queue: a multiprocessing.Queue to send collected transitions to learner process.
            policy_network: the policy network for worker to make action choice.
            device: PyTorch runtime device.
            shared_params: a shared dict, so we can later update the parameters for actors.
        """
        if not 1 <= unroll_length:
            raise ValueError(f'Expect unroll_length to be integer greater than or equal to 1, got {unroll_length}')

        self.rank = rank
        self.agent_name = f'IMPALA-actor{rank}'

        self._policy_network = policy_network.to(device=device)

        for p in self._policy_network.parameters():
            p.requires_grad = False

        self._device = device

        self._shared_params = shared_params

        self._queue = data_queue

        self._unroll = replay_lib.Unroll(
            unroll_length=unroll_length,
            overlap=1,
            structure=TransitionStructure,
            cross_episode=True,
        )

        self._last_action = None
        self._lstm_state = None

        self._step_t = -1

    def step(self, timestep: types_lib.TimeStep) -> types_lib.Action:
        """Given current timestep, return action a_t, and push transition into global queue"""
        self._step_t += 1

        a_t, logits_t, hidden_s = self.act(timestep)

        transition = ImpalaTransition(
            s_t=timestep.observation,
            r_t=timestep.reward,
            done=timestep.done,
            a_t=a_t,
            logits_t=logits_t,
            last_action=self._last_action,
            init_h=False if not self._lstm_state else self._lstm_state[0].squeeze(1).cpu().numpy(),
            init_c=False if not self._lstm_state else self._lstm_state[1].squeeze(1).cpu().numpy(),
        )
        unrolled_transition = self._unroll.add(transition, timestep.done)
        self._last_action, self._lstm_state = a_t, hidden_s

        if unrolled_transition is not None:
            if self._lstm_state:
                unrolled_transition = unrolled_transition._replace(
                    init_h=np.squeeze(unrolled_transition.init_h[0:1], axis=0),
                    init_c=np.squeeze(unrolled_transition.init_c[0:1], axis=0),
                )

            self._queue.put(unrolled_transition)

            self._update_actor_network()

        return a_t

    def reset(self) -> None:
        """This method should be called at the beginning of every episode before take any action."""
        self._last_action = 0
        self._lstm_state = self._policy_network.get_initial_hidden_state(batch_size=1)

    def act(self, timestep: types_lib.TimeStep) -> Tuple[types_lib.Action, np.ndarray, HiddenState]:
        'Given timestep, return an action.'
        return self._choose_action(timestep)

    @torch.no_grad()
    def _choose_action(self, timestep: types_lib.TimeStep) -> Tuple[types_lib.Action, np.ndarray, HiddenState]:
        """Given timestep, choose action a_t"""
        pi_output = self._policy_network(self._prepare_network_input(timestep))
        logits_t = pi_output.pi_logits

        a_t = distributions.categorical_distribution(logits_t).sample()

        logits_t = logits_t.squeeze(0).squeeze(0)
        return (a_t.cpu().item(), logits_t.cpu().numpy(), pi_output.hidden_s)

    def _prepare_network_input(self, timestep: types_lib.TimeStep) -> ImpalaActorCriticNetworkInputs:
        s_t = torch.tensor(timestep.observation[None, ...]).to(device=self._device, dtype=torch.float32)
        a_tm1 = torch.tensor(self._last_action).to(device=self._device, dtype=torch.int64)
        r_t = torch.tensor(timestep.reward).to(device=self._device, dtype=torch.float32)
        done = torch.tensor(timestep.done).to(device=self._device, dtype=torch.bool)
        hidden_s = tuple(s.to(device=self._device) for s in self._lstm_state)

        return ImpalaActorCriticNetworkInputs(
            s_t=s_t[None, ...],
            a_tm1=a_tm1[None, ...],
            r_t=r_t[None, ...],
            done=done[None, ...],
            hidden_s=hidden_s,
        )

    def _update_actor_network(self):
        state_dict = self._shared_params['policy_network']
        if state_dict is not None:
            if self._device != 'cpu':
                state_dict = {k: v.to(device=self._device) for k, v in state_dict.items()}
            self._policy_network.load_state_dict(state_dict)

    @property
    def statistics(self) -> Mapping[Text, float]:
        """Returns current actor's statistics as a dictionary."""
        return {}


class Learner(types_lib.Learner):
    """IMPALA learner"""

    def __init__(
        self,
        policy_network: nn.Module,
        policy_optimizer: torch.optim.Optimizer,
        replay: replay_lib.UniformReplay,
        discount: float,
        unroll_length: int,
        batch_size: int,
        entropy_coef: float,
        value_coef: float,
        clip_grad: bool,
        max_grad_norm: float,
        device: torch.device,
        shared_params: dict,
    ) -> None:
        """
        Args:
            policy_network: the policy network we want to train.
            policy_optimizer: the optimizer for policy network.
            discount: the gamma discount for future rewards.
            unroll_length: actor unroll time step.
            batch_size: sample batch_size of transitions.
            entropy_coef: the coefficient of entropy loss.
            value_coef: the coefficient of state-value loss.
            clip_grad: if True, clip gradients norm.
            max_grad_norm: the maximum gradient norm for clip grad, only works if clip_grad is True.
            device: PyTorch runtime device.
            shared_params: a shared dict, so we can later update the parameters for actors.
        """
        if not 0.0 <= discount <= 1.0:
            raise ValueError(f'Expect discount to in the range [0.0, 1.0], got {discount}')
        if not 1 <= unroll_length:
            raise ValueError(f'Expect unroll_length to be integer greater than or equal to 1, got {unroll_length}')
        if not 1 <= batch_size <= 512:
            raise ValueError(f'Expect batch_size to in the range [1, 512], got {batch_size}')
        if not 0.0 <= entropy_coef <= 1.0:
            raise ValueError(f'Expect entropy_coef to [0.0, 1.0], got {entropy_coef}')
        if not 0.0 <= value_coef <= 1.0:
            raise ValueError(f'Expect value_coef to [0.0, 1.0], got {value_coef}')

        self.agent_name = 'IMPALA-learner'
        self._device = device
        self._policy_network = policy_network.to(device=device)
        self._policy_network.train()
        self._policy_optimizer = policy_optimizer

        self._shared_params = shared_params

        self._discount = discount
        self._unroll_length = unroll_length
        self._batch_size = batch_size

        self._replay = replay

        self._entropy_coef = entropy_coef
        self._value_coef = value_coef

        self._clip_grad = clip_grad
        self._max_grad_norm = max_grad_norm

        self._step_t = -1
        self._update_t = 0
        self._policy_loss_t = np.nan
        self._entropy_loss_t = np.nan
        self._value_loss_t = np.nan

    def step(self) -> Iterable[Mapping[Text, float]]:
        """Increment learner step, and potentially do a update when called.

        Yields:
            learner statistics if network parameters update occurred, otherwise returns None.
        """
        self._step_t += 1

        if self._replay.size < self._batch_size:
            return

        self._learn()
        yield self.statistics

    def reset(self) -> None:
        """Should be called at the beginning of every iteration."""
        self._replay.reset()

    def received_item_from_queue(self, item) -> None:
        """Received item send by actors through multiprocessing queue."""
        self._replay.add(item)

    def get_policy_state_dict(self):
        return {k: v.cpu() for k, v in self._policy_network.state_dict().items()}

    def _learn(self) -> None:
        transitions = self._replay.sample(self._batch_size)
        self._update(transitions)
        self._replay.reset()

        self._update_t += 1

        self._shared_params['policy_network'] = self.get_policy_state_dict()

    def _update(self, transitions: ImpalaTransition) -> torch.Tensor:
        self._policy_optimizer.zero_grad()
        loss = self._calc_loss(transitions)
        loss.backward()

        if self._clip_grad:
            torch.nn.utils.clip_grad_norm_(self._policy_network.parameters(), self._max_grad_norm)

        self._policy_optimizer.step()

    def _calc_loss(self, transitions: ImpalaTransition) -> torch.Tensor:
        """Calculate loss for a batch transitions"""
        s_t = torch.from_numpy(transitions.s_t).to(device=self._device, dtype=torch.float32)
        a_t = torch.from_numpy(transitions.a_t).squeeze(-1).to(device=self._device, dtype=torch.int64)
        behavior_logits_t = torch.from_numpy(transitions.logits_t).to(
            device=self._device, dtype=torch.float32
        )
        last_actions = (
            torch.from_numpy(transitions.last_action).squeeze(-1).to(device=self._device, dtype=torch.int64)
        )
        r_t = torch.from_numpy(transitions.r_t).to(device=self._device, dtype=torch.float32)
        done = torch.from_numpy(transitions.done).to(device=self._device, dtype=torch.bool)

        init_h = torch.from_numpy(transitions.init_h).to(device=self._device, dtype=torch.float32)
        init_c = torch.from_numpy(transitions.init_c).to(device=self._device, dtype=torch.float32)
        hidden_states = (init_h, init_c)

        base.assert_rank_and_dtype(s_t, (3, 5), torch.float32)
        base.assert_rank_and_dtype(a_t, 2, torch.long)
        base.assert_rank_and_dtype(last_actions, 2, torch.long)
        base.assert_rank_and_dtype(r_t, 2, torch.float32)
        base.assert_rank_and_dtype(done, 2, torch.bool)
        base.assert_rank_and_dtype(behavior_logits_t, 3, torch.float32)

        if self._policy_network.use_lstm:
            base.assert_rank_and_dtype(init_h, 3, torch.float32)
            base.assert_rank_and_dtype(init_c, 3, torch.float32)

        network_output = self._policy_network(
            ImpalaActorCriticNetworkInputs(
                s_t=s_t,
                a_tm1=last_actions,
                r_t=r_t,
                done=done,
                hidden_s=hidden_states,
            )
        )

        bootstrap_value = network_output.value[-1]

        target_logits, value = network_output.pi_logits[:-1], network_output.value[:-1]
        action, behavior_logits = a_t[:-1], behavior_logits_t[:-1]
        reward, done = r_t[1:], done[1:]

        discount = (~done).float() * self._discount

        vtrace_returns = vtrace.from_logits(
            behavior_policy_logits=behavior_logits,
            target_policy_logits=target_logits,
            actions=action,
            discounts=discount,
            rewards=reward,
            values=value,
            bootstrap_value=bootstrap_value,
        )

        policy_loss = rl.policy_gradient_loss(target_logits, action, vtrace_returns.pg_advantages).loss
        entropy_loss = rl.entropy_loss(target_logits).loss
        value_loss = rl.value_loss(vtrace_returns.vs, value).loss

        policy_loss = torch.mean(policy_loss, dim=0)
        entropy_loss = torch.mean(entropy_loss, dim=0)
        value_loss = torch.mean(value_loss, dim=0)

        loss = -(policy_loss + self._entropy_coef * entropy_loss) + self._value_coef * value_loss

        self._policy_loss_t = policy_loss.detach().cpu().item()
        self._entropy_loss_t = entropy_loss.detach().cpu().item()
        self._value_loss_t = value_loss.detach().cpu().item()

        return loss

    @property
    def statistics(self) -> Mapping[Text, float]:
        """Returns current learner's statistics as a dictionary."""
        return {
            'policy_loss': self._policy_loss_t,
            'entropy_loss': self._entropy_loss_t,
            'value_loss': self._value_loss_t,
            'updates': self._update_t,
        }
