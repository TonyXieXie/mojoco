from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch as th
from torch import nn

from stable_baselines3.common.policies import ActorCriticPolicy


def _build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    activation_fn: type[nn.Module],
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    last_dim = input_dim

    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(activation_fn())
        last_dim = hidden_dim

    return nn.Sequential(*layers), last_dim


class CustomAntMlpExtractor(nn.Module):
    """Local actor-critic MLP used by PPO for Ant-v5 training."""

    def __init__(
        self,
        feature_dim: int,
        actor_hidden_dims: Sequence[int] = (64, 64),
        critic_hidden_dims: Sequence[int] = (64, 64),
        activation_fn: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        self.actor_hidden_dims = tuple(actor_hidden_dims)
        self.critic_hidden_dims = tuple(critic_hidden_dims)

        self.policy_net, self.latent_dim_pi = _build_mlp(
            feature_dim,
            self.actor_hidden_dims,
            activation_fn,
        )
        self.value_net, self.latent_dim_vf = _build_mlp(
            feature_dim,
            self.critic_hidden_dims,
            activation_fn,
        )

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class CustomAntPolicy(ActorCriticPolicy):
    """SB3 policy that mirrors the default MLP, but lives in our codebase."""

    def __init__(
        self,
        *args: Any,
        actor_hidden_dims: Sequence[int] = (64, 64),
        critic_hidden_dims: Sequence[int] = (64, 64),
        **kwargs: Any,
    ) -> None:
        self.actor_hidden_dims = tuple(actor_hidden_dims)
        self.critic_hidden_dims = tuple(critic_hidden_dims)

        # net_arch is handled by our local extractor instead of SB3's default MlpExtractor.
        kwargs["net_arch"] = []
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CustomAntMlpExtractor(
            self.features_dim,
            actor_hidden_dims=self.actor_hidden_dims,
            critic_hidden_dims=self.critic_hidden_dims,
            activation_fn=self.activation_fn,
        ).to(self.device)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            actor_hidden_dims=self.actor_hidden_dims,
            critic_hidden_dims=self.critic_hidden_dims,
        )
        return data
