"""Multi-critic PPO, as HoST (Huang et al., RSS 2025; rsl_rl/algorithms/ppo.py and
storage/rollout_storage.py in github.com/Sage-PhysicalAI/HoST).

The rewards are split into groups (rl_cfg.REWARD_GROUPS: task, regularization,
post-task). One critic network with one value output per group; each group gets its own
GAE returns and advantages, each advantage is standardized on its own over the rollout,
and the policy uses their weighted sum (rl_cfg.REWARD_GROUP_WEIGHTS). So a weak group
(the task reward while the robot is still on the floor) is not drowned by a large one:
after standardization every group's signal has unit scale, and the weights set the mix.

Selected by rl_cfg: algorithm class_name "humanoid_mjlab.tasks.getup.multi_critic:MultiCriticPPO".
Group rewards come from the env's reward manager (each term's weighted reward of the
step), summed by group; the env's total reward is still what the logs show.
"""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class, resolve_obs_groups

from humanoid_mjlab.tasks.getup.rl_cfg import REWARD_GROUP_WEIGHTS, REWARD_GROUPS


def group_matrix(term_names: list[str], groups: dict[str, tuple[str, ...]]) -> torch.Tensor:
    """[terms, groups] one-hot: term i belongs to the group whose prefix (or exact name)
    it matches. Every term must belong to exactly one group."""
    matrix = torch.zeros(len(term_names), len(groups))
    for i, name in enumerate(term_names):
        hits = [g for g, prefixes in enumerate(groups.values()) if any(name.startswith(p) for p in prefixes)]
        if len(hits) != 1:
            raise ValueError(f"reward term {name!r} matches {len(hits)} reward groups; need exactly one")
        matrix[i, hits[0]] = 1.0
    return matrix


class MultiCriticRolloutStorage(RolloutStorage):
    """RolloutStorage with rewards, values and returns per group ([T, N, groups]); the
    advantage stays [T, N, 1]: the weighted sum the policy uses."""

    def __init__(self, num_envs, num_transitions_per_env, obs, actions_shape, num_critics, device="cpu"):
        super().__init__("rl", num_envs, num_transitions_per_env, obs, actions_shape, device)
        shape = (num_transitions_per_env, num_envs, num_critics)
        self.rewards = torch.zeros(*shape, device=device)
        self.values = torch.zeros(*shape, device=device)
        self.returns = torch.zeros(*shape, device=device)

    def add_transition(self, transition):
        rewards = transition.rewards  # [N, groups]
        transition.rewards = rewards[:, 0]  # the parent copies a [N, 1] column; overwritten below
        super().add_transition(transition)
        self.rewards[self.step - 1].copy_(rewards)


class MultiCriticPPO(PPO):
    def __init__(self, *args, group_weights: torch.Tensor, reward_env, group_of_term: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        if self.rnd is not None:
            raise ValueError("MultiCriticPPO does not support RND")
        self.group_weights = group_weights.to(self.device)
        self.reward_env = reward_env  # the mjlab env, for its per-term rewards
        self.group_of_term = group_of_term.to(self.device)

    def group_rewards(self) -> torch.Tensor:
        """This step's rewards per group, [N, groups] (sums to the env's reward)."""
        term_rewards = self.reward_env.reward_manager.term_rewards  # [N, terms], weighted, x dt
        return term_rewards.to(self.device) @ self.group_of_term

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self.transition.rewards = self.group_rewards()
        self.transition.dones = dones
        # Bootstrapping on time-outs, per critic (HoST: rewards += gamma * values * time_outs).
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * self.transition.values * extras["time_outs"].unsqueeze(1).to(
                self.device
            )
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def compute_returns(self, obs) -> None:
        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()  # [N, groups]
        self.critic.reset(hidden_state=critic_hidden_state)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()  # [N, 1], broadcasts over groups
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        # Per group: standardize over the whole rollout, then the weighted sum.
        per_group = st.returns - st.values  # [T, N, groups]
        flat = per_group.flatten(0, 1)
        per_group = (per_group - flat.mean(dim=0)) / (flat.std(dim=0) + 1e-8)
        st.advantages = (per_group * self.group_weights).sum(dim=-1, keepdim=True)

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> "MultiCriticPPO":
        """PPO.construct_algorithm with a critic of one output per group and the
        per-group storage."""
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        if alg_cfg.get("rnd_cfg") or alg_cfg.get("symmetry_cfg"):
            raise ValueError("MultiCriticPPO supports neither RND nor symmetry")
        alg_cfg.pop("rnd_cfg", None)
        alg_cfg.pop("symmetry_cfg", None)
        alg_cfg.pop("share_cnn_encoders", None)

        mjlab_env = env.unwrapped
        groups = list(REWARD_GROUPS)
        group_of_term = group_matrix(mjlab_env.reward_manager.active_terms, REWARD_GROUPS)
        weights = torch.tensor([REWARD_GROUP_WEIGHTS[g] for g in groups])
        print(f"[MultiCriticPPO] reward groups {groups}, advantage weights {weights.tolist()}")

        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg).to(device)
        print(f"Actor Model: {actor}")
        critic = critic_class(obs, cfg["obs_groups"], "critic", len(groups), **critic_cfg).to(device)
        print(f"Critic Model: {critic}")
        storage = MultiCriticRolloutStorage(
            env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], len(groups), device
        )
        alg = alg_class(
            actor,
            critic,
            storage,
            device=device,
            group_weights=weights,
            reward_env=mjlab_env,
            group_of_term=group_of_term,
            **alg_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
