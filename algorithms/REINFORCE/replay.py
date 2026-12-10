"""Optional off-policy Self-Imitation Learning (SIL) replay for REINFORCE.

Textbook REINFORCE is strictly on-policy: each episode is learned from once and
discarded. Replaying stored successful episodes without importance sampling
turns the update into off-policy Self-Imitation Learning (SIL), so it is kept
in this separate module and switched off by default (all replay_* settings 0).
"""

import numpy as np
import torch

OFF_POLICY_PRESET = {
    "replay_size": 24,
    "replay_updates": 2,
    "replay_episodes": 4,
    "replay_coef": 0.5,
}


class OffPolicyReplay:
    """Priority buffer of delivering episodes for optional SIL replay updates."""

    def __init__(self, max_size, updates, batch_episodes, coef):
        self.max_size = int(max_size)
        self.updates = int(updates)
        self.batch_episodes = int(batch_episodes)
        self.coef = float(coef)
        if min(self.max_size, self.updates, self.batch_episodes) < 0 or self.coef < 0.0:
            raise ValueError("replay settings cannot be negative")
        self.episodes = []

    def __len__(self):
        return len(self.episodes)

    def remember(self, batch):
        """Keep up to max_size episodes with the most real deliveries."""
        if self.max_size <= 0:
            return
        self.episodes.extend(data for data in batch if data.deliveries > 0)
        if len(self.episodes) > self.max_size:
            self.episodes.sort(key=lambda data: data.deliveries)
            self.episodes = self.episodes[len(self.episodes) - self.max_size :]

    def update(
        self,
        policy,
        optimizer,
        distribution_fn,
        advantages_fn,
        step_fn,
        entropy_coef,
        hold_bias_fn=None,
    ):
        """Run off-policy self-imitation steps on stored positive-advantage actions."""
        if self.updates < 1 or self.coef <= 0.0:
            return
        for _update in range(self.updates):
            if not self.episodes or self.batch_episodes < 1:
                return
            deliveries = np.asarray([data.deliveries for data in self.episodes], dtype=np.float64)
            count = min(self.batch_episodes, len(self.episodes))
            picks = np.random.choice(
                len(self.episodes),
                size=count,
                replace=False,
                p=deliveries / deliveries.sum(),
            )
            chosen = [self.episodes[int(pick)] for pick in picks]
            features = torch.cat([data.features for data in chosen])
            actions = torch.cat([data.actions for data in chosen])
            blocked = torch.cat([data.blocked for data in chosen])
            blocked_back = torch.cat([data.blocked_back for data in chosen])
            toggle_closed = torch.cat([data.toggle_closed for data in chosen])
            returns = torch.cat([data.returns for data in chosen])
            changed = torch.cat([data.changed for data in chosen])

            # Imitate only state-changing actions that beat the baseline expectation.
            weights = advantages_fn(features, returns).clamp(min=0.0) * changed
            policy.train()
            distribution = distribution_fn(features, blocked, blocked_back, toggle_closed)
            imitation = -(distribution.log_prob(actions) * weights).sum() / (weights > 1e-8).sum().clamp(min=1)
            loss = self.coef * imitation - 0.5 * entropy_coef * distribution.entropy().mean()
            step_fn(optimizer, policy, loss)
            if hold_bias_fn is not None:
                hold_bias_fn()
