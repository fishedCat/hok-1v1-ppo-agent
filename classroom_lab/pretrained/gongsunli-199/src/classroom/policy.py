import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ACTION_SIZES = (12, 16, 16, 16, 16, 8)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=705, hidden=128):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, sum(ACTION_SIZES))
        self.critic = nn.Linear(hidden, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, obs):
        if obs.shape[-1] != self.obs_dim:
            raise ValueError('Observation dimension changed: {}'.format(obs.shape))
        features = self.body(obs)
        return self.actor(features), self.critic(features).squeeze(-1)


def distribution(logits, mask):
    mask = mask.bool()
    if not bool(mask.any(dim=-1).all()):
        raise ValueError('No legal action in an active/recorded action head.')
    return Categorical(logits=logits.masked_fill(~mask, -1e9))


@torch.no_grad()
def act(model, state, greedy=False):
    observation = np.asarray(state['observation'], dtype=np.float32)
    if not np.isfinite(observation).all():
        raise ValueError('Non-finite observation')
    logits, value = model(torch.from_numpy(observation).unsqueeze(0))
    logits = logits[0].split(ACTION_SIZES)
    raw = np.asarray(state['legal_action'], dtype=np.float32)
    if raw.shape != (172,):
        raise ValueError('Unexpected legal-action layout: {}'.format(raw.shape))
    masks = list(np.split(raw, [12, 28, 44, 60, 76]))
    actions, selected_masks = [], []
    active = None
    joint_logp = torch.tensor(0.0)
    for head in range(6):
        if head == 5:
            mask = masks[head].reshape(12, 8)[actions[0]].copy()
        else:
            mask = masks[head].copy()
        if not np.any(mask):
            if head == 0 or active[head] > 0:
                raise ValueError('Active action head has no legal action.')
            mask[0] = 1  # An unused component has no effect on the policy density.
        dist = distribution(logits[head], torch.from_numpy(mask))
        action = int(dist.probs.argmax()) if greedy else int(dist.sample())
        actions.append(action)
        selected_masks.append(mask)
        if head == 0:
            active = np.asarray(state['sub_action_mask'][action], dtype=np.float32).copy()
            if active.shape != (6,):
                raise ValueError('Unexpected sub-action mask layout.')
            active[0] = 1.0
        joint_logp += dist.log_prob(torch.tensor(action)) * float(active[head])
    return np.array(actions, dtype=np.int64), float(joint_logp), float(value[0]), np.concatenate(selected_masks), active


def evaluate_actions(model, obs, actions, masks, active):
    logits, values = model(obs)
    logp = torch.zeros(len(obs))
    entropy = torch.zeros(len(obs))
    for head, (head_logits, mask) in enumerate(zip(logits.split(ACTION_SIZES, dim=-1), masks.split(ACTION_SIZES, dim=-1))):
        dist = distribution(head_logits, mask)
        logp = logp + dist.log_prob(actions[:, head]) * active[:, head]
        entropy = entropy + dist.entropy() * active[:, head]
    return logp, entropy, values
