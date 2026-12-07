import numpy as np
import torch
from .policy import evaluate_actions


def gae(rewards, values, dones, last_value, gamma, lam):
    """Bootstrap rollout boundaries, but never bootstrap across terminal episodes."""
    advantages = np.zeros(len(rewards), dtype=np.float32)
    carry = 0.0
    for index in reversed(range(len(rewards))):
        next_value = last_value if index == len(rewards) - 1 else values[index + 1]
        alive = 1.0 - float(dones[index])
        delta = rewards[index] + gamma * next_value * alive - values[index]
        carry = delta + gamma * lam * alive * carry
        advantages[index] = carry
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def update(model, optimizer, batch, config, teacher=None):
    obs = torch.as_tensor(np.stack(batch['obs']), dtype=torch.float32)
    actions = torch.as_tensor(np.stack(batch['actions']), dtype=torch.long)
    masks = torch.as_tensor(np.stack(batch['masks']), dtype=torch.float32)
    active = torch.as_tensor(np.stack(batch['active']), dtype=torch.float32)
    old_logp = torch.as_tensor(batch['logp'], dtype=torch.float32)
    advantages = torch.as_tensor(batch['advantages'], dtype=torch.float32)
    returns = torch.as_tensor(batch['returns'], dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    with torch.no_grad():
        original_logp, _, _ = evaluate_actions(model, obs, actions, masks, active)
        ratio_error = float((original_logp - old_logp).abs().max())
        if ratio_error > 1e-4:
            raise AssertionError('Rollout/log-prob mismatch before update: {}'.format(ratio_error))
    previous = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    stats = []
    cloning_losses = []
    for epoch in range(config['epochs']):
        permutation = torch.randperm(len(obs))
        epoch_kls = []
        for indices in permutation.split(config['minibatch_size']):
            logp, entropy, values = evaluate_actions(model, obs[indices], actions[indices], masks[indices], active[indices])
            log_ratio = logp - old_logp[indices]
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1.0 - config['clip_coef'], 1.0 + config['clip_coef'])
            policy_loss = -torch.minimum(ratio * advantages[indices], clipped * advantages[indices]).mean()
            value_loss = 0.5 * (values - returns[indices]).square().mean()
            loss = policy_loss + config['value_coef'] * value_loss - config['entropy_coef'] * entropy.mean()
            if teacher is not None and config.get('bc_coef',0)>0:
                anchor_indices=torch.multinomial(teacher['weights'],len(indices),replacement=True) if 'weights' in teacher else torch.randint(len(teacher['obs']),(len(indices),))
                teacher_logp,_,_=evaluate_actions(model,teacher['obs'][anchor_indices],teacher['actions'][anchor_indices],
                                                 teacher['masks'][anchor_indices],teacher['active'][anchor_indices])
                cloning_loss=-teacher_logp.mean()
                loss=loss+config['bc_coef']*cloning_loss
                cloning_losses.append(float(cloning_loss.detach()))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite PPO loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError('Non-finite gradient')
            optimizer.step()
            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean())
                epoch_kls.append(approx_kl)
                stats.append([float(policy_loss), float(value_loss), float(entropy.mean()), approx_kl,
                              float(((ratio - 1.0).abs() > config['clip_coef']).float().mean()), float(grad_norm)])
        # Check the current policy after an epoch, not the stale pre-step logits.
        with torch.no_grad():
            fresh_logp,_,_=evaluate_actions(model,obs,actions,masks,active)
            fresh_ratio=(fresh_logp-old_logp).exp()
            post_update_kl=float(((fresh_ratio-1)-(fresh_logp-old_logp)).mean())
        if post_update_kl > config['target_kl']:
            break
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    delta_norm = float(torch.linalg.vector_norm(after - previous))
    if not np.isfinite(delta_norm) or delta_norm == 0.0:
        raise AssertionError('Parameters did not change after PPO update.')
    means = np.mean(stats, axis=0)
    return dict(zip(('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm'), map(float, means)),
                parameter_delta_l2=delta_norm, ratio_logp_error_before_update=ratio_error, optimizer_steps=len(stats),
                post_update_kl=post_update_kl,
                bc_anchor_loss=float(np.mean(cloning_losses)) if cloning_losses else 0.0)
