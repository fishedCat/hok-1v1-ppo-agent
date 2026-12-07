import numpy as np
import torch


def discounted_returns(rewards,dones,gamma):
    if not dones[-1]:raise ValueError('Value warmup requires complete final episode')
    result=np.zeros(len(rewards),dtype=np.float32);carry=0.
    for i in reversed(range(len(rewards))):
        carry=float(rewards[i])+gamma*(1-float(dones[i]))*carry;result[i]=carry
    return result


def fit_value_head(model,observations,returns,epochs=12):
    obs=torch.as_tensor(np.asarray(observations),dtype=torch.float32);target=torch.as_tensor(returns,dtype=torch.float32)
    with torch.no_grad():
        logits_before,_=model(obs);encoded=model.body(obs).detach()
        loss_before=float(.5*(model.critic(encoded).squeeze(-1)-target).square().mean())
    # Only the value head receives gradients. Shared features and actor are
    # neither optimized nor put through a shared optimizer during calibration.
    optimizer=torch.optim.Adam(model.critic.parameters(),lr=.003)
    for epoch in range(epochs):
        for indices in torch.randperm(len(obs)).split(256):
            loss=.5*(model.critic(encoded[indices]).squeeze(-1)-target[indices]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite value calibration')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.critic.parameters(),1.0);optimizer.step()
    with torch.no_grad():
        logits_after,_=model(obs);error=float((logits_before-logits_after).abs().max())
        loss_after=float(.5*(model.critic(encoded).squeeze(-1)-target).square().mean())
    if error!=0:raise AssertionError('Value warmup changed policy logits')
    return {'samples':len(obs),'epochs':epochs,'mse_half_before':loss_before,'mse_half_after':loss_after,'policy_logits_max_change':error}
