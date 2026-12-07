import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from .environment import GameSession
from .policy import ActorCritic, act
from .ppo import gae, update
from . import paths


def save_checkpoint(path, model, optimizer, config, steps):
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'config': config, 'steps': steps, 'torch_rng': torch.get_rng_state(),
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, str(path))


def reload_check(path, model, observation):
    saved = torch.load(str(path), map_location='cpu')
    restored = ActorCritic(saved['config']['obs_dim'], saved['config']['hidden'])
    restored.load_state_dict(saved['model'], strict=True)
    with torch.no_grad():
        before = model(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
        after = restored(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
        max_error = max(float((x - y).abs().max()) for x, y in zip(before, after))
    if max_error != 0.0:
        raise AssertionError('Checkpoint reload changed model outputs: {}'.format(max_error))
    return restored, {'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'reload_max_abs_error': max_error}


def evaluate(session, model, count, phase, seed, greedy=False):
    torch.manual_seed(seed)
    results = []
    for episode in range(count):
        state = session.reset(phase)
        while True:
            action, _, _, _, _ = act(model, state,greedy=greedy)
            state, reward, done = session.step(action)
            if done:
                results.append(session.episodes[-1])
                break
    return {'games': len(results), 'wins': sum(row['win'] for row in results),
            'mean_return': float(np.mean([row['return'] for row in results])),
            'mean_steps': float(np.mean([row['steps'] for row in results])),
            'mean_own_money': float(np.mean([row['own_money'] for row in results]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--teacher')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=False)
    (run / 'checkpoints').mkdir()
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = ActorCritic(config['obs_dim'], config['hidden'])
    if args.init_checkpoint:
        initial_weights=torch.load(args.init_checkpoint,map_location='cpu')
        model.load_state_dict(initial_weights['model'],strict=True)
    teacher=None
    if args.teacher:
        with np.load(args.teacher) as teacher_file:
            # Use only teacher-training episodes; preserve the held-out games.
            episode_ids=teacher_file['episode_ids']
            distinct=np.unique(episode_ids)
            held_out=distinct[-max(1,len(distinct)//4):]
            selected=~np.isin(episode_ids,held_out)
            teacher={key:torch.as_tensor(teacher_file[key][selected],dtype=torch.long if key=='actions' else torch.float32)
                     for key in ('obs','actions','masks','active')}
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-5)
    metadata = {'implementation': 'classroom_flat_mlp_ppo_clip_v1', 'python': platform.python_version(),
                'torch': torch.__version__, 'numpy': np.__version__, 'device': 'cpu',
                'image': 'tencentailab/hok_env:cpu_v2.0.1', 'upstream_commit': 'c6e0029a5e4b6e037a049804fdbe23ac74484311',
                'observation_contract': 'Full SDK vector, no padding/truncation or guessed feature partition.',
                'evaluation': 'Stochastic policy, same policy RNG seed per evaluation phase; simulator seeds uncontrolled.',
                'reward': 'Unmodified last component of SDK reward (weighted reward sum).',
                'partial_observability': 'Feed-forward MLP has no recurrent memory; differs from official LSTM baseline.'}
    metadata['source_sha256'] = {str(path.relative_to(paths.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (paths.ROOT / 'src' / 'classroom').glob('*.py')}
    metadata['gamecore_package_version'] = (paths.GAMECORE / 'version').read_text().strip()
    metadata['initial_checkpoint']=args.init_checkpoint
    metadata['teacher_data']=args.teacher
    metadata['vendor_pretrained_weights_used']=False
    metadata['bc_anchor_coef']=config.get('bc_coef',0.0)
    (run / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    checkpoint = run / 'checkpoints/initial.pt'
    save_checkpoint(checkpoint, model, optimizer, config, 0)
    session = GameSession(run.name, config['hero_id'], run)
    started = time.monotonic()
    try:
        # Real state preflight. Keep a real observation as checkpoint-reload evidence.
        state = session.reset('training')
        observation = np.asarray(state['observation'], dtype=np.float32)
        if observation.shape != (config['obs_dim'],):
            raise ValueError('Actual SDK shape {} != config {}'.format(observation.shape, config['obs_dim']))
        np.save(str(run / 'real_observation.npy'), observation)
        _, initial_reload = reload_check(checkpoint, model, observation)
        torch.manual_seed(seed)
        state = session.state
        initial_eval = None
        # Finish a complete real game with initial weights before any optimization.
        session.phase = 'initial_eval'
        for game in range(config['eval_games']):
            if game:
                state = session.reset('initial_eval')
            while True:
                actions, _, _, _, _ = act(model, state)
                state, _, done = session.step(actions)
                if done:
                    break
        rows = [row for row in session.episodes if row['phase'] == 'initial_eval']
        initial_eval = {'games': len(rows), 'wins': sum(row['win'] for row in rows),
                        'mean_return': float(np.mean([row['return'] for row in rows])),
                        'mean_steps': float(np.mean([row['steps'] for row in rows])),
                        'mean_own_money': float(np.mean([row['own_money'] for row in rows]))}
        # Isolate the training RNG stream from evaluation episode lengths.
        torch.manual_seed(seed + 1)
        state = session.reset('training')
        collected = 0
        updates = []
        rollout_number = 0
        while collected < config['total_steps']:
            rollout_number += 1
            batch = {key: [] for key in ('obs','actions','masks','active','logp','values','rewards','dones')}
            count = min(config['rollout_steps'], config['total_steps'] - collected)
            for step in range(count):
                observation = np.asarray(state['observation'], dtype=np.float32).copy()
                actions, logp, value, masks, active = act(model, state)
                next_state, reward, done = session.step(actions)
                for key, item in [('obs',observation), ('actions',actions), ('logp',logp), ('values',value),
                                  ('masks',masks), ('active',active), ('rewards',reward), ('dones',done)]:
                    batch[key].append(item)
                collected += 1
                state = session.reset('training') if done and collected < config['total_steps'] else next_state
            last_value = 0.0
            if not batch['dones'][-1]:
                with torch.no_grad():
                    _, value = model(torch.as_tensor(state['observation'], dtype=torch.float32).unsqueeze(0))
                    last_value = float(value[0])
            advantages, returns = gae(batch['rewards'], batch['values'], batch['dones'], last_value,
                                      config['gamma'], config['gae_lambda'])
            batch['advantages'], batch['returns'] = advantages, returns
            metrics = update(model, optimizer, batch, config, teacher=teacher)
            metrics.update(update=rollout_number, env_steps=collected,
                           rollout_mean_reward=float(np.mean(batch['rewards'])),
                           elapsed_seconds=round(time.monotonic()-started, 3))
            updates.append(metrics)
            with (run / 'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
            print('UPDATE ' + json.dumps(metrics), flush=True)
            save_checkpoint(run / 'checkpoints/latest.pt', model, optimizer, config, collected)
            if rollout_number == 1:
                np.savez_compressed(str(run / 'first_rollout.npz'), **{key: np.asarray(value) for key,value in batch.items()})
        # Complete the final training game so replay artifacts are not abandoned.
        unoptimized_tail_steps = 0
        while session.open:
            actions, _, _, _, _ = act(model, state)
            state, _, _ = session.step(actions)
            unoptimized_tail_steps += 1
        final_path = run / 'checkpoints/final.pt'
        save_checkpoint(final_path, model, optimizer, config, collected)
        restored, final_reload = reload_check(final_path, model, np.load(str(run / 'real_observation.npy')))
        final_eval = evaluate(session, restored, config['eval_games'], 'trained_eval', seed)
        result = {'completed': True, 'training_steps': collected, 'ppo_updates': len(updates),
                  'unoptimized_tail_steps': unoptimized_tail_steps,
                  'elapsed_seconds': round(time.monotonic()-started, 3),
                  'initial_eval': initial_eval, 'trained_eval': final_eval,
                  'initial_checkpoint_check': initial_reload, 'final_checkpoint_check': final_reload,
                  'all_parameter_deltas_positive': all(row['parameter_delta_l2'] > 0 for row in updates),
                  'limitations': ['Single training seed; very small evaluation sample.',
                                  'Simulator seeds not controlled; groups are not paired trials.',
                                  'Flat MLP PPO differs from the official structured LSTM model.',
                                  'No claim of statistically established improvement.']}
        (run / 'summary.json').write_text(json.dumps(result, indent=2))
        print('RESULT ' + json.dumps(result), flush=True)
    except Exception as exc:
        (run / 'failure.json').write_text(json.dumps({'type': type(exc).__name__, 'error': str(exc)}, indent=2))
        session.stop_after_error()
        raise
    finally:
        if session.open:
            session.close()


if __name__ == '__main__':
    main()
