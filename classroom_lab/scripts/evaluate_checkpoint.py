"""Load a saved local policy and evaluate it without starting training."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import hashlib
import json
from pathlib import Path

import torch
from classroom.environment import GameSession
from classroom.experiment import evaluate
from classroom.policy import ActorCritic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--games', type=int, default=1)
    parser.add_argument('--deterministic',action='store_true')
    args = parser.parse_args()
    if not 1 <= args.games <= 20:
        raise ValueError('games must be between 1 and 20')
    args.run_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    saved = torch.load(str(args.checkpoint),map_location='cpu')
    config = saved['config']
    model = ActorCritic(config['obs_dim'],config['hidden'])
    model.load_state_dict(saved['model'],strict=True)
    model.eval()
    session = GameSession(args.run_dir.name,config['hero_id'],args.run_dir)
    try:
        metrics = evaluate(session,model,args.games,'loaded_checkpoint_eval',config['seed'],greedy=args.deterministic)
        summary = {'completed':True,'checkpoint':str(args.checkpoint),
                   'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   'checkpoint_training_steps':saved['steps'],'evaluation':metrics}
        summary['action_selection']='argmax' if args.deterministic else 'sampling'
        (args.run_dir/'summary.json').write_text(json.dumps(summary,indent=2))
        print('LOADED_CHECKPOINT_RESULT '+json.dumps(summary),flush=True)
    except Exception as exc:
        (args.run_dir/'failure.json').write_text(json.dumps({'error':str(exc)},indent=2))
        session.stop_after_error()
        raise
    finally:
        if session.open:
            session.close()


if __name__ == '__main__':
    main()
