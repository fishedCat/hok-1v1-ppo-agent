"""Verify a frozen bundle before importing its exact inference package."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--bundle')
    p.add_argument('--games',type=int,default=1);p.add_argument('--sample',action='store_true');p.add_argument('--seed',type=int,default=3000)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1];here=Path(__file__).resolve()
    if args.bundle:bundle=Path(args.bundle)
    elif (here.parent/'bundle-manifest.json').exists():bundle=here.parent
    else:bundle=root/json.loads((root/'configs/default-demo.json').read_text())['bundle']
    manifest=json.loads((bundle/'bundle-manifest.json').read_text())
    for relative,expected in manifest['sha256'].items():
        path=(bundle/relative).resolve()
        if bundle.resolve() not in path.parents:raise ValueError('Bundle path outside root')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Frozen file changed: '+relative)
    sys.path.insert(0,str(bundle/'src'))
    import torch
    from classroom.policy import ActorCritic
    from classroom.semantic_runtime import SemanticSession,evaluate
    from classroom.provenance import source_snapshot
    out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=False)
    saved=torch.load(str(bundle/'model.pt'),map_location='cpu');torch.set_num_threads(1)
    model=ActorCritic(saved['config']['obs_dim'],saved['config']['hidden']);model.load_state_dict(saved['model']);model.eval()
    metadata={'bundle':str(bundle),'model_sha256':manifest['sha256']['model.pt'],'architecture':manifest['architecture'],
              'greedy':not args.sample,'source_sha256':source_snapshot(out,__file__)}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    session=SemanticSession(out.name,out,saved['config']['observation_schema'],
        hero_ids=saved['config'].get('hero_ids'),opponent_hero_ids=saved['config'].get('opponent_hero_ids'),
        skill_id=saved['config'].get('skill_id_both_camps'),seed=args.seed)
    try:
        result=evaluate(session,model,args.games,'frozen_sample' if args.sample else 'frozen_argmax',args.seed,not args.sample)
        (out/'summary.json').write_text(json.dumps({'completed':True,**result,**metadata},indent=2));print('RESULT',json.dumps(result),flush=True)
    except Exception:
        session.native.stop_after_error();raise
    finally:
        if session.native.open:session.native.close()


if __name__=='__main__':main()
