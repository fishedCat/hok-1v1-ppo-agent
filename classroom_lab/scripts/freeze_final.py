"""Freeze the budget-completed final policy and verify it with one real game."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import torch
from classroom.training_state import atomic_json,digest
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--ppo-dir',required=True)
    p.add_argument('--pipeline-dir',required=True);args=p.parse_args()
    out=Path(args.run_dir).resolve();out.mkdir(parents=True,exist_ok=False);ppo=Path(args.ppo_dir).resolve();pipeline=Path(args.pipeline_dir).resolve()
    summary=json.loads((ppo/'summary.json').read_text());saved=torch.load(str(ppo/'checkpoints/final.pt'),map_location='cpu')
    if not summary['completed'] or saved['steps']!=saved['config']['ppo_total_steps']:raise ValueError('Final budget incomplete')
    if not summary['all_parameter_deltas_positive'] or summary['reload_check']['reload_max_abs_error']!=0:raise ValueError('Missing training verification')
    snapshot=ppo/'source_snapshot/src/classroom'
    shutil.copytree(str(snapshot),str(out/'src/classroom'))
    shutil.copy2(str(ppo/'checkpoints/final.pt'),str(out/'model.pt'))
    for filename in ('config.json','summary.json','metadata.json','identity.json'):
        shutil.copy2(str(ppo/filename),str(out/filename))
    # This command is frozen too. The public SDK and licensed Gamecore remain external.
    shutil.copy2(str(ROOT/'scripts'/'frozen_demo.py'),str(out/'frozen_demo.py'))
    manifest={'architecture':'Rule-based persistent macro intentions as public-state/history input; neural micro actions; no teacher overrides',
        'schema':saved['config']['observation_schema'],'steps':saved['steps'],'selection':'Last budget-completed checkpoint, not best/winning evaluation',
        'external_dependencies':'Existing official CPU image, public SDK and licensed unmodified Gamecore',
        'sha256':{str(f.relative_to(out)):digest(f) for f in out.rglob('*') if f.is_file()}}
    atomic_json(out/'bundle-manifest.json',manifest)
    proof=pipeline/(out.name+'-proof')
    with (out/'proof-launch.log').open('w') as log:
        result=subprocess.run([sys.executable,'-u',str(out/'frozen_demo.py'),'--run-dir',str(proof),'--bundle',str(out)],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        detail=(out/'proof-launch.log').read_text(errors='replace')[-5000:]
        atomic_json(out/'failure.json',{'error':detail})
        raise RuntimeError('Frozen runtime verification failed: '+detail)
    inside=ROOT in out.parents
    pointer={'bundle':str(out.relative_to(ROOT)) if inside else str(out),
             'manifest_sha256':digest(out/'bundle-manifest.json'),
             'model_sha256':digest(out/'model.pt'),'schema':saved['config']['observation_schema']}
    atomic_json(out/'summary.json',{'completed':True,'ppo_summary':summary,'frozen_model_sha256':digest(out/'model.pt'),
        'proof':str(proof),'architecture':manifest['architecture']})
    # summary.json was part of the immutable bundle: refresh its recorded digest.
    manifest['sha256']['summary.json']=digest(out/'summary.json');atomic_json(out/'bundle-manifest.json',manifest)
    pointer['manifest_sha256']=digest(out/'bundle-manifest.json');atomic_json(out/'default-demo.json',pointer)
    # 只有运行目录在 classroom_lab 内时才覆盖仓库里的默认 demo 指针，
    # 避免外部目录的训练结果改写仓库自带的预训练包。
    if inside:atomic_json(str(ROOT/'configs'/'default-demo.json'),pointer)
    print('FROZEN_DEFAULT',json.dumps(pointer),flush=True)


if __name__=='__main__':main()
