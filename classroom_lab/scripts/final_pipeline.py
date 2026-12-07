"""Serial, restartable teacher -> BC -> DAgger x2 -> full PPO -> frozen demo."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'src'))
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from classroom.provenance import source_snapshot
from classroom.training_state import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]


def completed(path):
    return (path/'summary.json').exists() and json.loads((path/'summary.json').read_text()).get('completed') is True


def retryable(path,log):
    # Retry native/transport faults, never algorithm, mask, schema or NaN faults.
    failures=list(path.rglob('failure.json')) if path.exists() else []
    text=log.read_text(errors='replace')[-10000:]
    if failures:
        text+='\n'+max(failures,key=lambda p:p.stat().st_mtime).read_text()
    return any(word in text for word in ('missing its ABS replay','Expected one completed match JSON',
        '180-second wall-clock limit','ReadTimeout','ConnectTimeout','ConnectionError','RemoteDisconnected'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True)
    p.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'configs'/'final-training-plan.json'));args=p.parse_args()
    out=Path(args.run_dir).resolve();out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    if (out/'pipeline.json').exists() and json.loads((out/'pipeline.json').read_text()).get('status')=='completed':
        print('Already completed; no training repeated.',flush=True);return
    config=json.loads(Path(args.config).read_text());source=source_snapshot(out,__file__)
    hero_pool=','.join(str(int(x)) for x in config.get('hero_ids',[config.get('hero_id',199)]))
    opponent_pool=','.join(str(int(x)) for x in config.get('opponent_hero_ids',config.get('hero_ids',[config.get('hero_id',199)])))
    pool_args=['--hero-pool',hero_pool,'--opponent-hero-pool',opponent_pool,
               '--skill-id',str(config.get('skill_id_both_camps',80115))]
    # Archive all first-party launch/training/evaluation files before running.
    import shutil
    for folder in ('scripts','configs','tests'):
        for path in (ROOT/folder).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:continue
            if path.suffix not in ('.py','.ps1','.sh','.json'):continue
            relative=path.relative_to(ROOT);source[str(relative)]=digest(path)
            target=out/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(str(path),str(target))
    identity={'config_sha256':digest(args.config),'source_sha256':source}
    if (out/'pipeline-identity.json').exists():
        if json.loads((out/'pipeline-identity.json').read_text())!=identity:raise ValueError('Pipeline source/config changed; inspect before resuming')
    else:
        atomic_json(out/'pipeline-identity.json',identity);atomic_json(out/'plan.json',config)
    manifest_path=out/'pipeline.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'status':'running','stages':{},'plan':config,'started_utc':time.time()}
    manifest['status']='running';atomic_json(manifest_path,manifest)

    def stage(name,entry,arguments,resumable=False):
        previous=manifest['stages'].get(name)
        if previous and previous.get('completed'):
            path=Path(previous['path'])
            if not completed(path):raise ValueError('Committed stage lost its summary: '+name)
            return path
        consecutive=0;last_steps=-1
        while True:
            attempts=len(list(out.glob(name+'a*'))) if not resumable else 0
            target=out/name if resumable else out/('%sa%d'%(name,attempts))
            number=len(list((out/'logs').glob(name+'-*.log')))
            log=out/'logs'/('%s-%03d.log'%(name,number))
            manifest['active_stage']=name;manifest['active_path']=str(target);atomic_json(manifest_path,manifest)
            print('STAGE_START',name,str(target),flush=True)
            with log.open('w') as stream:
                result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/entry),'--run-dir',str(target)]+arguments,
                                      stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode==0 and completed(target):
                manifest['stages'][name]={'completed':True,'path':str(target),'summary_sha256':digest(target/'summary.json')}
                atomic_json(manifest_path,manifest);print('STAGE_DONE',name,flush=True);return target
            steps=0
            if (target/'progress.json').exists():steps=json.loads((target/'progress.json').read_text())['steps']
            if steps>last_steps:consecutive=0;last_steps=steps
            consecutive+=1
            if not retryable(target,log) or consecutive>=4:
                manifest['status']='failed';manifest['failure_log']=str(log);atomic_json(manifest_path,manifest)
                raise RuntimeError('Stage failed; inspect '+str(log))
            print('RETRY_NATIVE_FAILURE',name,'committed_steps',steps,'log',str(log),flush=True)
            time.sleep(2)

    # Four games per certified dataset keeps failure recovery small while keeping
    # one whole validation episode out of each independent source chunk.
    sources=[]
    for index in range(config['teacher_games']//4):
        directory=stage('t%02d'%index,'gongsunli_experiment.py',
                        ['--final-policy','--games','4','--seed',str(config['seed']+index)]+pool_args)
        sources.append(str(directory/'teacher.npz'))
    if config['teacher_games']%4:raise ValueError('Teacher budget must be divisible by four')
    student=stage('bc0','train_gongsunli.py',['--final-policy','--hidden',str(config['hidden']),
        '--epochs',str(config['bc_epochs'][0]),'--data']+sources)/'checkpoints/final.pt'
    for round_index,games in enumerate(config['dagger_games']):
        if games%4:raise ValueError('DAgger budget must be divisible by four')
        for index in range(games//4):
            directory=stage('d%d%02d'%(round_index+1,index),'gongsunli_experiment.py',
                ['--final-policy','--games','4','--dagger','--sample','--teacher-mix','0',
                 '--seed',str(config['seed']+100*(round_index+1)+index),'--checkpoint',str(student)]+pool_args)
            sources.append(str(directory/'teacher.npz'))
        student=stage('bc%d'%(round_index+1),'train_gongsunli.py',
            ['--final-policy','--hidden',str(config['hidden']),'--epochs',str(config['bc_epochs'][round_index+1]),
             '--init-checkpoint',str(student),'--data']+sources)/'checkpoints/final.pt'
    ppo=stage('ppo','ppo_final.py',['--config',args.config,'--init-checkpoint',str(student),'--teacher']+sources,resumable=True)
    frozen=stage('frozen','freeze_final.py',['--ppo-dir',str(ppo),'--pipeline-dir',str(out)])
    manifest['status']='completed';manifest['frozen_bundle']=str(frozen);manifest['completed_utc']=time.time()
    atomic_json(manifest_path,manifest);print('PIPELINE_COMPLETE',str(frozen),flush=True)


if __name__=='__main__':main()
