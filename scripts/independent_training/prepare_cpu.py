from pathlib import Path
from common import *
import ast, shutil, torch
assert not torch.cuda.is_available(), 'Use CPU runtime for this cell'
report=read(OUT/'cpu_preflight_report.json')
assert report['status']=='CPU_PREFLIGHT_PASS' and report['numeric_controls']==8 and report['critic_compatible']
for asset in report['assets']: verify(ROOT/asset['path'],asset['expected'])
for p in WORK.glob('*.py'): ast.parse(p.read_text())
# Preserve the verified, adapted code separately from original runs.
dest=OUT/'runner_010'; dest.mkdir(exist_ok=True)
hashes={}
for p in sorted(WORK.iterdir()):
    if p.suffix not in ('.py','.csv','.json'): continue
    target=dest/p.name
    if target.exists(): assert hash_file(p)==hash_file(target),f'Existing runner differs: {target}'
    else: shutil.copy2(p,target)
    hashes[p.name]=hash_file(target)
models=prepare_models()
record={'status':'CPU_TRAINING_ASSETS_READY','source_hashes':hashes,'models':models,'arms':['PPO_RAW','PPO_CAN','SAC_RAW','SAC_CAN'],'rounds_per_arm':ROUNDS,'rollouts_per_round':8,'train_rollout_seeds':list(range(SEED,SEED+40)),'replay_sampling_seed_base':REPLAY_SEED,'sac_initial_critic_sha256':CRITIC_SHA,'sac_replay':'fresh arm-specific trajectories only; historical states for guard only','evaluation':'new held-out seeds; same canonical scoring for all policies; no final test reused','training_started':False}
path=OUT/'cpu_training_ready.json'
if path.exists(): assert read(path)==record,'Existing plan differs'
else: write(path,record)
print('STATUS: CPU_TRAINING_ASSETS_READY')
print('SOURCE FILES:',len(hashes),'PPO + SFT REFERENCE HASHES: PASS')
print('TRAINING SEEDS:',SEED,'to',SEED+39)
print('PLANNED ATTEMPTS:',4*ROUNDS*8)
print('PERSISTED RUNNERS:',dest)
print('NO GPU USED | NO TRAINING | NO HISTORICAL FILES MODIFIED')
