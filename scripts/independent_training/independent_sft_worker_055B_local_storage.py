"""Independent ACE RL from common SFT. Reuses hash-verified training steps.
Only canonical reward enters training. CPU PLAPT; T4 actor and critics.
"""
from pathlib import Path
import sys, argparse, ast, random, gc, json, hashlib, time, importlib.metadata as md
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper
ROOT=Path('/content/drive/MyDrive/DrugGen_SAC_Thesis')
WORK=ROOT/'canonical_training_pilot_v1/runner_010'
ROOT_OUT=ROOT/'independent_sft_rl_v1'
sys.path.insert(0,str(WORK))
import common as cm
import numpy as np
from common import read, write, verify, hash_file, REF_SHA
p=argparse.ArgumentParser(); p.add_argument('--algo',required=True,choices=['PPO','SAC']); p.add_argument('--run',type=int,required=True,choices=range(1,6)); p.add_argument('--rounds',type=int,required=True,choices=range(1,17)); args=p.parse_args()
assert torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4'
DEVICE=torch.device('cuda:0')
protocol_path=verify(ROOT_OUT/'independent_training_protocol_024.json','a0a75fc6f00fcf6034f16b83af4ca59d16335a320145403c368e86f56685a238')
protocol=read(protocol_path); assert protocol['reward']=='CAN' and protocol['round_cap']==16
ready=cm.identity(); assert protocol['source_hashes']==ready['source_hashes']
verify(ROOT_OUT/'prepare_independent_sft_024.py',protocol['preflight_sha256'])
assert md.version('transformers')==protocol['transformers_version']
# CPU/GPU builds may differ in suffix; require identical release.
assert str(torch.__version__).split('+')[0]==protocol['torch_cpu_version'].split('+')[0]
run=protocol['runs'][args.run-1]; assert run['run_id']==args.run
SEED=run['init_seed']; SEEDS=run['rollout_seeds']; REPLAY_SEEDS=run['replay_seeds']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
BASE_DIR=Path(protocol['actor_initial_path']); BASE_SHA=REF_SHA
verify(BASE_DIR/'pytorch_model.bin',REF_SHA)
ref_dir=BASE_DIR
asset=protocol['guard_states']; fixed=torch.load(verify(Path(asset['path']),asset['sha256']),map_location='cpu',weights_only=True)
prompt_cpu=fixed['prompt']; prompt=prompt_cpu.unsqueeze(0).to(DEVICE); panel=fixed['panel']; dev=fixed['development_ids']
assert hashlib.sha256(prompt_cpu.numpy().tobytes()).hexdigest()=='abc16ee6aa014778ad0e16f04ff46478d65f9ea5c41b59920af37cefbdf5a2c3'
assert sum(map(len,dev))==769 and all(len(v)==64 for v in panel.values())
TOKDIR=ROOT/'checkpoints/ACE_SAC_v3_actor_pilot/tokenizer'
verify(TOKDIR/'tokenizer.json','65b45392d80c5422687b7da2a24f631cd179a302df8bcf26830ca7f4c52889ef')
tok=AutoTokenizer.from_pretrained(str(TOKDIR),local_files_only=True); assert len(tok)==53083 and tok.eos_token_id==0
OUT=Path('/content/independent_sft_rl_local_v1')/f'seed_{SEED}'/args.algo; OUT.mkdir(parents=True,exist_ok=True)
arm=args.algo+'_CAN'
plan={'protocol_sha256':hash_file(protocol_path),'worker_sha256':hash_file(Path(__file__)), 'algo':args.algo,'arm':arm,'run':run,'actor_sha256':REF_SHA,'torch_version':str(torch.__version__),'transformers_version':md.version('transformers'),'device':torch.cuda.get_device_name(0),'reward':'CAN'}
PLAN=OUT/'training_plan.json'
if PLAN.exists(): assert read(PLAN)==plan,'Existing run plan differs'
else: write(PLAN,plan)
PLAN_SHA=hash_file(PLAN)
print('INDEPENDENT PLAN LOCKED',PLAN_SHA,'SEED',SEED,flush=True)
contract=cm.load_reward()
def score(s,eos): return contract.both(s,eos)
def cpu(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu(v) for v in x)
    return x
def finite(*xs): assert all(torch.isfinite(x).all() for x in xs),'Nonfinite tensor'
sha=hash_file
# Exact source substitutions are checked; original source files are never modified.
def replace_once(src,old,new):
    assert src.count(old)==1, f'Source adaptation mismatch: {old[:80]}'
    return src.replace(old,new,1)
if args.algo=='PPO':
    OUT35=OUT; PLAN_SHA35=PLAN_SHA; BASE_SHA35=REF_SHA; sha35=hash_file; json35=write
    prompt35=prompt; tok35=tok; dev35=dev; SEEDS35={int(k):v for k,v in SEEDS.items()}
    BATCH35=8; LR35=1e-5; VALUE_LR35=1e-4; GAMMA35=.99; LAMBDA35=.95; TOPK35=50; TEMP35=1.2; MEAN_KL35=.003; Q95_KL35=.01; score35=score
    model35=GPT2LMHeadModel.from_pretrained(str(BASE_DIR),local_files_only=True,use_safetensors=False).float().to(DEVICE).eval().requires_grad_(False)
    model35.config.use_cache=False
    assert sum(p.numel() for p in model35.parameters())==126610176
    blocks35=model35.transformer.h[-2:]; base35={k:v.detach().cpu().clone() for k,v in blocks35.state_dict().items()}
    assert sum(p.numel() for p in blocks35.parameters())==14175744
    @torch.no_grad()
    def panel_logits35(seqs):
        x=pad_sequence(seqs,batch_first=True,padding_value=53081).to(DEVICE); m=(x!=53081).long()
        h=model35.transformer(input_ids=x,attention_mask=m,use_cache=False,return_dict=True).last_hidden_state
        return model35.lm_head(h[torch.arange(len(x),device=DEVICE),m.sum(-1)-1]).float().log_softmax(-1)
    panel35={label:[(seqs[i:i+8],panel_logits35(seqs[i:i+8]).cpu()) for i in range(0,len(seqs),8)] for label,seqs in panel.items()}
    @torch.no_grad()
    def ref_guard35():
        out={}
        for label,batches in panel35.items():
            vals=[]
            for seqs,old in batches:
                lp=panel_logits35(seqs); vals.extend((lp.exp()*(lp-old.to(DEVICE))).sum(-1).clamp_min(0).cpu().tolist())
            out[label]={'mean':float(np.mean(vals)),'q95':float(np.quantile(vals,.95))}
        return out
    src=(WORK/'ppo_steps.py').read_text()
    src=replace_once(src,'    accepted = (\n        safe35(local_audit)\n        and safe35(base_audit)\n    )','    reference_guard = ref_guard35()\n    accepted = (\n        safe35(local_audit)\n        and safe35(base_audit)\n        and all(x["mean"] <= MEAN_KL35 and x["q95"] <= Q95_KL35 for x in reference_guard.values())\n    )')
    src=replace_once(src,'        "base_development_drift": base_audit,','        "base_development_drift": base_audit,\n        "reference_guard": reference_guard,')
    exec(compile(src,'adapted_ppo_steps','exec'),globals()); runner=round35
else:
    nb=read(verify(ROOT/'source_backups/myThesis_online_sac_source_backup.ipynb','ec1596e0f1dc4779dba92eec7fce73f561eb939526e4d6f45fc438b9176d79eb'))
    source=''.join(nb['cells'][701]['source']); del nb
    assert hashlib.sha256(source.encode()).hexdigest()==protocol['qnet_source_sha256']
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='SemanticTokenQNetwork')
    ns={'torch':torch,'nn':nn,'F':F}; exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'verified_qnet','exec'),ns); QNet=ns['SemanticTokenQNetwork']
    initial=protocol['initial_critics'][args.run-1]; assert initial['seed']==SEED
    CRITIC_PATH=verify(Path(initial['path']),initial['sha256']); CRITIC_SHA=initial['sha256']
    state=torch.load(CRITIC_PATH,map_location='cpu',weights_only=True); assert state['init_seed']==SEED; del state
    LR=1e-5; ALPHA=.04996396228671074; GAMMA=.99; TAU=.005; TEMP=1.2; TOPK=50; NSTEP=8; PAD=53081; C_UPDATES=8; C_LR=1e-4; C_BATCH=8; A_BATCH=32; MEAN_LIMIT=.003; Q95_LIMIT=.01
    src=(WORK/'sac_steps.py').read_text()
    src=replace_once(src,'str(BASE_DIR),local_files_only=True)','str(BASE_DIR),local_files_only=True,use_safetensors=False)')
    src=replace_once(src,'rng=random.Random(REPLAY_SEED+r)','rng=random.Random(REPLAY_SEEDS[str(r)])')
    src=replace_once(src,"return {'updated':False,'eligible':0}","return {'updated':False,'eligible':0,'screened':len(records)}")
    src=replace_once(src,"accepted=bool(al['updated'] and safe(lg)","accepted=bool(safe(lg)")
    src=replace_once(src,"else: log['reason']='NO_ELIGIBLE_ACTOR_STATES' if not al['updated'] else 'KL_GUARD_STOP'","else: log['reason']='KL_GUARD_STOP'")
    exec(compile(src,'adapted_sac_steps','exec'),globals()); runner=run_round
print('COMMON SFT ACTOR LOADED; FRESH OPTIMIZERS AT ROUND 1',flush=True)
# Retain all actor snapshots and latest full checkpoint. Full checkpoint hashes
# remain in round logs as parent provenance even after older full files are pruned.
def snapshot(log):
    r=log['round']; ck=Path(log['checkpoint_path']); ap=OUT/f'{arm}_ACTOR_{r:02d}.pt'; mp=ap.with_suffix('.json')
    if mp.exists():
        m=read(mp); assert m['round']==r and m['full_checkpoint_sha256']==log['checkpoint_sha256'] and m['plan_sha256']==PLAN_SHA
        verify(ap,m['sha256']); return m
    verify(ck,log['checkpoint_sha256']); state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['plan_sha256']==PLAN_SHA and state['arm']==arm and state['round']==r
    payload={'arm':arm,'round':r,'init_seed':SEED,'plan_sha256':PLAN_SHA,'base_model_sha256':REF_SHA,'actor_blocks':state['actor_blocks']}
    tmp=ap.with_suffix('.tmp'); torch.save(payload,tmp); tmp.replace(ap)
    restored=torch.load(ap,map_location='cpu',weights_only=True); assert all(torch.equal(v,restored['actor_blocks'][k]) for k,v in payload['actor_blocks'].items())
    m={'round':r,'path':str(ap),'sha256':hash_file(ap),'full_checkpoint_sha256':log['checkpoint_sha256'],'plan_sha256':PLAN_SHA}; write(mp,m); return m
logs=[]; selected=None; start=time.perf_counter()
for r in range(1,args.rounds+1):
    lp=OUT/f'{arm}_ROUND_{r:02d}.json'
    if lp.exists():
        log=read(lp); assert log['plan_sha256']==PLAN_SHA and log['round']==r and log['arm']==arm
        print('RECOVERED LOG',r,flush=True)
    else:
        if r>1: verify(Path(logs[-1]['checkpoint_path']),logs[-1]['checkpoint_sha256'])
        log=runner(arm,r)
    logs.append(log)
    if not log['accepted']: break
    selected=snapshot(log)
    # Old full checkpoint is disposable only after new full and actor snapshot verified.
    if r>1:
        prev=logs[-2]; previous=Path(prev['checkpoint_path'])
        if previous.exists():
            verify(Path(log['checkpoint_path']),log['checkpoint_sha256']); snapshot(prev); verify(previous,prev['checkpoint_sha256']); pass
    print('ACCEPTED ROUND',r,'ACTOR SNAPSHOT',selected['sha256'],flush=True)
matched=sum(bool(x['accepted']) for x in logs)
if matched: verify(Path(logs[matched-1]['checkpoint_path']),logs[matched-1]['checkpoint_sha256'])
report={'status':'REQUESTED_ROUNDS_COMPLETE' if matched==args.rounds else 'GUARD_OR_NUMERICAL_STOP','algo':args.algo,'init_seed':SEED,'accepted_rounds':matched,'requested_rounds':args.rounds,'plan_sha256':PLAN_SHA,'selected_actor':selected,'actual_actor_updates':sum(bool(x.get('actor',{}).get('updated',True)) for x in logs if x['accepted']),'logs':logs,'elapsed_seconds':time.perf_counter()-start}
write(OUT/'training_report.json',report)
print('INDEPENDENT RUN REPORT',json.dumps(report),flush=True)
