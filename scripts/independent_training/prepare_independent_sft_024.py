"""CPU-only preflight for five matched, independent RL runs per algorithm.
Does not train, generate molecules, or import/execute historical training workers.
"""
from pathlib import Path
import sys, ast, hashlib, gc, json, zipfile, shutil, importlib.metadata as md
import torch
import torch.nn as nn
import torch.nn.functional as F

assert not torch.cuda.is_available(), 'Switch to CPU first'
ROOT=Path('/content/drive/MyDrive/DrugGen_SAC_Thesis')
OLD=ROOT/'canonical_training_pilot_v1'
RUNNER=OLD/'runner_010'
OUT=ROOT/'independent_sft_rl_v1'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(RUNNER))
import common as cm
assert Path(cm.__file__).resolve().parent==RUNNER.resolve()
ready=cm.identity()
from rdkit import rdBase
assert rdBase.rdkitVersion=='2026.09.3'
from transformers import GPT2LMHeadModel
from transformers import AutoTokenizer

# Fixed paired seeds: distinct training streams and a common held-out evaluation.
N=16; B=8
runs=[]
for i in range(5):
    start=183110001+1000*i
    replay_start=183120001+1000*i
    runs.append({'run_id':i+1,'init_seed':183100001+i,
      'rollout_seeds':{str(r):list(range(start+B*(r-1),start+B*r)) for r in range(1,N+1)},
      'replay_seeds':{str(r):replay_start+r-1 for r in range(1,N+1)}})
eval_seeds=list(range(183130001,183130101))
all_new=eval_seeds.copy()
for run in runs:
    all_new += [run['init_seed']]+[s for group in run['rollout_seeds'].values() for s in group]+list(run['replay_seeds'].values())
assert len(all_new)==len(set(all_new))
ext=cm.read(OLD/'extension_round20_v1/extension_ready.json')
prior=set(ready['train_rollout_seeds'])
for p in ext['training_plans'].values():
    prior.update(s for group in p['seeds'].values() for s in group)
    prior.update(p['replay_sampling_seed_base']+r for r in range(1,p['rounds']+1))
prior.update(ext['evaluation_seeds'])
prior.update(cm.read(OLD/'independent_evaluation_n100_v1/evaluation_plan.json')['seeds'])
assert not prior.intersection(all_new)
print('FIVE MATCHED TRAINING SEED STREAMS: PASS',flush=True)

# Read-only verified SFT actor. No final SAC or PPO actor is loaded.
ref=cm.MODELS/'sft_reference'
cm.verify(ref/'pytorch_model.bin',cm.REF_SHA)
cm.verify(ref/'config.json',ready['models']['reference_config_sha'])
model=GPT2LMHeadModel.from_pretrained(str(ref),local_files_only=True,use_safetensors=False).float().cpu().eval().requires_grad_(False)
assert sum(p.numel() for p in model.parameters())==126610176
blocks=model.transformer.h[-2:]
assert sum(p.numel() for p in blocks.parameters())==14175744
actor_bytes=sum(p.numel()*p.element_size() for p in blocks.parameters())
print('COMMON SFT ACTOR VERIFIED:',cm.REF_SHA,flush=True)

# Historical states are strictly read-only diagnostic inputs, not replay data.
replay=cm.verify(cm.EXP/'CELL019_EXPANDED_REPLAY_20261208_181328_328981/SAC_CONTROL_expanded_replay_v1.pt','1475bbc4d992e5f7f759c571def0d745839945a281aa820dddfb6de955dc39e1')
gp=cm.read(cm.verify(cm.EXP/'CELL032B2B_MATCHED_SAC_ACTOR_V1/actor_plan.json','fd46e265285e4f633e8981dd8afb1489976006d1490d6a681ce6dbccdd6a3d1c'))
old=torch.load(replay,map_location='cpu',weights_only=True)
assert len(old)==10066
prompt=old[0]['state_ids'].long().reshape(-1)[:486].clone()
assert hashlib.sha256(prompt.numpy().tobytes()).hexdigest()=='abc16ee6aa014778ad0e16f04ff46478d65f9ea5c41b59920af37cefbdf5a2c3'
panel={label:[old[i]['state_ids'].long().reshape(-1).clone() for i in gp[f'{label}_drift_indices']] for label in ('historical','expanded')}
assert all(len(v)==64 for v in panel.values())
del old;gc.collect()
TOKDIR=ROOT/'checkpoints/ACE_SAC_v3_actor_pilot/tokenizer'
cm.verify(TOKDIR/'tokenizer.json','65b45392d80c5422687b7da2a24f631cd179a302df8bcf26830ca7f4c52889ef')
tok=AutoTokenizer.from_pretrained(str(TOKDIR),local_files_only=True)
assert len(tok)==53083 and tok.eos_token_id==0
archive=cm.verify(cm.EXP/'CELL033A_MATCHED_DEVELOPMENT_EVALUATION_V1/Thesis_R8_Four_Model_Development_v1.zip','899f4949adaf8e001ee5d90bc9291d2923d303af2b13ef9b0ae922a8de8259a7')
with zipfile.ZipFile(archive) as z:
    ep=json.loads(z.read('evaluation_plan.json'))
    dev={a:[json.loads(z.read(f'raw_generations/{a}_R0_{s}.json'))['generated_ids'] for s in ep['seeds']] for a in ('PPO','SAC')}
assert sum(map(len,dev['PPO']))==453 and sum(map(len,dev['SAC']))==316
assert not set(ep['seeds']).intersection(all_new)

# Atomic persistence, verify rather than overwrite existing assets.
def same(a,b):
    if torch.is_tensor(a): return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict): return isinstance(b,dict) and set(a)==set(b) and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)): return isinstance(b,(list,tuple)) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def save_checked(p,payload):
    if not p.exists():
        tmp=p.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(p)
    assert same(payload,torch.load(p,map_location='cpu',weights_only=True)),f'Existing asset differs: {p}'
    return cm.hash_file(p)

guard_path=OUT/'fixed_guard_states.pt'
guard_sha=save_checked(guard_path,{'prompt':prompt,'panel':panel,'development_ids':dev['PPO']+dev['SAC']})
print('COMMON PROMPT AND FIXED DIAGNOSTIC STATES: PASS',flush=True)

# Extract the exact verified Q-network definition, not the historical weights.
nb_path=cm.verify(ROOT/'source_backups/myThesis_online_sac_source_backup.ipynb','ec1596e0f1dc4779dba92eec7fce73f561eb939526e4d6f45fc438b9176d79eb')
nb=cm.read(nb_path);src=''.join(nb['cells'][701]['source']);del nb
qsource_sha=hashlib.sha256(src.encode()).hexdigest()
assert qsource_sha=='82261167e4b535b17c3e6ad15ccdc13ee3800021e491eaf543ace9b54377536d'
node=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='SemanticTokenQNetwork')
ns={'torch':torch,'nn':nn,'F':F}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'verified_qnet','exec'),ns)
QNet=ns['SemanticTokenQNetwork']
with torch.inference_mode():
    x=prompt.unsqueeze(0)
    h=model.transformer(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,return_dict=True).last_hidden_state[:,-1]
    af=model.transformer.wte(torch.tensor([0],dtype=torch.long))
assert torch.isfinite(h).all() and torch.isfinite(af).all()

def tensor_digest(state):
    hh=hashlib.sha256()
    for key,v in sorted(state.items()):
        hh.update(key.encode());hh.update(str(v.dtype).encode());hh.update(str(tuple(v.shape)).encode())
        hh.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return hh.hexdigest()

critics=[]; fingerprints=[]
for run in runs:
    seed=run['init_seed']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        q1=QNet().cpu().eval();q2=QNet().cpu().eval()
    with torch.inference_mode():
        for q in (q1,q2):
            value=q(h,af)
            assert value.numel()==1 and torch.isfinite(value).all()
    s1={k:v.detach().clone() for k,v in q1.state_dict().items()}
    s2={k:v.detach().clone() for k,v in q2.state_dict().items()}
    d1,d2=tensor_digest(s1),tensor_digest(s2)
    assert d1!=d2
    fingerprints.extend([d1,d2])
    payload={'init_seed':seed,'critic1':s1,'critic2':s2,'target_critic1':{k:v.clone() for k,v in s1.items()},'target_critic2':{k:v.clone() for k,v in s2.items()}}
    path=OUT/f'initial_sac_critics_seed_{seed}.pt'
    sha=save_checked(path,payload)
    critics.append({'seed':seed,'path':str(path),'sha256':sha,'critic1_tensor_sha256':d1,'critic2_tensor_sha256':d2})
    print('FRESH SAC TWIN CRITICS VERIFIED:',seed,flush=True)
    del q1,q2,s1,s2,payload
assert len(set(fingerprints))==10

# Persist the preflight source and design. GPU worker is not yet installed.
source=Path(__file__).resolve();dest=OUT/'prepare_independent_sft_024.py'
if not dest.exists(): shutil.copy2(source,dest)
cm.verify(dest,cm.hash_file(source))
plan={'experiment':'MATCHED_INDEPENDENT_ACE_RL_FROM_COMMON_SFT_V1','status':'CPU_SFT_SEED_ASSETS_READY',
 'target':'ACE_P12821','algorithms':['PPO','SAC'],'runs':runs,'evaluation_seeds':eval_seeds,
 'actor_initial_sha256':cm.REF_SHA,'actor_initial_path':str(ref),'actor_trainable_blocks':2,
 'critic_initialization':'fresh independent twin Q networks per SAC seed; targets exact initial copies',
 'initial_critics':critics,'ppo_initial_value_head':'ZERO','optimizers':'fresh per run','replay':'empty at start; only new online experience',
 'guard_states':{'path':str(guard_path),'sha256':guard_sha,'usage':'diagnostics only; never training transitions'},
 'reward':'CAN','round_cap':N,'rollouts_per_round':B,'training_attempt_cap':2*5*N*B,
 'actor_lr':1e-5,'critic_or_value_lr':1e-4,'weight_decay':0.,'gamma':.99,
 'train_sampling':{'top_k':50,'top_p':1.,'temperature':1.2,'max_new_tokens':128},
 'evaluation_sampling':{'top_k':9,'top_p':.9,'temperature':1.,'max_new_tokens':128},
 'ppo':{'gae_lambda':.95,'clip':.2,'actor_updates_per_round':1},
 'sac':{'alpha':.04996396228671074,'tau':.005,'n_step':8,'rank_lambda':.25,'q_margin':.1,'kl_beta':1.,'critic_steps_per_round':8,'critic_batch_size':8,'actor_screen_batch':32,'actor_updates_per_round_cap':1,'no_eligible_actor_states':'skip actor update and record; continue critic learning subject to guards'},
 'guards':{'mean_kl_max':.003,'q95_kl_max':.01,'common_sft_reference_panel':True,'common_development_sequences':True,'ppo_ratio_replay_check':True,'stop_on_guard_violation':True},
 'endpoint':'minimum accepted round across all ten runs, including round 0 if necessary; report guard stops and actual actor updates; no reward-based selection',
 'checkpoint_storage':'keep actor-only snapshot at each accepted round and latest full resumable checkpoint for each run; preserve original experiments',
 'scope':'ACE-only budget-limited RL fine-tuning from pretrained SFT; not full historical training or canonical SFT retraining',
 'source_hashes':ready['source_hashes'],'qnet_source_sha256':qsource_sha,'preflight_sha256':cm.hash_file(dest),
 'torch_cpu_version':str(torch.__version__),'transformers_version':md.version('transformers'),'rdkit_version':rdBase.rdkitVersion,
 'training_started':False}
# Record the experimental design, do not claim a GPU implementation was tested.
plan_path=OUT/'independent_training_protocol_024.json'
if plan_path.exists(): assert cm.read(plan_path)==plan,'Existing protocol differs; STOP'
else: cm.write(plan_path,plan)
print('PROTOCOL SHA256:',cm.hash_file(plan_path))
print('TRAINING SEEDS:',[x['init_seed'] for x in runs])
print('MAX TRAINING ATTEMPTS:',plan['training_attempt_cap'])
print('EVALUATION ATTEMPTS:',10*len(eval_seeds))
print('ACTOR SNAPSHOTS UPPER-BOUND GiB:',round(10*N*actor_bytes/1024**3,3))
print('STATUS: CPU_SFT_SEED_ASSETS_READY')
print('NO TRAINING | NO GENERATION | NO GPU | ORIGINAL EXPERIMENTS UNCHANGED',flush=True)
