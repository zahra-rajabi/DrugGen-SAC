"""GPU pilot worker. Never imports historical full runners; only adapted training steps."""
from common import *
import argparse, ast, random, gc, zipfile, importlib.metadata as metadata
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

parser=argparse.ArgumentParser()
parser.add_argument('--algo',choices=['PPO','SAC'],required=True)
parser.add_argument('--rounds',type=int,choices=range(1,6),default=1)
args=parser.parse_args()
assert torch.cuda.is_available(), 'GPU unavailable'
DEVICE=torch.device('cuda:0')
ROOT_OUT=OUT
verified=identity()
contract=load_reward()  # Always CPU PLAPT, with same numeric controls.
# Same deterministic initialization; explicit independent generator per rollout in original code.
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
# Disable TF32, avoiding architecture-dependent near-tie differences when possible.
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

BASE_DIR=FREEZE/'actor'; BASE_SHA=SAC_SHA
CRITIC_PATH=verify(FREEZE/'critic_snapshot_latest.pt',CRITIC_SHA)
REPLAY=verify(EXP/'CELL019_EXPANDED_REPLAY_20261208_181328_328981/SAC_CONTROL_expanded_replay_v1.pt','1475bbc4d992e5f7f759c571def0d745839945a281aa820dddfb6de955dc39e1')
old=torch.load(REPLAY,map_location='cpu',weights_only=True)
assert len(old)==10066
prompt_cpu=old[0]['state_ids'].long().reshape(-1)[:486].clone()
assert hashlib.sha256(prompt_cpu.numpy().tobytes()).hexdigest()=='abc16ee6aa014778ad0e16f04ff46478d65f9ea5c41b59920af37cefbdf5a2c3'
prompt=prompt_cpu.unsqueeze(0).to(DEVICE)
TOKDIR=ROOT/'checkpoints/ACE_SAC_v3_actor_pilot/tokenizer'
verify(TOKDIR/'tokenizer.json','65b45392d80c5422687b7da2a24f631cd179a302df8bcf26830ca7f4c52889ef')
tok=AutoTokenizer.from_pretrained(str(TOKDIR),local_files_only=True)
assert len(tok)==53083 and tok.eos_token_id==0
if args.algo=='SAC':
    gp=read(verify(EXP/'CELL032B2B_MATCHED_SAC_ACTOR_V1/actor_plan.json','fd46e265285e4f633e8981dd8afb1489976006d1490d6a681ce6dbccdd6a3d1c'))
    panel={label:[old[i]['state_ids'].long().reshape(-1).clone() for i in gp[f'{label}_drift_indices']] for label in ['historical','expanded']}
    assert all(len(v)==64 for v in panel.values())
del old; gc.collect()
EVAL=verify(EXP/'CELL033A_MATCHED_DEVELOPMENT_EVALUATION_V1/Thesis_R8_Four_Model_Development_v1.zip','899f4949adaf8e001ee5d90bc9291d2923d303af2b13ef9b0ae922a8de8259a7')
with zipfile.ZipFile(EVAL) as z:
    ep=json.loads(z.read('evaluation_plan.json'))
    dev=[json.loads(z.read(f'raw_generations/{args.algo}_R0_{s}.json'))['generated_ids'] for s in ep['seeds']]
assert sum(map(len,dev))==(316 if args.algo=='SAC' else 453)
assert not set(ep['seeds']) & set(range(SEED,SEED+40))
ARMS=[args.algo+'_RAW',args.algo+'_CAN']
SEEDS={str(r):list(range(SEED+(r-1)*8,SEED+r*8)) for r in range(1,6)}
OUT=ROOT_OUT/'pilot_seed_183010001'/args.algo
OUT.mkdir(parents=True,exist_ok=True)
plan={'experiment':'TERMINAL_CANONICAL_REWARD_FOUR_ARM_PILOT','algo':args.algo,'arms':ARMS,'rounds':5,'rollouts_per_round':8,'seeds':SEEDS,'actor_sha256':SAC_SHA if args.algo=='SAC' else PPO_SHA,'critic_initial_sha256':CRITIC_SHA if args.algo=='SAC' else None,'reference_sha256':REF_SHA if args.algo=='SAC' else None,'source_hashes':verified['source_hashes'],'learning_rate':1e-5,'critic_or_value_lr':1e-4,'trainable_blocks':2,'top_k':50,'top_p':1.,'temperature':1.2,'max_new_tokens':128,'gamma':.99,'actor_updates_per_round':1,'critic_updates_per_round':8 if args.algo=='SAC' else None,'alpha':.04996396228671074 if args.algo=='SAC' else None,'n_step':8 if args.algo=='SAC' else None,'tau':.005 if args.algo=='SAC' else None,'rank_lambda':.25 if args.algo=='SAC' else None,'q_margin':.1 if args.algo=='SAC' else None,'kl_beta':1. if args.algo=='SAC' else None,'critic_batch_size':8 if args.algo=='SAC' else None,'actor_screen_batch':32 if args.algo=='SAC' else None,'gae_lambda':.95 if args.algo=='PPO' else None,'ppo_clip':.2 if args.algo=='PPO' else None,'initial_value_head':'ZERO' if args.algo=='PPO' else None,'mean_kl_guard':.003,'q95_kl_guard':.01,'replay_sampling_seed_base':REPLAY_SEED,'training_scope':'terminal reward only; original token sequences retained; no SFT retraining','torch_version':str(torch.__version__),'transformers_version':metadata.version('transformers'),'device':torch.cuda.get_device_name(0),'final_test_used':False}
PLAN=OUT/'training_plan.json'
if PLAN.exists(): assert read(PLAN)==plan,'Existing plan differs; STOP'
else: write(PLAN,plan)
PLAN_SHA=hash_file(PLAN)
print('PLAN LOCKED',PLAN_SHA, 'GPU',torch.cuda.get_device_name(0),flush=True)

def score(s,eos):
    # Calculate both reward modes for transparent logging; only the selected arm key enters the loss.
    return contract.both(s,eos)

def cpu(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu(v) for v in x)
    return x

def finite(*values): assert all(torch.isfinite(x).all() for x in values),'Nonfinite tensor'
sha=hash_file
if args.algo=='PPO':
    OUT35=OUT; PLAN_SHA35=PLAN_SHA; BASE_SHA35=PPO_SHA
    sha35=hash_file; json35=write; prompt35=prompt; tok35=tok; dev35=dev
    SEEDS35={int(k):v for k,v in SEEDS.items()}
    BATCH35=8; LR35=1e-5; VALUE_LR35=1e-4; GAMMA35=.99; LAMBDA35=.95
    TOPK35=50; TEMP35=1.2; MEAN_KL35=.003; Q95_KL35=.01
    score35=score
    model35=GPT2LMHeadModel.from_pretrained(str(MODELS/'ppo'),local_files_only=True).float().to(DEVICE).eval().requires_grad_(False)
    model35.config.use_cache=False
    assert sum(p.numel() for p in model35.parameters())==126610176
    blocks35=model35.transformer.h[-2:]; base35={k:v.detach().cpu().clone() for k,v in blocks35.state_dict().items()}
    assert sum(p.numel() for p in blocks35.parameters())==14175744
    exec(compile((WORK/'ppo_steps.py').read_text(),'ppo_steps.py','exec'),globals())
    runner=round35
else:
    nb=read(verify(ROOT/'source_backups/myThesis_online_sac_source_backup.ipynb','ec1596e0f1dc4779dba92eec7fce73f561eb939526e4d6f45fc438b9176d79eb'))
    src=''.join(nb['cells'][701]['source']); del nb
    assert hashlib.sha256(src.encode()).hexdigest()=='82261167e4b535b17c3e6ad15ccdc13ee3800021e491eaf543ace9b54377536d'
    node=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='SemanticTokenQNetwork')
    ns={'torch':torch,'nn':nn,'F':F}; exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'verified_qnet','exec'),ns); QNet=ns['SemanticTokenQNetwork']
    ref_dir=MODELS/'sft_reference'
    LR=1e-5; ALPHA=.04996396228671074; GAMMA=.99; TAU=.005
    TEMP=1.2; TOPK=50; NSTEP=8; PAD=53081
    C_UPDATES=8; C_LR=1e-4; C_BATCH=8; A_BATCH=32; MEAN_LIMIT=.003; Q95_LIMIT=.01
    exec(compile((WORK/'sac_steps.py').read_text(),'sac_steps.py','exec'),globals())
    runner=run_round
print('TRAINING WORKER READY:',args.algo,flush=True)
logs=[]; matched=0; start=time.perf_counter()
for r in range(1,args.rounds+1):
    pair=[runner(a,r) for a in ARMS]; logs.extend(pair)
    write(OUT/'pilot_training_logs.json',logs)
    if not all(x['accepted'] for x in pair):
        print('MATCHED GUARD STOP AT ROUND',r,flush=True); break
    matched=r
    print('MATCHED ACCEPTED ROUNDS',matched,flush=True)
report={'status':'PILOT_REQUESTED_ROUNDS_COMPLETE' if matched==args.rounds else 'MATCHED_GUARD_STOP','algo':args.algo,'matched_safe_rounds':matched,'requested_rounds':args.rounds,'planned_rounds':5,'plan_sha256':PLAN_SHA,'selected':{a:next(x for x in logs if x['arm']==a and x['round']==matched) for a in ARMS} if matched else {},'new_final_test_used':False,'elapsed_seconds':time.perf_counter()-start,'evaluation_required':True}
write(OUT/'pilot_training_report.json',report)
print('PILOT REPORT',json.dumps(report),flush=True)
