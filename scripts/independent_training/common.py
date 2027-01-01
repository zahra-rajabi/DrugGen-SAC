"""Shared identity and scoring for supplementary terminal-reward pilot."""
from pathlib import Path
import hashlib, json, subprocess, sys, time, os
import numpy as np, pandas as pd
from canonical_reward import TerminalReward, approved_sets, hash_file, ACE_SHA, ONNX_SHA, PLAPT_COMMIT
ROOT=Path('/content/drive/MyDrive/DrugGen_SAC_Thesis')
OUT=ROOT/'canonical_training_pilot_v1'
WORK=Path(__file__).resolve().parent
EXP=ROOT/'_REWARD_REDESIGN_EXPERIMENTS_V1'
FREEZE=ROOT/'final_model_freeze/rank_lambda_high_frozen_v1'
MODELS=OUT/'verified_model_assets'
PPO_REV='81c03fe27f2a6601e5b09046a549c71701b4fb05'
PPO_SHA='75340db188e0c900a52f5ba5fbe56e103880c5a26a78c448df4e4a9e160ad089'
REF_REV='41de970b7d92d7c07ca26a86396f10d8347fabf1'
REF_SHA='a4908fbf5014758db5fc908edb391d2d51507279a837851c10f26523d1da0d62'
SAC_SHA='bf001cc3216a78dd51b3f9582ad2439ae7b9b217986641270b985af77353e09d'
CRITIC_SHA='44ff64a900cf18fd9339faa55d104b40f1e7940058eb6953538129d037013f55'
SEED=183010001
REPLAY_SEED=183020000
ROUNDS=5

def verify(p,sha):
    assert Path(p).is_file() and hash_file(p)==sha, f'Hash mismatch or missing file: {p}'
    return Path(p)

def write(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp'); temp.write_text(json.dumps(obj,indent=2,allow_nan=False)); temp.replace(p)

def read(p): return json.loads(Path(p).read_text())

def prepare_models():
    from huggingface_hub import snapshot_download
    MODELS.mkdir(parents=True,exist_ok=True)
    for name,rev,weight,sha in [('ppo',PPO_REV,'model.safetensors',PPO_SHA),('sft_reference',REF_REV,'pytorch_model.bin',REF_SHA)]:
        folder=MODELS/name
        if not (folder/weight).exists() or not (folder/'config.json').exists():
            print('Recovering pinned',name,flush=True)
            snapshot_download(repo_id='alimotahharynia/DrugGen',revision=rev,local_dir=str(folder),allow_patterns=[weight,'config.json'])
        verify(folder/weight,sha)
        config=read(folder/'config.json'); assert config['model_type']=='gpt2'
        print('VERIFIED',name,sha,flush=True)
    return {'ppo_weights':PPO_SHA,'ppo_revision':PPO_REV,'reference_weights':REF_SHA,'reference_revision':REF_REV,
            'ppo_config_sha':hash_file(MODELS/'ppo/config.json'),'reference_config_sha':hash_file(MODELS/'sft_reference/config.json')}

def identity():
    report=read(OUT/'cpu_preflight_report.json')
    assert report['status']=='CPU_PREFLIGHT_PASS' and report['critic_compatible'] and report['numeric_controls']==8
    for asset in report['assets']: verify(ROOT/asset['path'],asset['expected'])
    verified=read(OUT/'cpu_training_ready.json')
    assert verified['status']=='CPU_TRAINING_ASSETS_READY'
    for n,sha in verified['source_hashes'].items(): verify(WORK/n,sha)
    for name,weight,sha,config_key in [('ppo','model.safetensors',PPO_SHA,'ppo_config_sha'),('sft_reference','pytorch_model.bin',REF_SHA,'reference_config_sha')]:
        verify(MODELS/name/weight,sha); verify(MODELS/name/'config.json',verified['models'][config_key])
    return verified

def load_reward():
    from rdkit import rdBase
    assert rdBase.rdkitVersion=='2026.09.3', 'RDKit version differs from validated runtime'
    repo=Path('/content/PLAPT')
    if not repo.exists():
        subprocess.run(['git','clone','https://github.com/Bindwell/PLAPT.git',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout',PLAPT_COMMIT],check=True)
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PLAPT_COMMIT
    assert subprocess.run(['git','-C',str(repo),'diff','--quiet','HEAD','--','*.py']).returncode==0
    onnx=verify(repo/'models/affinity_predictor.onnx',ONNX_SHA)
    ace=(ROOT/'final_evaluation_protocol/ACE_P12821_sequence.txt').read_text().strip()
    assert hashlib.sha256(ace.encode()).hexdigest()==ACE_SHA
    sys.path.insert(0,str(repo)); from plapt import Plapt
    model=Plapt(prediction_module_path=str(onnx),device='cpu',cache_dir='/content/canonical_plapt_training_cache',use_tqdm=False)
    raw,can=approved_sets(ROOT); contract=TerminalReward(model,ace,raw,can)
    anchors={'C[C@H](CS)C(O)=O':4.792375564575195,'N[C@@H](CS)C(O)=O':5.2040557861328125}
    controls=pd.read_csv(WORK/'numeric_controls.csv')
    contract.direct_scores(list(anchors)+controls.smiles.tolist()+controls.canonical_smiles.tolist())
    for s,expected in anchors.items(): assert abs(contract.cache[s]-expected)<=1e-4
    for row in controls.itertuples(index=False):
        m=contract.both(row.smiles,True)
        assert m['canonical_smiles']==row.canonical_smiles and m['approved_raw_match']==bool(row.approved_exact_raw_match) and m['approved_canonical_match']==bool(row.approved_canonical_match)
        assert max(abs(m['RAW']-row.raw_raw),abs(m['CAN']-row.can_can),abs(m['raw_plapt']-row.plapt),abs(m['canonical_plapt']-row.canonical_plapt))<=1e-4
    print('PLAPT + 8 REAL REWARD CONTROLS PASS',flush=True)
    return contract
