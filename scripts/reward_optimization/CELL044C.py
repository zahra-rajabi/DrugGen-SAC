#!/usr/bin/env python3
"""CELL044C: 6000 authorized fresh GPU screening attempts; locked H reward scales; no training."""
import os
os.environ.pop('CUDA_VISIBLE_DEVICES',None)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import argparse,collections,copy,csv,gc,hashlib,io,json,math,re,sys,tempfile,time,traceback,types,zipfile,itertools,statistics,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
CAL_SHA='223ec75a8a73760cedc60c42e3097495810c1a11a334c625f9876bf560ec6b74'
B_SHA='b74fb0e5debaf85b059a0de35e908c717a08d1a47b5d45e81ebbe291933f6130'
LOCK_SHA='19c0fd93dd93de8e28c1bd02bc42023a4400c142ace2ba2abcc1bcca3fca8442'
PROPOSAL_SHA='9448d3ac4faf1f85fa6523223a9be8caa242cb7e6ac32ced919d7899270e81c2'
ARMS=[a+'_'+r for a in ('SAC','PPO') for r in ('BASE','R0','R8')]
RNG_ARMS=sorted(ARMS);SCOPES={'equal_six_arm':RNG_ARMS,'SAC_three_arm':RNG_ARMS[3:],'PPO_three_arm':RNG_ARMS[:3]}
K=20;N_RANDOM=1000;N_TIE=100;EPS=1e-12;RANK_SEED=42501
MET=['R0','plapt','qed','novelty','D_history','U_history'];EVAL=MET+['joint_Q50','min_Q50','diversity']
AUTH='کالیبراسیون را تأیید می‌کنم. بریم CELL044C و غربالگری ۶۰۰۰ تلاش مستقل روی GPU طبق پروتکل تثبیت‌شده. کد کامل قابل Resume را آماده کن. آموزش هنوز مجاز نیست.'
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def checked_zip(p,h):
    assert sha(p)==h,('Input hash mismatch',str(p));z=zipfile.ZipFile(p);assert z.testzip() is None
    hs=json.loads(z.read('output_sha256.json'));assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(hs)|{'output_sha256.json'}
    for n,v in hs.items():assert digest(z.read(n))==v,n
    return z

def unseal_bytes(b):
    x=json.loads(b);assert digest(enc(x['data']))==x['sha256'];return x['data']

def load_cal(p,proposal):
    with checked_zip(p,CAL_SHA) as z:
        src=z.read('CELL044B_GPU_RESUME.py');assert digest(src)==B_SHA
        b=types.ModuleType('calibration_verified');exec(compile(src,'CELL044B_GPU_RESUME.py','exec'),b.__dict__)
        lockbytes=z.read('calibration_lock.json');assert digest(lockbytes)==LOCK_SHA;lock=unseal_bytes(lockbytes);r=json.loads(z.read('report.json'))
        assert r['status']=='CELL044B_GPU_CALIBRATED_NOT_SELECTED_SCREEN_APPROVAL_PENDING' and r['attempts_completed']==r['attempts_started']==6000 and r['completed_panels']==60
        assert r['legacy_cpu_attempts']==1100 and r['gpu_attempts_completed']==4900 and r['optimizer_steps']==0
        assert r['original_cpu_files_unchanged'] and r['legacy_copies_byte_identical'] and r['input_files_unchanged'] and r['actor_digest_checked_at_each_completed_panel']
        assert not any(r[k] for k in ('training','training_authorized','screening_authorized','reward_selected'))
        assert lock['status']=='CALIBRATED_NOT_SELECTED' and not any(lock[k] for k in ('training_authorized','screening_authorized','reward_selected'))
        assert lock['protocol_sha256']==PROPOSAL_SHA and lock['source_sha256']==B_SHA and lock['identity']==r['journal_identity']
        assert lock['Q50']==r['targets_Q50'] and lock['Q75']==r['targets_Q75'] and r['scales']=={c['id']:c['S'] for c in lock['candidates']}
        assert digest(z.read('calibration_attempts.json'))==lock['calibration_attempts_sha256'] and digest(z.read('calibration_scored.csv'))==lock['calibration_scored_sha256']
        cal=unseal_bytes(z.read('calibration_attempts.json'));assert cal['identity']==lock['identity'] and len(cal['rows'])==6000
        assert digest(z.read('hardware_amendment.json'))==lock['hardware_amendment_sha256'];auditbytes=z.read('seed_audit.json')
    with checked_zip(proposal,PROPOSAL_SHA) as z:
        p=json.loads(z.read('protocol_review.json'));sched=list(csv.DictReader(io.StringIO(z.read('planned_attempts.csv').decode())))
    cp=b.schedule_rows(sched,p);assert [x['plan'] for x in cal['rows']]==cp
    for x in cal['rows']:assert x['actor_digest']==p['development']['actor_digests'][x['plan']['arm']]
    assert len(lock['candidates'])==8 and len(set(c['id'] for c in lock['candidates']))==8
    for orig,c in zip(p['reward']['candidates'],lock['candidates']):
        assert all(c[k]==orig[k] for k in ('id','alpha','beta','history_mode')) and c['status']=='CALIBRATED_NOT_SELECTED' and math.isfinite(c['S']) and c['S']>0
    assert all(math.isfinite(x) and x>0 for x in list(lock['Q50'].values())+list(lock['Q75'].values()))
    d=p['development'];assert d['rank_tie_seed']==RANK_SEED and d['arm_order_for_rng']==RNG_ARMS and d['arms']==ARMS and d['gate_detail']['total_gates']==27 and d['gate_detail']['tie_orders']==N_TIE
    plan=[]
    for x in sched:
        if x['phase']!='screen':continue
        assert x['training_seed']==x['sampler_mode']=='' and x['authorization']=='PLANNED_NOT_AUTHORIZED'
        plan.append(dict(phase='screen',arm=x['arm'],panel=int(x['panel']),attempt=int(x['attempt_in_panel']),seed=int(x['attempt_seed'])))
    assert plan==[dict(phase='screen',arm=a,panel=i,attempt=j,seed=4252000+(i-1)*100+j) for a in ARMS for i in range(1,11) for j in range(1,101)]
    assert d['screen_seeds']==[4252001,4253000] and not {x['seed'] for x in plan}&{int(x['attempt_seed']) for x in sched if x['phase']!='screen'}
    return b,lock,r,cal['rows'],p,plan,lockbytes,auditbytes,src

def screen_seed_audit(b,src,root,evidence,exp,out):
    # Same conservative literal scan as CELL044B, replacing ONLY its planned seed interval.
    f=out/'screen_seed_audit.json';ident=digest(enc({'source':sha(Path(__file__)),'calibration':CAL_SHA,'evidence':b.EV,'proposal':PROPOSAL_SHA,'range':[4252001,4253000]}))
    if f.exists():audit=b.unseal(f);assert audit['identity']==ident
    else:
        import ast
        tree=ast.parse(src.decode());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run_seed_audit')
        text=ast.get_source_segment(src.decode(),fn);assert text.count('4251001,4252001')==2
        ns=dict(b.__dict__);exec(compile(text.replace('4251001,4252001','4252001,4253001'),'screen_seed_audit','exec'),ns)
        with b.archive(exp/'CELL042EB_SCORER_VALIDATION_V3.zip',b.EB) as z:eb=z.read('CELL042EB.py').decode()
        audit=ns['run_seed_audit'](eb,evidence,root,exp);audit['identity']=ident;b.sealed(f,audit)
    assert not any(audit[k] for k in ('review_flags','skipped','drive_structured_flags','drive_structured_skips')),'Seed audit flags/skips; review before generation'
    return audit

def journal_class(b):
    class ScreenShards(b.Shards):
        def validate(self,x,row,prior):
            super().validate(x,row,prior);assert x['phase']=='screen' and row['hardware']==b.GPU_HARDWARE,'hardware or phase drift'
    return ScreenShards

def rewards(row,lock):
    m=row['metrics'];h=row['history_metrics'];result={}
    for c in lock['candidates']:
        if not m['valid']:v=0.
        else:
            B=(min(1,max(0,m['qed']/lock['Q75']['qed']))+min(1,max(0,m['novelty']/lock['Q75']['novelty'])))/2
            H=h['U'] if c['history_mode']=='repeat' else (h['U']+h['D'])/2
            v=c['S']*m['R0']*(1-c['beta']+c['beta']*B)*(1-c['alpha']+c['alpha']*H)
        assert math.isfinite(v) and v>=0;result[c['id']]=v
    return result

def evaluate(x,dist,idx):
    i,j=np.triu_indices(K,1);return np.column_stack([x[idx].mean(axis=1),dist[idx[:,i],idx[:,j]].mean(axis=1)])

def gate_arrays(a,b,c):
    pos={m:i for i,m in enumerate(EVAL)};out={}
    for m in ('joint_Q50','min_Q50'):
        v=a[:,pos[m]];t=np.maximum(b[:,pos[m]],c[:,pos[m]]);out[m]=(v,t,v-t,v>t+EPS)
    for m in ('R0','plapt'):
        v=a[:,pos[m]];t=.9*b[:,pos[m]];out[m]=(v,t,(v-t)/np.maximum(np.abs(t),EPS),v+EPS>=t)
    for m in ('qed','novelty','diversity'):
        v=a[:,pos[m]];t=c[:,pos[m]]-.05;out[m]=(v,t,v-t,v+EPS>=t)
    return out

def screen_analysis(df,lock):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    ids=['R0','R8']+[c['id'] for c in lock['candidates']];cids=ids[2:];v=df[df.valid].copy()
    assert set(v.arm)==set(ARMS) and np.isfinite(v[list(dict.fromkeys(MET+ids))].to_numpy()).all()
    rng=np.random.default_rng(RANK_SEED);fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    T=np.array([lock['Q50'][m] for m in ('R0','qed','novelty')]);assert (T>0).all()
    all_eval={};random_eval={};zero={};selected=[];arm_rows=[];reward_rows=[];canonical_rows=[];tie_rows=[];rand_rows=[];rank_indices={}
    for arm in RNG_ARMS:
        sa=v[v.arm==arm];u=sa.groupby('canonical_smiles',sort=True)[list(dict.fromkeys(MET+ids))].mean();n=len(u);assert n>=K,('Insufficient unique pool',arm,n)
        z=np.clip(u[['R0','qed','novelty']].to_numpy()/T,0,1);u['joint_Q50']=(z>=1-EPS).all(axis=1).astype(float);u['min_Q50']=z.min(axis=1);u['n_attempts']=sa.groupby('canonical_smiles').size();canonical_rows.append(u.reset_index().assign(arm=arm))
        fps=[]
        for sm in u.index:
            mol=Chem.MolFromSmiles(sm);assert mol is not None;fps.append(fpgen.GetFingerprint(mol))
        dist=1-np.array([DataStructs.BulkTanimotoSimilarity(fp,fps) for fp in fps]);x=u[EVAL[:-1]].to_numpy()
        ri=np.array([rng.choice(n,K,replace=False) for _ in range(N_RANDOM)]);rv=evaluate(x,dist,ri);random_eval[arm]=rv;rank_indices['random__'+arm]=ri
        ties=rng.random((N_TIE,n));rank_indices['tie_keys__'+arm]=ties;all_eval[arm]={};zero[arm]={}
        for method in ids:
            vals=u[method].to_numpy();rank=np.round(vals,12);ix=np.array([np.lexsort((tie,-rank))[:K] for tie in ties]);ev=evaluate(x,dist,ix);all_eval[arm][method]=ev;rank_indices[arm+'__'+method]=ix
            ar=sa[method].to_numpy();zero[arm][method]=float((ar==0).mean());cut=rank[ix[0,-1]]
            for j,i in enumerate(ix[0],1):selected.append({'arm':arm,'method':method,'rank':j,'canonical_smiles':u.index[i],'rank_score':vals[i],**{m:float(u.iloc[i][m]) for m in EVAL[:-1]}})
            arm_rows.append({'arm':arm,'method':method,'n_pool':n,'K':K,'cutoff_ties':int((rank==cut).sum()),'cutoff_ties_selected':int((rank[ix[0]]==cut).sum()),**dict(zip(EVAL,ev[0]))})
            for j,m in enumerate(EVAL):tie_rows.append({'arm':arm,'method':method,'metric':m,'min':ev[:,j].min(),'max':ev[:,j].max(),'mean':ev[:,j].mean()})
            reward_rows.append({'arm':arm,'method':method,'n_valid':len(ar),'zero_fraction':zero[arm][method],'mean':ar.mean(),'sd':ar.std(),'p95':np.quantile(ar,.95),'max':ar.max()})
    agg=[];gates=[];gate_detail=[];comparisons=[];pass_all={c:np.ones(N_TIE,bool) for c in cids};slack_all={c:np.full(N_TIE,np.inf) for c in cids};fail={c:[] for c in cids};primary_count={c:0 for c in cids}
    def addgate(cid,scope,g,observed,threshold,slack,passed):
        assert len(passed)==N_TIE and np.isfinite(slack).all();pass_all[cid]&=passed;slack_all[cid]=np.minimum(slack_all[cid],slack);primary_count[cid]+=int(passed[0])
        if not passed[0]:fail[cid].append(scope+':'+g)
        gates.append(dict(candidate=cid,scope=scope,gate=g,observed=float(observed[0]),threshold=float(threshold[0]),pass_primary=bool(passed[0]),tie_pass_fraction=float(passed.mean()),all_ties_pass=bool(passed.all()),worst_normalized_slack=float(slack.min())))
        for t in range(N_TIE):gate_detail.append(dict(candidate=cid,scope=scope,gate=g,tie_order=t+1,observed=observed[t],threshold=threshold[t],normalized_slack=slack[t],passed=passed[t]))
    for scope,arms in SCOPES.items():
        vals={m:np.mean([all_eval[a][m] for a in arms],axis=0) for m in ids};rv=np.mean([random_eval[a] for a in arms],axis=0);random_eval[scope]=rv
        for method,ev in vals.items():
            agg.append({'scope':scope,'method':method,**dict(zip(EVAL,ev[0]))})
            for j,m in enumerate(EVAL):comparisons.append({'scope':scope,'method':method,'metric':m,'observed':ev[0,j],'random_mean':rv[:,j].mean(),'delta_random':ev[0,j]-rv[:,j].mean(),'random_fraction_le_observed':float((rv[:,j]<=ev[0,j]+EPS).mean())})
            if method in cids:
                for g,arrays in gate_arrays(ev,vals['R0'],vals['R8']).items():addgate(method,scope,g,*arrays)
    for cid in cids:
        for arm in RNG_ARMS:
            ar=np.full(N_TIE,zero[arm][cid]);addgate(cid,arm,'zero_reward',ar,np.full(N_TIE,.1),.1-ar,ar<=.1+EPS)
    for scope,rv in random_eval.items():
        for j,m in enumerate(EVAL):rand_rows.append({'scope':scope,'metric':m,'mean':rv[:,j].mean(),'p025':np.quantile(rv[:,j],.025),'p975':np.quantile(rv[:,j],.975)})
    assert len(gates)==8*27 and len(gate_detail)==8*27*N_TIE
    summary=[dict(candidate=c,primary_gates_passed=primary_count[c],primary_gates_failed=27-primary_count[c],primary_failures=';'.join(fail[c]),tie_orders_all_27_pass=int(pass_all[c].sum()),eligible=bool(pass_all[c].all()),worst_normalized_slack=float(slack_all[c].min()),max_arm_zero_fraction=max(zero[a][c] for a in ARMS)) for c in cids]
    eligible=sorted([x for x in summary if x['eligible']],key=lambda x:(-x['worst_normalized_slack'],x['candidate']))
    tables={k:pd.DataFrame(v) for k,v in [('selected_structures',selected),('arm_metrics',arm_rows),('aggregate_metrics',agg),('random_reference',rand_rows),('random_comparison',comparisons),('tie_sensitivity',tie_rows),('reward_diagnostics',reward_rows),('gate_results',gates),('all_tie_gate_results',gate_detail),('candidate_summary',summary)]};tables['screen_canonical_scores']=pd.concat(canonical_rows,ignore_index=True)
    arrays={**rank_indices,**{'random_metrics__'+a:v for a,v in random_eval.items()},**{'metrics__'+a+'__'+m:v for a,t in all_eval.items() for m,v in t.items()}}
    return tables,arrays,summary,[x['candidate'] for x in eligible]

def finish(b,out,j,ctx,lock,calrows,r):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    assert len(j.rows)==6000
    records=[];panels=[]
    for row in j.rows:
        x=row['plan'];m=row['metrics'];h=row['history_metrics'] or {};rec={k:x[k] for k in ('arm','panel','attempt','seed')};rec.update({k:m[k] for k in ('canonical_smiles','valid','R0','R8','plapt','qed','novelty')});rec.update(raw_smiles=row['raw_smiles'],actor_device='cuda',termination=row['termination'],U_history=h.get('U'),D_history=h.get('D'),prior_count=h.get('count'),prehistory_sha256=row['prehistory_sha256'],posthistory_sha256=row['posthistory_sha256']);rec.update(rewards(row,lock));records.append(rec)
    df=pd.DataFrame(records);b.put_once(out/'screen_attempts.json',enc({'data':{'identity':j.identity,'rows':j.rows},'sha256':digest(enc({'identity':j.identity,'rows':j.rows}))}));b.put_once(out/'screen_scored.csv',df.to_csv(index=False).encode())
    for arm in ARMS:
        for panel in range(1,11):
            group=[x for x in j.rows if x['plan']['arm']==arm and x['plan']['panel']==panel];assert len(group)==100
            v=[x for x in group if x['metrics']['valid']];u={x['entry'][0]:set(x['entry'][1]) for x in v};ds=[1-(len(a&c)/len(a|c) if a|c else 1.) for a,c in itertools.combinations(u.values(),2)]
            rec=dict(arm=arm,panel=panel,actor_device='cuda',attempts=100,valid_count=len(v),unique_count=len(u),validity=len(v)/100,uniqueness=len(u)/len(v) if v else None,diversity_unique=statistics.mean(ds) if ds else None,eos_rate=sum(x['eos'] for x in group)/100)
            for k in ('R0','R8'):rec[k+'_mean_all']=statistics.mean(x['metrics'][k] for x in group)
            for k in ('plapt','qed','novelty'):rec[k+'_mean_valid']=statistics.mean(x['metrics'][k] for x in v) if v else None
            panels.append(rec)
    b.put_once(out/'panel_summary.csv',pd.DataFrame(panels).to_csv(index=False).encode())
    def scaffold(s):return MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s),includeChirality=False)
    with zipfile.ZipFile(io.BytesIO(ctx['historical_raw'])) as z:old=list(csv.DictReader(io.StringIO(z.read('all_scored_molecules.csv').decode())))
    assert len(old)==12000
    sets={'screen':{x['entry'][0] for x in j.rows if x['entry'] is not None},'calibration':{x['entry'][0] for x in calrows if x['entry'] is not None},'CELL039':{x['canonical_smiles'] for x in old if x['valid'].lower()=='true'}};ss={k:{scaffold(s) for s in v} for k,v in sets.items()}
    overlap={'canonical_counts':{k:len(v) for k,v in sets.items()},'scaffold_counts':{k:len(v) for k,v in ss.items()},'canonical_intersections':{a+'__'+c:len(sets[a]&sets[c]) for a,c in itertools.combinations(sets,2)},'scaffold_intersections':{a+'__'+c:len(ss[a]&ss[c]) for a,c in itertools.combinations(ss,2)},'empty_scaffold_counted_as_category':True,'structure_disjoint_claim':False}
    b.put_once(out/'overlap.json',enc(overlap));r['overlap']=overlap
    manifest={str(f.relative_to(out)):sha(f) for x in j.plan for f in j.paths(x)};assert len(manifest)==12000;b.put_once(out/'shard_manifest.json',enc(manifest))
    counts={a:df[(df.arm==a)&df.valid].canonical_smiles.nunique() for a in ARMS};r['unique_valid_per_arm']=counts
    if min(counts.values())<K:
        r.update(status='CELL044C_SCREENED_INSUFFICIENT_UNIQUE_STOP',eligible_candidates=[],recommended_candidate=None,decision='STOP: at least one arm has fewer than 20 unique valid structures; no gate substitution or further training.');return
    tables,arrays,summary,eligible=screen_analysis(df,lock)
    for name,table in tables.items():b.put_once(out/(name+'.csv'),table.to_csv(index=False).encode())
    # Deterministic arrays are auditable against rank indices and full tie-level tables.
    npz=out/'screen_rank_arrays.npz'
    if npz.exists():
        with np.load(npz,allow_pickle=False) as oldarr:assert set(oldarr.files)==set(arrays) and all(np.array_equal(oldarr[k],v) for k,v in arrays.items())
    else:
        buf=io.BytesIO();np.savez_compressed(buf,**arrays);b.put_once(npz,buf.getvalue())
    r.update(status='CELL044C_SCREENED_CANDIDATE_REVIEW_PENDING' if eligible else 'CELL044C_SCREENED_NO_ELIGIBLE_STOP',candidate_summary=summary,eligible_candidates=eligible,recommended_candidate=eligible[0] if eligible else None,decision='Review recommendation; separate explicit training authorization required.' if eligible else 'STOP: no candidate passed every gate in every tie order. No retuning or training.',gate_count=27,tie_orders=100,random_references_per_arm=1000)

def execute(root,out,r,max_panels):
    exp=root/'_REWARD_REDESIGN_EXPERIMENTS_V1';inputs=exp/'CELL044B_INPUTS_V1';calpath=exp/'CELL044B_CALIBRATION_GPU_V2.zip';proposal=inputs/'CELL043_PROTOCOL_REVIEW_V1.zip';evidence=inputs/'Reward_Redesign_Tables_Figures_Evidence_Updated.zip'
    b,lock,cr,calrows,p,plan,lockbytes,auditbytes,src=load_cal(calpath,proposal)
    assert sha(evidence)==b.EV
    assert not any((exp/d/'writer.lock').exists() for d in ('CELL044B_CALIBRATION_V1','CELL044B_CALIBRATION_GPU_V2'))
    g=b.gate_report(exp);assert cr['hardware']==b.GPU_HARDWARE and cr['versions']==g['versions']
    b.put_once(out/'calibration_lock.json',lockbytes);b.put_once(out/'seed_audit.json',auditbytes);b.put_once(out/'CELL044C.py',Path(__file__).read_bytes())
    amend={'status':'AUTHORIZED_SCREEN_ONLY','user_authorization_fa':AUTH,'protocol_sha256':PROPOSAL_SHA,'calibration_zip_sha256':CAL_SHA,'calibration_lock_sha256':LOCK_SHA,'calibration_hardware_amendment_sha256':lock['hardware_amendment_sha256'],'source_sha256':sha(Path(__file__)),'gpu_gate_sha256':b.GPU_GATE_SHA,'hardware':b.GPU_HARDWARE,'seed_range':[4252001,4253000],'budget':6000,'actor_allocation':{a:1000 for a in ARMS},'training_authorized':False,'reward_selected':False,'calibration_hardware_confounded':True,'limitations':['GPU fixed-prefix diagnostic does not prove universal equivalence to CPU.','Calibration mixed CPU/GPU; hardware confounded with actor/panel. Screen uniformly GPU.','Seed-disjoint, not necessarily structure-disjoint.','No automatic replacement of invalid or uncommitted attempts.']}
    b.put_once(out/'screen_authorization.json',enc(amend));b.put_once(out/'screen_schedule.json',enc(plan));audit=screen_seed_audit(b,src,root,evidence,exp,out);r['screen_seed_audit_summary']=audit
    ctx=b.setup(root,evidence,proposal,out,r);assert ctx['p']==p and r['versions']==cr['versions'] and r['encoder_loads']==cr['encoder_loads'] and r['encoder_pins']==cr['encoder_pins'];assert ctx['prompt'].device.type=='cpu'
    # The same pinned inference/scoring code is reused unchanged. No optimizer instantiated.
    r['pins'][str(calpath)]=CAL_SHA;r['pins'][str(exp/'CELL044B_GPU_CHECK_V2.zip')]=b.GPU_GATE_SHA
    identity=digest(enc({'source':sha(Path(__file__)),'calibration':CAL_SHA,'lock':LOCK_SHA,'authorization':sha(out/'screen_authorization.json'),'seed_audit':sha(out/'screen_seed_audit.json'),'pins':r['pins'],'versions':r['versions'],'encoder_loads':sorted(r['encoder_loads'],key=enc),'schedule':plan,'hardware':b.GPU_HARDWARE}))
    j=journal_class(b)(out,identity,plan);r.update(journal_identity=identity,resumed_completed_attempts=len(j.rows),hardware=b.GPU_HARDWARE,calibration_zip_sha256=CAL_SHA,calibration_lock_sha256=LOCK_SHA,targets_Q50=lock['Q50'],targets_Q75=lock['Q75'],scales={x['id']:x['S'] for x in lock['candidates']})
    assert all(x['actor_digest']==p['development']['actor_digests'][x['plan']['arm']] for x in j.rows)
    b.summarize(j,r);r['status']='CELL044C_RUNNING';b.atomic(out/'progress.json',r);print('RESUME verified:',len(j.rows),'/6000',flush=True)
    end=min(6000,((len(j.rows)//100)+max_panels)*100);a1=ctx['a1'];prompt=ctx['prompt'].to('cuda');tok=ctx['tok'];sc=ctx['sc'];gc.collect()
    import psutil
    process=psutil.Process()
    while len(j.rows)<end:
        x=plan[len(j.rows)];arm=x['arm'];alg,kind=arm.split('_');m=ctx['model_cls'].from_pretrained(str(ctx['paths'][alg]),local_files_only=True,use_safetensors=True).float().eval().requires_grad_(False)
        if kind!='BASE':
            e=ctx['plan']['checkpoint_selection'][arm];cp=torch.load(Path(e['path']),map_location='cpu',weights_only=True)
            for k in ('arm','round','plan_sha256','parent_sha256'):assert cp[k]==(arm if k=='arm' else e[k])
            m.transformer.h[-2:].load_state_dict(cp['actor_blocks'],strict=True);del cp
        before=a1.digest(m);assert before==ctx['man'][arm]['actor_digest'] and sum(v.numel() for v in m.parameters())==126610176
        assert getattr(m.config,'_attn_implementation',None)==g['attention_implementation'][arm]=='sdpa';m=m.to('cuda');assert all(v.device.type=='cuda' and v.dtype==torch.float32 and not v.requires_grad for v in m.parameters());assert a1.digest(m)==before
        shared=b.prefill(m,prompt);torch.cuda.synchronize();hd=b.cache_digest(shared)
        while len(j.rows)<end and plan[len(j.rows)]['arm']==arm:
            x=plan[len(j.rows)];pk=b.panelkey(x);prior=[v['entry'] for v in j.rows if b.panelkey(v['plan'])==pk and v['entry'] is not None];assert len(prior)<=x['attempt']-1
            assert not any((exp/d/'writer.lock').exists() for d in ('CELL044B_CALIBRATION_V1','CELL044B_CALIBRATION_GPU_V2'))
            j.start(x);print('START SCREEN',len(j.rows)+1,'/6000',b.key(x),x['seed'],flush=True);t=time.perf_counter()
            sampled,logits=b.sample(m,prompt,shared,x['seed'],ctx['warp'],clone=True);del logits;torch.cuda.synchronize();sample_s=time.perf_counter()-t;assert b.cache_digest(shared)==hd,'Prompt cache mutated'
            raw=tok.decode(sampled['ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False).strip();t=time.perf_counter();sc['score_cache'].clear();met,entry=ctx['score'](sc,raw,sampled['eos'],ctx['counts'],ctx['fps'],ctx['protocol'],ctx['gen']);entry=[entry[0],list(entry[1])] if entry is not None else None
            row={'identity':identity,'plan':x,**sampled,'raw_smiles':raw,'metrics':met,'entry':entry,'history_metrics':b.history(entry,prior),'prehistory_sha256':b.chain(prior),'posthistory_sha256':b.chain(prior+([entry] if entry is not None else [])),'termination':'EOS' if sampled['eos'] else 'length_cap','chemistry_status':'valid' if met['valid'] else ('invalid_smiles' if sampled['eos'] else 'length_cap'),'actor_digest':before,'shared_cache_unchanged':True,'sampling_seconds':sample_s,'scoring_seconds':time.perf_counter()-t,'rss_bytes':process.memory_info().rss,'hardware':dict(b.GPU_HARDWARE),'gpu_allocated_bytes':torch.cuda.memory_allocated()}
            if x['attempt']==100:assert a1.digest(m)==before,'Actor changed'
            j.commit(x,row,prior);print('COMMIT SCREEN',len(j.rows),'/6000',b.key(x),'tokens',len(row['ids']),'valid',met['valid'],flush=True)
            if x['attempt']==100:b.summarize(j,r);b.atomic(out/'progress.json',r);print('PANEL COMPLETE',pk,flush=True)
        assert a1.digest(m)==before;del m,shared;gc.collect();torch.cuda.empty_cache()
    for path,h in r['pins'].items():b.verify(Path(path),h)
    assert sc['verify_plapt_repo'](sc['repo']);assert sha(out/'calibration_lock.json')==LOCK_SHA
    b.summarize(j,r);r.update(input_files_unchanged=True,actor_digest_checked_at_each_completed_panel=True)
    if len(j.rows)<6000:r['status']='CELL044C_PAUSED_COMMITTED';return
    j2=journal_class(b)(out,identity,plan);assert j2.rows==j.rows;finish(b,out,j2,ctx,lock,calrows,r)

def publish(out):
    zp=Path(str(out)+'.zip');assert not zp.exists();names=sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in ('writer.lock','progress.json','output_sha256.json') and not p.name.endswith('.tmp'))
    hs={n:sha(out/n) for n in names};(out/'output_sha256.json').write_bytes(enc(hs));tmp=zp.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in names+['output_sha256.json']:z.write(out/n,n)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for n,h in hs.items():assert digest(z.read(n))==h
    os.replace(tmp,zp);print('FINAL ZIP',zp,sha(zp),flush=True)

def status(out):
    d=out/'attempts';s={str(f.relative_to(d)).removesuffix('.start.json') for f in d.rglob('*.start.json')};c={str(f.relative_to(d)).removesuffix('.commit.json') for f in d.rglob('*.commit.json')};return dict(started_markers=len(s),committed_markers=len(c),uncommitted_attempts=sorted(s-c),commits_without_start=sorted(c-s),writer_lock=(out/'writer.lock').read_text() if (out/'writer.lock').exists() else None,final_zip_exists=Path(str(out)+'.zip').exists(),counts_are_unverified_until_resume=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--max-panels',type=int,default=1);ap.add_argument('--authorize-6000-screen-attempts',action='store_true');ap.add_argument('--status',action='store_true');a=ap.parse_args();out=a.root/'_REWARD_REDESIGN_EXPERIMENTS_V1'/'CELL044C_SCREEN_GPU_V1';zp=Path(str(out)+'.zip')
    if a.status:print(json.dumps(status(out),indent=2));return 0
    assert a.authorize_6000_screen_attempts and 1<=a.max_panels<=60
    if zp.exists():
        with checked_zip(zp,sha(zp)) as z:
            rr=json.loads(z.read('report.json'));assert rr['attempts_completed']==6000 and rr['status'].startswith('CELL044C_SCREENED_') and rr['training_authorized'] is False and rr['reward_selected'] is False and digest(z.read('CELL044C.py'))==sha(Path(__file__)) and digest(z.read('calibration_lock.json'))==LOCK_SHA
        print('Existing final ZIP; no new attempts',zp,sha(zp));return 0
    out.mkdir(parents=True,exist_ok=True);lk=out/'writer.lock';assert not lk.exists(),'Existing writer lock; preserve and inspect status'
    import socket,uuid
    token=uuid.uuid4().hex;fd=os.open(lk,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,enc({'token':token,'host':socket.gethostname(),'pid':os.getpid()}));os.fsync(fd);os.close(fd)
    r=dict(status='CELL044C_BLOCKED',screening_authorized=True,attempt_budget=6000,training=False,training_authorized=False,optimizer_steps=0,reward_selected=False,final_evaluation_authorized=False,generation=False,new_molecule_attempts=0,seed_audit_exhaustive=False,calibration_hardware_confounded=True)
    try:
        execute(a.root,out,r,a.max_panels);(out/'report.json').write_bytes(enc(r))
        if r['status'].startswith('CELL044C_SCREENED_'):publish(out)
        print(json.dumps({k:v for k,v in r.items() if k not in ('pins','encoder_pins','encoder_loads','seed_audit_summary','screen_seed_audit_summary')},indent=2));return 0
    except Exception as e:
        c=status(out);r.update(status='CELL044C_BLOCKED',error=repr(e),**c);r.update(attempts_started=c['started_markers'],attempts_completed=c['committed_markers'],generation=bool(c['started_markers']),new_molecule_attempts=c['started_markers']);(out/'report.json').write_bytes(enc(r));traceback.print_exc();print('BLOCKED; preserve files. Do not retry an uncommitted attempt.');return 1
    finally:
        assert json.loads(lk.read_text())['token']==token;lk.unlink()
if __name__=='__main__':sys.exit(main())
