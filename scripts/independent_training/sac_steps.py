# C. Frozen reference, actor and guard helpers
actor=GPT2LMHeadModel.from_pretrained(str(BASE_DIR),local_files_only=True).float().to(DEVICE).eval().requires_grad_(False)
ref=GPT2LMHeadModel.from_pretrained(str(ref_dir),local_files_only=True,use_safetensors=False).float().to(DEVICE).eval().requires_grad_(False)
assert sum(p.numel() for p in actor.parameters())==126610176
blocks=actor.transformer.h[-2:]; base=cpu(blocks.state_dict()); base={k:v.clone() for k,v in base.items()}
assert sum(p.numel() for p in blocks.parameters())==14175744

def batch(seq, historical=False):
    x=pad_sequence(seq,batch_first=True,padding_value=PAD).to(DEVICE)
    if historical: mask=(x!=PAD).long()
    else: mask=(torch.arange(x.shape[1],device=DEVICE)[None,:]<torch.tensor([len(s) for s in seq],device=DEVICE)[:,None]).long()
    return x,mask

def hlast(model,x,mask):
    h=model.transformer(input_ids=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
    return h[torch.arange(len(x),device=DEVICE),mask.sum(-1)-1]

def last(model,x,mask): return model.lm_head(hlast(model,x,mask)).float()

def trajectory_logits(ids):
    seq=torch.cat([prompt,torch.tensor(ids,device=DEVICE).reshape(1,-1)],dim=1)
    h=actor.transformer(input_ids=seq[:,:-1],use_cache=False,return_dict=True).last_hidden_state[0,485:485+len(ids)]
    return actor.lm_head(h).float()

warper=TopKLogitsWarper(TOPK); histk=TopKLogitsWarper(9); histp=TopPLogitsWarper(.9)
def restricted(logits,historical=False):
    d=torch.zeros((len(logits),1),dtype=torch.long,device=DEVICE)
    s=histp(d,histk(d,logits)) if historical else warper(d,logits/TEMP)
    return s.double().softmax(-1)

def summary(values): return {'mean':float(np.mean(values)),'q95':float(np.quantile(values,.95))}
def safe(s): return s['mean']<=MEAN_LIMIT and s['q95']<=Q95_LIMIT
with torch.no_grad():
    base_dev=[trajectory_logits(ids).cpu() for ids in dev]
    guard={}
    for label,seq in panel.items():
        guard[label]=[]
        for start in range(0,len(seq),8):
            x,m=batch(seq[start:start+8],historical=True)
            guard[label].append((x,m,last(ref,x,m).log_softmax(-1)))

@torch.no_grad()
def ref_guard():
    out={}
    for label,batches in guard.items():
        vals=[]
        for x,m,rlp in batches:
            lp=last(actor,x,m).log_softmax(-1)
            vals.extend((lp.exp()*(lp-rlp)).sum(-1).clamp_min(0).cpu().tolist())
        out[label]=summary(vals)
    return out

@torch.no_grad()
def dev_guard(old_logits):
    kl=[]; th=[]; tw=[]; changes_h=changes_w=0
    for ids,old in zip(dev,old_logits):
        old=old.to(DEVICE); new=trajectory_logits(ids); a=old.double().log_softmax(-1); b=new.double().log_softmax(-1)
        kl.extend((a.exp()*(a-b)).sum(-1).clamp_min(0).cpu().tolist())
        p,q=restricted(old,True),restricted(new,True); th.extend((.5*(p-q).abs().sum(-1)).cpu().tolist()); changes_h+=int(((p>0)!=(q>0)).any(-1).sum())
        p,q=restricted(old),restricted(new); tw.extend((.5*(p-q).abs().sum(-1)).cpu().tolist()); changes_w+=int(((p>0)!=(q>0)).any(-1).sum())
    return {**summary(kl),'mean_historical_TV':float(np.mean(th)),'mean_wider_TV':float(np.mean(tw)),'historical_support_changes':changes_h,'wider_support_changes':changes_w}
assert all(safe(v) for v in ref_guard().values())
print('[C] Original actor and SFT guards PASS',flush=True)
# D. New online data, exact historical n-step return with explicit timeout terminal
@torch.no_grad()
def generate(seed):
    rng=torch.Generator(device=DEVICE).manual_seed(seed); seq=prompt.clone(); ids=[]
    for _ in range(128):
        h=actor.transformer(input_ids=seq,use_cache=False,return_dict=True).last_hidden_state[:,-1]
        logits=actor.lm_head(h).float()/TEMP; finite(logits)
        s=warper(seq,logits)[0]; support=torch.where(torch.isfinite(s))[0]; lp=s[support].log_softmax(-1)
        a=int(support[torch.multinomial(lp.exp(),1,generator=rng)].item()); ids.append(a)
        if a==0: break
        seq=torch.cat([seq,torch.tensor([[a]],device=DEVICE)],dim=1)
    eos=ids[-1]==0; smiles=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
    return {'seed':seed,'ids':ids,'eos':eos,'smiles':smiles,'metrics':score(smiles,eos)}

def transitions(item,key):
    ids=torch.tensor(item['ids'],dtype=torch.long); seq=torch.cat([prompt_cpu,ids]); T=len(ids); reward=float(item['metrics'][key]); result=[]
    for t in range(T):
        n=min(NSTEP,T-t); done=t+n==T
        result.append((seq[:486+t],int(ids[t]),seq[:486+t+n],n,done,GAMMA**(n-1)*reward if done else 0.))
    return result

def draw(pool,k,rng):
    assert len(pool)>0, 'Empty replay stratum'
    return rng.sample(pool,k) if len(pool)>=k else rng.choices(pool,k=k)

def top(logits):
    # Match the generation warper, including exact ties at the cutoff.
    scaled=logits/TEMP; finite(scaled)
    cut=scaled.topk(TOPK,dim=-1).values[:,-1:]
    k=int((scaled>=cut).sum(-1).max().item())
    v,i=scaled.topk(k,dim=-1); keep=v>=cut
    lp=v.masked_fill(~keep,float('-inf')).log_softmax(-1)
    return i,lp.masked_fill(~keep,0.),lp.exp(),keep

def afeature(ids): return ref.transformer.wte(ids).detach()

def critic_step(records,qs,targets,opt):
    s,a,ns_,n,done,reward=zip(*records); x,m=batch(list(s)); nx,nm=batch(list(ns_)); actions=torch.tensor(a,device=DEVICE)
    with torch.no_grad():
        sf=hlast(ref,x,m); af=afeature(actions); nf=hlast(ref,nx,nm); ids,lp,p,keep=top(last(actor,nx,nm)); naf=afeature(ids)
        tq=torch.minimum(targets[0](nf,naf),targets[1](nf,naf)); v=(p*(tq-ALPHA*lp)).sum(-1)
        y=torch.tensor(reward,device=DEVICE,dtype=torch.float32)+(1-torch.tensor(done,device=DEVICE,dtype=torch.float32))*GAMMA**torch.tensor(n,device=DEVICE,dtype=torch.float32)*v
        finite(y)
    q1,q2=qs[0](sf,af),qs[1](sf,af); loss=F.mse_loss(q1,y)+F.mse_loss(q2,y); finite(loss)
    opt.zero_grad(set_to_none=True); loss.backward(); g=torch.nn.utils.clip_grad_norm_([p for q in qs for p in q.parameters()],5.); finite(g); opt.step()
    with torch.no_grad():
        for q,t in zip(qs,targets):
            for a,b in zip(q.parameters(),t.parameters()): b.lerp_(a,TAU)
    return {'loss':float(loss.detach()),'td_mae':float((torch.minimum(q1,q2)-y).abs().mean().detach()),'grad_norm':float(g)}

def actor_step(records,qs,opt):
    x,m=batch([r[0] for r in records]); actor.requires_grad_(False); blocks.requires_grad_(True)
    with torch.no_grad(): sf=hlast(ref,x,m); rlp=last(ref,x,m).log_softmax(-1)
    logits=last(actor,x,m); ids,lp,p,keep=top(logits)
    with torch.no_grad():
        af=afeature(ids); q=torch.minimum(qs[0](sf,af),qs[1](sf,af)); v,pos=q.masked_fill(~keep,float('-inf')).topk(2,dim=-1); margin=v[:,0]-v[:,1]; eligible=margin>=.10
    if not eligible.any():
        actor.requires_grad_(False); return {'updated':False,'eligible':0}
    soft=(p*(ALPHA*lp-q)).sum(-1)[eligible].mean(); diff=lp.gather(1,pos[:,:1])[:,0]-lp.gather(1,pos[:,1:2])[:,0]
    rank=((margin[eligible]/.50).clamp(0,1)*F.softplus(-diff[eligible])).mean()
    full=logits.log_softmax(-1); kl=(full.exp()*(full-rlp)).sum(-1).mean(); loss=soft+.25*rank+kl; finite(loss)
    opt.zero_grad(set_to_none=True); loss.backward(); params=list(blocks.parameters()); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    g=torch.nn.utils.clip_grad_norm_(params,1.); finite(g); assert float(g)>0
    opt.step(); opt.zero_grad(set_to_none=True); actor.requires_grad_(False)
    return {'updated':True,'eligible':int(eligible.sum()),'screened':len(records),'loss':float(loss.detach()),'sac_loss':float(soft.detach()),'rank_loss':float(rank.detach()),'kl_loss':float(kl.detach()),'grad_norm':float(g)}
# E. One matched round, resume from saved weights AND optimizer states

def run_round(arm,r):
    ck=OUT/f'{arm}_ROUND_{r:02}.pt'; logp=OUT/f'{arm}_ROUND_{r:02}.json'
    if logp.exists():
        log=read(logp); assert log['plan_sha256']==PLAN_SHA and log['arm']==arm and log['round']==r
        if log['accepted']: verify(ck,log['checkpoint_sha256'])
        print('RECOVERED',arm,r,flush=True); return log
    actor.requires_grad_(False)
    qs=[QNet().to(DEVICE) for _ in range(2)]; targets=[QNet().to(DEVICE) for _ in range(2)]
    nets=qs+targets; keys=['critic1','critic2','target_critic1','target_critic2']
    if r==1:
        blocks.load_state_dict(base,strict=True); parent=CRITIC_SHA; state=torch.load(verify(CRITIC_PATH,parent),map_location='cpu',weights_only=True)
    else:
        prev=OUT/f'{arm}_ROUND_{r-1:02}.pt'; prevlog=read(OUT/f'{arm}_ROUND_{r-1:02}.json'); assert prevlog['accepted']; parent=prevlog['checkpoint_sha256']; state=torch.load(verify(prev,parent),map_location='cpu',weights_only=True)
        assert state['plan_sha256']==PLAN_SHA and state['arm']==arm and state['round']==r-1
        blocks.load_state_dict(state['actor_blocks'],strict=True)
    for q,k in zip(nets,keys): q.load_state_dict(state[k],strict=True); q.eval()
    for q in targets: q.requires_grad_(False)
    ao=torch.optim.AdamW(list(blocks.parameters()),lr=LR,weight_decay=0.)
    co=torch.optim.AdamW([p for q in qs for p in q.parameters()],lr=C_LR,weight_decay=0.)
    if r>1: ao.load_state_dict(state['actor_optimizer']); co.load_state_dict(state['critic_optimizer'])
    del state
    with torch.no_grad(): old_dev=[trajectory_logits(ids).cpu() for ids in dev]
    dr=OUT/'rollouts'/arm/f'{r:02}'; dr.mkdir(parents=True,exist_ok=True)
    current=[]
    for seed in SEEDS[str(r)]:
        p=dr/f'{seed}.json'
        if p.exists(): item=read(p); assert item['plan_sha256']==PLAN_SHA and item['parent_sha256']==parent and item['seed']==seed
        else: item=generate(seed); item.update(plan_sha256=PLAN_SHA,parent_sha256=parent); write(p,item)
        assert 1<=len(item['ids'])<=128 and 0 not in item['ids'][:-1] and item['eos']==(item['ids'][-1]==0)
        current.append(item); print(arm,r,seed,'valid',item['metrics']['valid'],'RAW',round(item['metrics']['RAW'],5),'CAN',round(item['metrics']['CAN'],5),flush=True)
    pool=[]
    for rr in range(1,r+1):
        expected_parent=CRITIC_SHA if rr==1 else read(OUT/f'{arm}_ROUND_{rr-1:02}.json')['checkpoint_sha256']
        for seed in SEEDS[str(rr)]:
            item=read(OUT/'rollouts'/arm/f'{rr:02}'/f'{seed}.json'); assert item['plan_sha256']==PLAN_SHA and item['parent_sha256']==expected_parent and item['seed']==seed
            pool.extend(transitions(item,arm.split('_')[1]))
    groups=[[i for i,t in enumerate(pool) if t[4] and t[3]==1],[i for i,t in enumerate(pool) if t[4] and t[3]>1],[i for i,t in enumerate(pool) if not t[4]]]
    rng=random.Random(REPLAY_SEED+r); c_logs=[]; schedule=[]
    for k in range(C_UPDATES):
        indices=sum([draw(g,n,rng) for g,n in zip(groups,[2,2,4])],[]); schedule.append(indices); c_logs.append(critic_step([pool[i] for i in indices],qs,targets,co))
    ai=draw(list(range(len(pool))),A_BATCH,rng); al=actor_step([pool[i] for i in ai],qs,ao)
    lg=dev_guard(old_dev); bg=dev_guard(base_dev); rg=ref_guard()
    accepted=bool(al['updated'] and safe(lg) and safe(bg) and all(safe(v) for v in rg.values()))
    valid=[x for x in current if x['metrics']['valid']]
    log={'arm':arm,'round':r,'plan_sha256':PLAN_SHA,'parent_sha256':parent,'accepted':accepted,'attempts':len(current),'valid_count':len(valid),'unique_count':len(set(x['metrics']['canonical_smiles'] for x in valid)),'token_count':sum(len(x['ids']) for x in current),'mean_RAW':float(np.mean([x['metrics']['RAW'] for x in current])),'mean_CAN':float(np.mean([x['metrics']['CAN'] for x in current])),'replay_records':len(pool),'critic_updates':len(c_logs),'critic_batch_indices':schedule,'critic_logs':c_logs,'actor_batch_indices':ai,'actor':al,'local_development_drift':lg,'base_development_drift':bg,'reference_guard':rg}
    if accepted:
        for net in [actor]+nets: assert all(torch.isfinite(p).all() for p in net.parameters())
        payload={'arm':arm,'round':r,'plan_sha256':PLAN_SHA,'parent_sha256':parent,'actor_blocks':cpu(blocks.state_dict()),**{k:cpu(q.state_dict()) for k,q in zip(keys,nets)},'actor_optimizer':cpu(ao.state_dict()),'critic_optimizer':cpu(co.state_dict())}
        tmp=ck.with_suffix('.tmp'); torch.save(payload,tmp); tmp.replace(ck)
        check=torch.load(ck,map_location='cpu',weights_only=True)
        assert all(torch.equal(v,check['actor_blocks'][k]) for k,v in payload['actor_blocks'].items()); del payload,check
        log['checkpoint_sha256']=sha(ck); log['checkpoint_path']=str(ck)
    else: log['reason']='NO_ELIGIBLE_ACTOR_STATES' if not al['updated'] else 'KL_GUARD_STOP'
    write(logp,log); print('ROUND RESULT',json.dumps(log),flush=True)
    del qs,targets,nets,ao,co,old_dev; gc.collect(); torch.cuda.empty_cache()
    return log

