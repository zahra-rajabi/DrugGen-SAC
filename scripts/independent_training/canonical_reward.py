"""Terminal molecular reward; no alteration of trajectory token IDs."""
from pathlib import Path
from hashlib import sha256
import math
from rdkit import Chem, rdBase

RAW_SHA = '1d27e30a8c6148109ff6f069d9d885973d64d76cf8749069e42792edb0972326'
CAN_SHA = 'a9a3517ad3eabed8dc6545c0c8dc0b80c955ed507162904424396865a0bf9800'
ACE_SHA = '9b90c234c007ae25d011f573a0deccfd96ca908b193a043413120f802384f402'
ONNX_SHA = 'bbb242b307274215e542bae5cd524f81d06e6f1102b4cc0cf31042e2a601509c'
PLAPT_COMMIT = 'ebc63918773734d23707d4a220b239c36a942630'

def hash_file(path):
    h = sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def canonical(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

def approved_sets(root):
    folder = Path(root)/'final_comparison/ACE_SAC_vs_PPO_matched_v1/approved_reference_v1'
    raw = folder/'approved_raw_smiles_1631_FROZEN.txt'
    can = folder/'approved_canonical_smiles_1631_FROZEN.txt'
    assert hash_file(raw) == RAW_SHA, 'Approved raw reference mismatch'
    assert hash_file(can) == CAN_SHA, 'Approved canonical reference mismatch'
    r = set(raw.read_text().splitlines())
    c = set(can.read_text().splitlines())
    assert len(r)==len(c)==1631
    assert {canonical(s) for s in r}==c, 'RDKit canonical reference changed'
    return r,c

class TerminalReward:
    def __init__(self, plapt_model, ace_sequence, raw_set, canonical_set):
        assert sha256(ace_sequence.encode()).hexdigest()==ACE_SHA
        self.model=plapt_model
        self.seq=ace_sequence
        self.raw_set=raw_set
        self.can_set=canonical_set
        self.cache={}

    def direct_scores(self, strings):
        # Exact input strings; canonical equivalence alone never authorizes a cache hit.
        missing=list(dict.fromkeys(s for s in strings if s not in self.cache))
        if missing:
            result=self.model.score_candidates(target_protein=self.seq,
                mol_smiles=missing,mol_batch_size=16,affinity_batch_size=128)
            assert len(result)==len(missing)
            for s,item in zip(missing,result):
                v=float(item['neg_log10_affinity_M'])
                assert math.isfinite(v), 'Nonfinite PLAPT score'
                self.cache[s]=v
        return [self.cache[s] for s in strings]

    def score(self, smiles, eos, mode):
        assert mode in ('RAW','CAN')
        c=canonical(smiles) if eos else None
        if c is None:
            return {'valid':False,'canonical_smiles':None,'plapt':None,
                'approved_raw_match':False,'approved_canonical_match':False,
                'plapt_input':None,'reward_mode':mode,'reward':0.0}
        raw_match=smiles in self.raw_set
        can_match=c in self.can_set
        s=smiles if mode=='RAW' else c
        p=self.direct_scores([s])[0]
        match=raw_match if mode=='RAW' else can_match
        return {'valid':True,'canonical_smiles':c,'plapt':p,
            'approved_raw_match':raw_match,'approved_canonical_match':can_match,
            'plapt_input':s,'reward_mode':mode,'reward':p*(.7 if match else 1.)}

    def both(self, smiles, eos):
        r=self.score(smiles,eos,'RAW');c=self.score(smiles,eos,'CAN')
        assert r['valid']==c['valid']
        return {'valid':r['valid'],'canonical_smiles':r['canonical_smiles'],
            'raw_plapt':r['plapt'],'canonical_plapt':c['plapt'],
            'approved_raw_match':r['approved_raw_match'],
            'approved_canonical_match':r['approved_canonical_match'],
            'RAW':r['reward'],'CAN':c['reward']}
