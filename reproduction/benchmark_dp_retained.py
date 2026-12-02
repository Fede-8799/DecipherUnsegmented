"""Second performance A/B: DP structure only, all modes use retained graphs."""
import argparse
from functools import lru_cache
from pathlib import Path
import torch
import benchmark_linear_b_10pct as bench

MODES = ("baseline", "plan", "indices", "buffers", "combined")
original_install = bench.install

@lru_cache(maxsize=128)
def transition_plan(mkl, mll, band, one2two):
    present = {(i,0) for i in range(mkl+1)}
    if not one2two:
        present.update((0,j) for j in range(mll+1))
    plan=[]
    for kl in range(1,mkl+1):
        for ll in range(max(kl-band,1),min(kl+band+1,mll+1)):
            flags=((kl-1,ll) in present,
                   not one2two and (kl,ll-1) in present,
                   one2two and (kl-1,ll-2) in present,
                   (kl-1,ll-1) in present)
            if any(flags):
                plan.append((kl,ll,flags))
                present.add((kl,ll))
    return tuple(plan)

def install(mode):
    original_install("retained")
    if mode=="baseline": return
    from mit2019.native import FlowExtractModel
    from xib.model import extract_model as m
    plan_on=mode in ("plan","combined")
    indices_on=mode in ("indices","combined")
    buffers_on=mode in ("buffers","combined")
    def matches(self,costs,viable_spans,vocab_lengths):
        nk=costs.sub.size('vocab')
        nl=viable_spans.starts.size('viable')
        mkl=costs.sub.size('length')
        mll=viable_spans.lengths.max().item()
        fs={}
        if m.g.one2two:
            fs[(0,0)]=m.get_zeros(nk,nl)
            with m.NoName(costs.sub):
                for i in range(1,mkl+1):
                    del_cost=costs.sub[:,i-1,m.DELETE_ID].unsqueeze(dim=-1)
                    fs[(i,0)]=fs[(i-1,0)]+del_cost
        else:
            for i in range(mkl+1):
                fs[(i,0)]=m.get_zeros(nk,nl).fill_(i*self.ins_del_cost)
            for j in range(mll+1):
                fs[(0,j)]=m.get_zeros(nk,nl).fill_(j*self.ins_del_cost)
        with m.NoName(costs.sub,costs.ins,viable_spans.unit_id_seqs):
            ids=viable_spans.unit_id_seqs
            cols=tuple(ids[:,j] for j in range(mll)) if indices_on else None
            def col(j): return cols[j] if cols is not None else ids[:,j]
            if plan_on:
                entries=transition_plan(mkl,mll,m.g.alignment_band,m.g.one2two)
            else:
                entries=((kl,ll,None) for kl in range(1,mkl+1)
                         for ll in range(max(kl-m.g.alignment_band,1),
                                         min(kl+m.g.alignment_band+1,mll+1)))
            for kl,ll,flags in entries:
                if flags is None and not indices_on:
                    self._update_fs(fs,costs,viable_spans,kl,ll)
                    continue
                if flags is None:
                    flags=((kl-1,ll) in fs,
                           not m.g.one2two and (kl,ll-1) in fs,
                           m.g.one2two and (kl-1,ll-2) in fs,
                           (kl-1,ll-1) in fs)
                transitions=[]
                if flags[0]:
                    d=costs.sub[:,kl-1,m.DELETE_ID].unsqueeze(dim=-1) if m.g.one2two else self.ins_del_cost
                    transitions.append(fs[(kl-1,ll)]+d)
                if flags[1]:
                    transitions.append(fs[(kl,ll-1)]+self.ins_del_cost)
                if flags[2]:
                    sub=costs.sub[:,kl-1,col(ll-2)]
                    ins=costs.ins[:,kl-1,col(ll-1)]
                    transitions.append(fs[(kl-1,ll-2)]+ins+sub)
                if flags[3]:
                    transitions.append(fs[(kl-1,ll-1)]+costs.sub[:,kl-1,col(ll-1)])
                if transitions:
                    all_s=torch.stack(transitions,dim=-1)
                    if m.g.use_softmin:
                        new_s=(m.nn.functional.softmin(all_s,dim=-1)*all_s).sum(dim=-1)
                    else:
                        new_s,_=all_s.min(dim=-1)
                    fs[(kl,ll)]=new_s
        missing=m.get_zeros(nk,nl).fill_(9999.9) if buffers_on else None
        f_lst=[]
        for i in range(mkl+1):
            for j in range(mll+1):
                if (i,j) not in fs:
                    fs[(i,j)]=missing if buffers_on else m.get_zeros(nk,nl).fill_(9999.9)
                f_lst.append(fs[(i,j)])
        f=torch.stack(f_lst,dim=0).view(mkl+1,mll+1,nk,nl)
        f.rename_('known_pos','lost_pos','vocab','viable')
        with m.NoName(f,viable_spans.lengths,vocab_lengths):
            idx_known=vocab_lengths.unsqueeze(dim=-1)
            idx_lost=viable_spans.lengths
            vocab_i=m.get_range(nk,2,0)
            viable_i=m.get_range(nl,2,1)
            nll=f[idx_known,idx_lost,vocab_i,viable_i]
            nll.rename_('vocab','viable')
        return m.Matches(-nll,f)
    FlowExtractModel._get_matches=matches

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES)
    for key in ("blind","checkpoint","out"):
        p.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    bench.install=install
    bench.MODES=MODES
    bench.__file__=__file__
    if a.mode: bench.worker(a)
    else: bench.orchestrate(a)
