"""Combined 2019-inspired transfer, keeping TACL segmentation and IPA prior.
The original 2019 decoder is not present in TACL. The shared codebook and
flow-conditioned span likelihood are explicit adaptations, not reproductions.
"""
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def install_shared_inventory(flow_path=None):
    from xib.model.extract_model import ExtractModelV2
    from dev_misc import g
    init = ExtractModelV2.__init__
    known = ExtractModelV2.get_known_unit_emb
    match = ExtractModelV2._get_matches
    flow = json.loads(Path(flow_path).read_text()) if flow_path else {}
    def new_init(self, *a, **kw):
        init(self,*a,**kw)
        self.transfer_codebook = nn.Parameter(torch.empty(100,250))
        nn.init.xavier_uniform_(self.transfer_codebook)
        self.transfer_selector = nn.Linear(self.dim,100,bias=False)
        self.transfer_projection = nn.Linear(250,self.dim,bias=False)
    def new_known(self,vocab):
        original = known(self,vocab)
        v = original.rename(None)
        mixed = self.transfer_selector(v).softmax(-1) @ self.transfer_codebook
        residual = self.transfer_projection(mixed)
        # Preserve the IPA geometry with a residual rather than replacing it.
        result = F.normalize(v + residual,dim=-1)*g.emb_norm
        return result.rename(*original.names)
    def new_match(self,costs,spans,lengths):
        ret = match(self,costs,spans,lengths)
        if not self.training or not flow:
            return ret
        # Keys are frozen source glyph-ID tuples; values are target IPA IDs
        # predicted by the previous unlabeled iteration. Use a uniform floor
        # to prevent irreversible pruning. Native segmentation remains intact.
        ids = spans.unit_id_seqs.rename(None).tolist()
        lens = spans.lengths.rename(None).tolist()
        ll = ret.ll.rename(None)
        bias = torch.zeros_like(ll)
        vocab_size = ll.shape[0]
        for col,(seq,n) in enumerate(zip(ids,lens)):
            row = flow.get(",".join(map(str,seq[:n])))
            if row:
                total = sum(row.values())
                if total > 0:
                    assert total <= 1.000001
                    probs = ll.new_full((vocab_size,),(1.-0.9*total)/vocab_size)
                    for k,v in row.items():
                        if k == '__uniform__':
                            probs += 0.9*v/vocab_size
                        else:
                            probs[int(k)] += 0.9*v
                    bias[:,col] = (probs*vocab_size).log()
        ret.ll = torch.where(ll > -9999., ll + bias, ll).rename("vocab","viable")
        return ret
    ExtractModelV2.__init__ = new_init
    ExtractModelV2.get_known_unit_emb = new_known
    ExtractModelV2._get_matches = new_match
