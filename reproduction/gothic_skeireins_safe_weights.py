"""Convert only the authenticated, self-contained model slice; do not load the original pickle."""
import hashlib,io,json,pickletools,sys,zipfile
from pathlib import Path

CKPT_SHA="7a635349e91430eaa6e9f3816c056dba8ed0af4f432fd07a24b653337638bc7b"
MODEL_PICKLE_SHA="263afe5acb7aa3f5ee065ffdd6e8f177f01eb14d96a0dd673bd8358599f67e32"
GLOBALS={"collections OrderedDict","torch FloatStorage","torch LongStorage","torch._utils _rebuild_tensor_v2"}

def sha(b): return hashlib.sha256(b).hexdigest()

def model_zip(b):
    assert len(b)<20_000_000 and sha(b)==CKPT_SHA
    assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()=="292f4ce35d3c61e8a2b71a37410ecb642645aec5"
    z=zipfile.ZipFile(io.BytesIO(b))
    p=z.read("checkpoint/data.pkl")
    assert p[:2]==b"\x80\x02"
    model=p[:2]+p[758:2024]+b"."
    assert sha(model)==MODEL_PICKLE_SHA
    ops=list(pickletools.genops(model))
    assert {a for o,a,_ in ops if o.name=="GLOBAL"}==GLOBALS
    assert not any(o.name in {"EXT1","EXT2","EXT4","STACK_GLOBAL","INST","OBJ","NEWOBJ","NEWOBJ_EX"} for o,a,_ in ops)
    pickletools.dis(model,out=io.StringIO())
    keys={a for op,a,_ in ops if op.name=="BINUNICODE" and a.isdecimal()}
    assert keys and keys<=set(map(str,range(64)))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as dest:
        dest.writestr("checkpoint/data.pkl",model)
        dest.writestr("checkpoint/version",z.read("checkpoint/version"))
        dest.writestr("checkpoint/byteorder","little")
        for k in sorted(keys):
            path="checkpoint/data/"+k
            assert z.getinfo(path).file_size<9_000_000
            dest.writestr(path,z.read(path))
    buf.seek(0)
    return buf,sorted(keys)

def clear_extensions(serialization):
    """Drop process-local user safe-global extensions; leave torch built-ins alone."""
    before=len(serialization.get_safe_globals())
    serialization.clear_safe_globals()
    assert serialization.get_safe_globals()==[], "Could not clear user safe-global extensions"
    return before

def test_clear_extensions():
    class Fixture:
        def __init__(self):
            self.registered=[object(),object()]
        def get_safe_globals(self):
            return list(self.registered)
        def clear_safe_globals(self):
            self.registered.clear()
    fixture=Fixture()
    assert clear_extensions(fixture)==2 and fixture.get_safe_globals()==[]
    assert clear_extensions(fixture)==0
    class Noop(Fixture):
        def clear_safe_globals(self):
            pass
    try:
        clear_extensions(Noop())
    except AssertionError:
        pass
    else:
        raise AssertionError("Failed clear must reject a pre-populated registry")
    print("SAFE_GLOBAL_REGRESSION_PASS")

SCHEDULE_KEYS=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper","context_weight","er","ins_del_cost")
COUNTER_KEYS=("round","total_step","check","eval","save")

def numeric_map(ops, start, end, keys, is_float):
    """Decode only a scalar dictionary from static pickle opcode metadata; execute nothing."""
    i=next(i for i,(op,v,_) in enumerate(ops) if op.name=="BINUNICODE" and v==start)
    j=next(j for j,(op,v,_) in enumerate(ops) if j>i and op.name=="BINUNICODE" and v==end)
    part=[(op.name,v) for op,v,_ in ops[i+1:j] if op.name not in {"BINPUT","LONG_BINPUT"}]
    assert part[:2]==[("EMPTY_DICT",None),("MARK",None)] and part[-1]==("SETITEMS",None)
    fields=part[2:-1]
    assert len(fields)==2*len(keys)
    value_ops={"BINFLOAT"} if is_float else {"BININT","BININT1","BININT2"}
    out={}
    for k,(kop,observed),(vop,value) in zip(keys,fields[0::2],fields[1::2]):
        assert (kop,observed)==("BINUNICODE",k) and vop in value_ops
        out[k]=value
    return out

def archived_evaluation(b):
    assert sha(b)==CKPT_SHA
    z=zipfile.ZipFile(io.BytesIO(b))
    ops=list(pickletools.genops(z.read("checkpoint/data.pkl")))
    schedule=numeric_map(ops,"schedule","counters",SCHEDULE_KEYS,True)
    counters=numeric_map(ops,"counters","rng",COUNTER_KEYS,False)
    assert counters["total_step"]==2600
    return {"checkpoint_sha256":CKPT_SHA,"schedule":schedule,"counters":counters,
            "extraction":"scalar pickle opcode metadata only; no deserialization of original archive"}

def convert(path,out):
    import numpy as np
    import torch
    assert torch.__version__.split("+")[0]=="2.14.1"
    removed=clear_extensions(torch.serialization)
    print("SAFE_GLOBAL_EXTENSIONS_CLEARED",removed,flush=True)
    original=path.read_bytes()
    buf,keys=model_zip(original)
    archived=archived_evaluation(original)
    assert not torch.serialization.get_unsafe_globals_in_checkpoint(buf)
    buf.seek(0)
    assert not torch.serialization.get_safe_globals()
    state=torch.load(buf,map_location="cpu",weights_only=True)
    assert type(state) is dict and all(isinstance(k,str) and type(v) is torch.Tensor for k,v in state.items())
    tensors={k:v.detach().cpu().numpy().copy(order="C") for k,v in state.items()}
    assert all(v.dtype in (np.dtype("float32"),np.dtype("int64")) and np.isfinite(v).all() for v in tensors.values())
    np.savez(out,**tensors)
    hashes={k:sha(v.tobytes()) for k,v in tensors.items()}
    with np.load(out,allow_pickle=False) as r:
        assert set(r.files)==set(tensors) and all(sha(r[k].tobytes())==h for k,h in hashes.items())
    out.with_suffix(".eval.json").write_text(json.dumps(archived,sort_keys=True)+"\n")
    print("ARCHIVED_EVAL_SCHEDULE",json.dumps(archived,sort_keys=True),flush=True)
    print("SAFE_MODEL_PASS",json.dumps({"tensor_sha256":hashes,"storage_members":keys,
           "full_checkpoint_sha256":CKPT_SHA,"isolated_pickle_sha256":MODEL_PICKLE_SHA},sort_keys=True))

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:
        test_clear_extensions()
    elif len(sys.argv)==3 and sys.argv[1]=="--static-only":
        _,keys=model_zip(Path(sys.argv[2]).read_bytes())
        print("SAFE_MODEL_STATIC_PASS", keys)
    else:
        convert(Path(sys.argv[1]),Path(sys.argv[2]))
