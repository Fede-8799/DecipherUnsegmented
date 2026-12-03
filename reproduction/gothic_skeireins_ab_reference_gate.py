"""Verify same manifest/vocab/exact A candidate lists against successful blinded artifact."""
import hashlib,json,sys,zipfile
from pathlib import Path
PIN="9b306cfe053b4162610a9b51c5ac98680d2ac49f908d302d5122228c5d8771ae"
def read(z,name):
    members=[x for x in z.namelist() if x.rsplit("/",1)[-1]==name]
    assert len(members)==1 and z.getinfo(members[0]).file_size<3_000_000,(name,members)
    return json.loads(z.read(members[0]))
def check(prior,old_manifest,new,new_manifest):
    assert old_manifest==new_manifest and len(new_manifest["blind_chunks"])==44
    assert prior["checkpoint_step"]==new["checkpoint_step"]==2600
    assert prior["results_are_rankings_not_scores"] and new["results_are_rankings_not_scores"]
    assert prior["candidate_stems"]==new["candidate_stems"] and len(new["candidate_stems"])==633
    assert set(prior["blind_rankings"])==set(new["blind_rankings"])
    A0={i:value["A"] for i,value in prior["blind_rankings"].items()}
    A1={i:value["A"] for i,value in new["blind_rankings"].items()}
    assert A0==A1,"Prior A predictions changed"
    assert new["emitted_candidates"]["A"]==new["emitted_candidates"]["B"]==prior["emitted_candidates"]["A"]
    return hashlib.sha256(json.dumps(A0,sort_keys=True,separators=(",",":")).encode()).hexdigest()
if __name__=="__main__":
    z,out=map(Path,sys.argv[1:])
    assert z.stat().st_size<=150_000 and hashlib.sha256(z.read_bytes()).hexdigest()==PIN
    with zipfile.ZipFile(z) as f:
        old=read(f,"blind_rankings.json"); old_manifest=read(f,"blind_manifest.json")
    new=json.loads((out/"blind_rankings_AB.json").read_text())
    new_manifest=json.loads((out/"blind_manifest.json").read_text())
    A=check(old,old_manifest,new,new_manifest)
    result={"source_run":47156043321,"source_artifact":15755230236,"source_digest":PIN,
            "prior_A_fingerprint_sha256":A,"chunk_manifest_equal":True,"candidate_order_equal":True,"scored":False}
    (out/"blind_A_reference_gate.json").write_text(json.dumps(result,sort_keys=True)+"\n")
    print("SKEIREINS_AB_REFERENCE_GATE_PASS",json.dumps(result,sort_keys=True))
