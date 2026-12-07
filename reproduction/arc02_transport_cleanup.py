"""ARC-02 only: retire transport packets behind all five followers."""
import json, os, re, subprocess, time, sys
from collections import defaultdict
from urllib.request import Request,urlopen
from urllib.error import HTTPError
REPO="Fede-8799/DecipherUnsegmented"
RUN=47851779457
SHA="7ee45d8b90f69356c548b38f8baaa380e4015a87"
API=f"repos/{REPO}/actions/runs/{RUN}"
KEEP=10
PAT=re.compile(rf"gothic6-{RUN}-(\d+)-s(\d+)-(g[1-5]|updated)\Z")
def get(path,paginate=False):
    args=["gh","api",path]
    if paginate: args+=["--paginate","--slurp"]
    return json.loads(subprocess.check_output(args,text=True))
def delete(artifact_id):
    url=f"https://api.github.com/repos/{REPO}/actions/artifacts/{artifact_id}"
    req=Request(url,method="DELETE",headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    try:
        with urlopen(req,timeout=30) as response:
            if response.status!=204: raise RuntimeError(f"Unexpected HTTP {response.status}")
        return True
    except HTTPError as e:
        if e.code==404: return False
        if e.code in (403,429):
            print("DELETE_THROTTLED",e.code,flush=True)
            time.sleep(max(60,int(e.headers.get("Retry-After","60"))))
            return False
        raise
def sweep():
    run=get(API)
    assert run["id"]==RUN and run["head_sha"]==SHA and run["path"]==".github/workflows/gothic-six-host-long.yml"
    attempt=run["run_attempt"]
    artifacts={x["id"]:x for page in get(API+"/artifacts?per_page=100",True) for x in page["artifacts"]}
    frontier=defaultdict(int)
    packets=[]
    for a in artifacts.values():
        m=PAT.fullmatch(a["name"])
        if not m or int(m[1])!=attempt or a["expired"]: continue
        step=int(m[2]);kind=m[3]
        packets.append((step,kind,a))
        frontier[kind]=max(frontier[kind],step)
    # g[r](k) proves follower r received updated(k-1) before computing k.
    # updated(k) proves rank zero received all gradients for k.
    # Keep an additional 10-step buffer, never touch block-initial or durable artifacts.
    safe=max(0,min(frontier["updated"],*(frontier[f"g{r}"]-1 for r in range(1,6)))-KEEP)
    if run["status"]=="completed" and run["conclusion"]=="success": safe=4200
    victims=sorted((x for x in packets if x[0]<=safe),key=lambda x:(x[0],x[1]))
    print("ARC02_CLEANUP_PLAN",json.dumps(dict(attempt=attempt,frontier=frontier,safe_through=safe,eligible=len(victims),status=run["status"])),flush=True)
    removed=0;size=0
    for step,kind,a in victims[:600]:
        if delete(a["id"]): removed+=1;size+=a["size_in_bytes"]
        time.sleep(.9)
    print("ARC02_CLEANUP_RESULT",json.dumps(dict(removed=removed,bytes=size,safe_through=safe)),flush=True)
    return run["status"]=="completed" and len(victims)<=600
if __name__=="__main__":
    deadline=time.monotonic()+int(os.getenv("CLEANUP_MINUTES","315"))*60
    while time.monotonic()<deadline:
        try:
            if sweep(): sys.exit(0)
        except (OSError,subprocess.CalledProcessError,HTTPError) as e:
            print("ARC02_CLEANUP_RETRY",str(e)[:250],flush=True)
        time.sleep(120)
