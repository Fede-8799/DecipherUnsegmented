// Actions artifact v4 transport. Runtime token stays inside the action.
const fs = require("fs");
const path = require("path");
const { DefaultArtifactClient } = require(path.join(process.env.GOTHIC_NODE, "node_modules/@actions/artifact"));
const client = new DefaultArtifactClient();
const [cmd,key,location] = process.argv.slice(2);
const name = "gothic6-" + process.env.GITHUB_RUN_ID + "-" + process.env.GITHUB_RUN_ATTEMPT + "-" + key;
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
(async()=>{
  if(cmd==="send"){
    const result=await client.uploadArtifact(name,[location],path.dirname(location),{retentionDays:2,compressionLevel:0});
    if(!result.id) throw new Error("Missing artifact id: "+name);
    return;
  }
  if(cmd==="prune"){
    if(process.env.RANK!=="0" || process.env.MODE!=="distributed") throw new Error("Only distributed rank zero may prune");
    const keys=JSON.parse(key);
    if(!Array.isArray(keys)||keys.length>60||keys.some(k=>typeof k!=="string"||!/^s\d{4}-(g[1-5]|updated|block-initial)$/.test(k))) throw new Error("Refusing nontransport artifact name");
    const prefix="gothic6-"+process.env.GITHUB_RUN_ID+"-"+process.env.GITHUB_RUN_ATTEMPT+"-";
    let next=0,deleted=0,missing=0,failed=0;
    async function worker(){
      while(next<keys.length){
        const target=prefix+keys[next++];
        try{
          await client.deleteArtifact(target);
          deleted++;
        }catch(e){
          if(e.name==="ArtifactNotFoundError" || /no artifact found|unable to find an artifact|artifact .* not found/i.test(String(e))){
            missing++;
          }else{
            failed++;
            console.warn("GOTHIC_PRUNE_WARNING",target,String(e).slice(0,200));
          }
        }
      }
    }
    await Promise.all(Array.from({length:Math.min(4,keys.length)},worker));
    console.log("GOTHIC_PRUNE_RESULT",JSON.stringify({deleted,missing,failed}));
    if(failed) process.exitCode=1;
    return;
  }
  if(cmd!=="receive") throw new Error("Unknown exchange command");
  const deadline=Date.now()+35*60*1000;
  while(Date.now()<deadline){
    try{
      const r=await client.getArtifact(name);
      if(r.artifact.name!==name) throw new Error("Wrong artifact");
      await client.downloadArtifact(r.artifact.id,{path:location});
      if(!fs.statSync(path.join(location,"packet.pt")).isFile()) throw new Error("Missing packet");
      return;
    }catch(e){
      console.log("Waiting for "+name+": "+String(e).slice(0,240));
      await sleep(5000);
    }
  }
  throw new Error("Exchange timeout "+name);
})().catch(e=>{console.error(e);process.exit(1);});
