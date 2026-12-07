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
