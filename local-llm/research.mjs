// Wait for the native continuation lifecycle after the slash-command kickoff.
// CLI --print can dispose while an extension-scheduled run is still starting.
import { createAgentSession, ModelRuntime, SessionManager } from '@earendil-works/pi-coding-agent';
import fs from 'node:fs';
import path from 'node:path';
const cwd=process.cwd();
const agentDir=process.env.PI_CODING_AGENT_DIR || '/state/agent';
const sessionDir=path.join(agentDir,'research-sessions');fs.mkdirSync(sessionDir,{recursive:true});
const modelRuntime=await ModelRuntime.create({modelsPath:path.join(agentDir,'models.json'),authPath:path.join(agentDir,'auth.json'),allowModelNetwork:false});
const model=modelRuntime.getModel('local','glimmer-local');
if (!model) throw new Error('local/glimmer-local not found');
const {session,extensionsResult}=await createAgentSession({cwd,agentDir,modelRuntime,model,
  sessionManager:SessionManager.continueRecent(cwd,sessionDir)});
if (extensionsResult.errors.length) throw new Error(JSON.stringify(extensionsResult.errors));
let failed=false;
session.subscribe(event=>{
  if(event.type==='tool_execution_start') console.log('TOOL',event.toolName,JSON.stringify(event.args));
  if(event.type==='tool_execution_end') console.log('RESULT',event.toolName,JSON.stringify(event.result));
  if(event.type==='message_end' && event.message.role==='assistant' && event.message.stopReason==='error') failed=true;
});
try {
  await session.bindExtensions({mode:'print',onError:err=>{failed=true;console.error(err);}});
  await session.prompt('/autoresearch resume');
  // sendUserMessage() schedules the extension kickoff; let it start before waiting.
  await new Promise(resolve=>setImmediate(resolve));
  await session.waitForIdle();
  console.log(session.getLastAssistantText() || 'Autoresearch is paused or budget reached.');
  if(failed) process.exitCode=1;
} finally { session.dispose(); }
