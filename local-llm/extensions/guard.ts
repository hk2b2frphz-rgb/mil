import fs from 'node:fs';
import path from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';
// Container read-only mounts enforce file protection. This guard fixes the
// experiment tool contract and prevents accidental metric/budget changes.
export default function(pi: ExtensionAPI) {
  pi.on('tool_call', async (event, ctx) => {
    const input = event.input as Record<string, unknown>;
    if (event.toolName === 'experiment') {
      const auto=path.join(ctx.cwd,'.auto');
      const config=JSON.parse(fs.readFileSync(path.join(auto,'config.json'),'utf8'));
      const log=path.join(auto,'log.jsonl');
      const records=fs.existsSync(log) ? fs.readFileSync(log,'utf8').trim().split('\n').flatMap(line=>{try{return [JSON.parse(line)];}catch{return [];}}) : [];
      const count=records.filter(r=>typeof r.run==='number' && typeof r.status==='string').length;
      if(count>=config.maxIterations) return {block:true,reason:'Operator experiment budget reached.'};
      if (input.command !== undefined && input.command !== './.auto/measure.sh')
        return {block:true, reason:'Use only ./.auto/measure.sh; evaluator is fixed.'};
      if (input.keep_on_tie === true) return {block:true, reason:'Ties are discarded.'};
    }
    if (event.toolName === 'experiment_set') {
      if ((input.metric_name !== undefined && input.metric_name !== 'mse') ||
          (input.direction !== undefined && input.direction !== 'lower') ||
          input.objectives !== undefined || input.reset_baseline === true ||
          input.max_iterations !== undefined)
        return {block:true, reason:'Metric=mse, direction=lower and operator budget are fixed.'};
    }
  });
}
