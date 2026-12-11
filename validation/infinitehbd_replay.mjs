// InfiniteHBD trace-driven validation of FactorySim-10K approval queues.
// Node.js >=18. Run: node validation/infinitehbd_replay.mjs [path/to/fault_trace.json]
// If no path is provided, fetches the pinned upstream Git blob; writes JSON to stdout.
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
const sha = "59f75493a9dd1c3fd5345321ace8628ca929121b";
function analyzeTrace(trace){
 const quant=(xs,p)=>{const a=xs.slice().sort((a,b)=>a-b);const k=(a.length-1)*p,i=Math.floor(k);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(k-i)};
 const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 const stdev=x=>Math.sqrt(mean(x.map(y=>(y-mean(x))**2)));
 const summary=x=>({n:x.length,mean:mean(x),median:quant(x,.5),p90:quant(x,.9),p95:quant(x,.95),p99:quant(x,.99),max:Math.max(...x)});
 const sorted=trace.slice().sort((a,b)=>a.event_time-b.event_time);
 const starts=sorted.filter(x=>x.event_type==="fault_start"),ends=sorted.filter(x=>x.event_type==="fault_end");
 const t=starts.map(x=>(x.event_time-starts[0].event_time)*1440);
 const gap=t.slice(1).map((v,i)=>v-t[i]);
 const key=x=>JSON.stringify([x.node_id,x.fault_type.Level,x.fault_type.Class,x.fault_type.Desc]);
 let open=new Map(),durations=[],unmatchedEnds=0,overlapSameKey=0;
 for(const x of sorted){const k=key(x);let a=open.get(k)||[];if(x.event_type==="fault_start"){if(a.length)overlapSameKey++;a.push(x.event_time);open.set(k,a)}else if(x.event_type==="fault_end"){if(!a.length)unmatchedEnds++;else durations.push((x.event_time-a.shift())*24)}}
 const unmatchedStarts=[...open.values()].reduce((s,a)=>s+a.length,0);
 const counts={};for(const x of starts){const k=x.fault_type.Level+" / "+x.fault_type.Class;counts[k]=(counts[k]||0)+1;}
 const days=Array(Math.floor(sorted.at(-1).event_time)-Math.floor(sorted[0].event_time)+1).fill(0);for(const x of starts)days[Math.floor(x.event_time)-Math.floor(sorted[0].event_time)]++;
 const lambda=(starts.length-1)/(t.at(-1)/60);
 const mu=10;
 function mmc(l,c){const a=l/mu,r=a/c;if(r>=1)return null;let sum=1,term=1;for(let k=1;k<c;k++){term*=a/k;sum+=term}term*=a/c;const tail=term/(1-r),ec=tail/(sum+tail);return 60*(1/mu+ec/(c*mu-l))}
 function rng(seed){let a=seed>>>0;return()=>{a=(a+0x6D2B79F5)>>>0;let t=Math.imul(a^(a>>>15),1|a);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}}
 const threshold=2076.672/153.6, reps=1000;
 const scenarios=[];
 for(const target of [lambda,8]){
   const arrivals=t.map(x=>x*lambda/target);
   for(const c of [1,2,3]){
     const means=[],fractions=[],savings=[],p95s=[];
     for(let i=0;i<reps;i++){
       const random=rng(20261210+i),free=Array(c).fill(0),sojourn=[];
       for(const a of arrivals){let k=0;for(let j=1;j<c;j++)if(free[j]<free[k])k=j;const service=-6*Math.log(1-random());const done=Math.max(a,free[k])+service;free[k]=done;sojourn.push(done-a)}
       const m=mean(sojourn);means.push(m);fractions.push(mean(sojourn.map(s=>s>threshold?1:0)));savings.push(2076.672-153.6*m);p95s.push(quant(sojourn,.95))
     }
     const m=mean(means);scenarios.push({arrival_rate_per_hour:target,reviewers:c,analytic_mmc_sojourn_min:mmc(target,c),replay_mean_sojourn_min:m,mc_se_min:stdev(means)/Math.sqrt(reps),replicate_mean_p025_min:quant(means,.025),replicate_mean_p975_min:quant(means,.975),mean_within_replicate_p95_min:mean(p95s),fraction_above_break_even:mean(fractions),hypothetical_savings_per_proposal_usd:mean(savings)})
   }
 }
 return {trace:{events:trace.length,starts:starts.length,ends:ends.length,affected_nodes:new Set(starts.map(x=>x.node_id)).size,first_start_day:starts[0].event_time,last_start_day:starts.at(-1).event_time,last_event_day:sorted.at(-1).event_time,observed_start_span_days:t.at(-1)/1440,arrival_rate_per_hour:lambda,zero_interarrival_gaps:gap.filter(x=>x===0).length,interarrival_minutes:summary(gap),interarrival_cv:stdev(gap)/mean(gap),daily_counts:{n_days:days.length,mean:mean(days),variance:stdev(days)**2,index_of_dispersion:stdev(days)**2/mean(days),max:Math.max(...days),zero_days:days.filter(x=>x===0).length},duration_hours:summary(durations),unmatched_ends:unmatchedEnds,unmatched_starts:unmatchedStarts,overlap_same_key:overlapSameKey,classes:counts},queue:{replications:reps,service_mean_minutes:6,break_even_minutes:threshold,scenarios}};
}
let bytes;
if(process.argv[2]) bytes=await readFile(process.argv[2]);
else {
 const r=await fetch("https://api.github.com/repos/stepfun-ai/InfiniteHBD-Trace/git/blobs/"+sha,{headers:{"Accept":"application/vnd.github+json","User-Agent":"RL-ValueLab-validation"}});
 if(!r.ok) throw Error("Upstream download failed: "+r.status+"; provide local trace file");
 const j=await r.json();bytes=Buffer.from(j.content,"base64");
}
const digest=createHash("sha1").update(Buffer.from("blob "+bytes.length+"\0")).update(bytes).digest("hex");
if(digest!==sha)throw Error("Input Git blob SHA mismatch: "+digest);
const result={source:{"repository":"https://github.com/stepfun-ai/InfiniteHBD-Trace","file":"fault_trace.json","git_blob_sha":"59f75493a9dd1c3fd5345321ace8628ca929121b","paper":"https://arxiv.org/abs/2502.03885","analysis_scope":"Observed node-fault arrival and duration characterization; conditional trace-driven queue stress test. Not actual approval or intervention outcomes."},...analyzeTrace(JSON.parse(bytes.toString("utf8")))};
console.log(JSON.stringify(result,null,2));
