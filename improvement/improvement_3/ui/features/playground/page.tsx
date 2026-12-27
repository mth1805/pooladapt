"use client";
import {useEffect,useRef,useState,useSyncExternalStore} from 'react';
import {useSearchParams} from 'next/navigation';
import {useQueryClient} from '@tanstack/react-query';
import {Play,Copy,Clock3} from 'lucide-react';
import Link from 'next/link';
import {useRead,readApi} from '@/lib/api/client';
import {health,strategies,execution,queryRequest,type Execution} from '@/lib/api/schemas';
import {PageHeading,Panel,Badge,Failure,MetricCard,RequestLinks,DefinitionList,Loading,Empty} from '@/components/shared';
import {Button} from '@/components/ui/button';
import {useSession} from '@/components/providers';
import {value} from '@/lib/display';
import {strategyName,primaryStrategies,strategyColor,explainReason} from '@/lib/research';
import {InferenceCost} from '@/components/auto-decisions';
import {executionRequest} from '@/lib/api/execution-request';

const descriptions:Record<string,string>={S0:'Rerank the first K fused results.',S1:'Rerank all 100 candidates.',ANCHOR:'Choose retrieval anchors and diverse candidates.',POOLADAPT_AGENTIC:'Extend Anchor selection until stable or capped.'};
const examples:Record<string,string[]>={scifact:['How is obesity linked to insulin resistance?','How does smoking affect lung cancer risk?','What role does vitamin D play in bone health?'],fiqa:['Why do investors diversify their portfolios?','How does compound interest work?','How do stocks differ from bonds?']};
const datasetName=(id?:string)=>id==='scifact'?'SciFact':id==='fiqa'?'FiQA':id??'Not recorded';
const subscribeToHydration=()=>()=>{};
type RunMeta={corpus:string;client_id:string;browser_ms:number;form:string};
function RunningClock({startedAt}:{startedAt?:number}){
  const [started]=useState(()=>startedAt??Date.now()),[seconds,setSeconds]=useState(()=>Math.floor((Date.now()-(startedAt??Date.now()))/1000));
  useEffect(()=>{const timer=setInterval(()=>setSeconds(Math.floor((Date.now()-started)/1000)),1000);return()=>clearInterval(timer);},[started]);
  return <div className="notice run-clock" role="status"><Clock3 size={18}/><div><strong>Running · {seconds}s elapsed</strong><p>The GPU may be starting and loading the selected dataset. This can take a moment. Your request is sent once.</p></div></div>;
}
export default function Playground(){
  const mounted=useSyncExternalStore(subscribeToHydration,()=>true,()=>false);
  return mounted?<Workspace/>:<Loading/>;
}
function Workspace(){
  const savedId=useSearchParams().get('client_id')??'',hasSavedId=/^[a-f0-9]{32}$/.test(savedId);
  const saved=useRead(`execution/${hasSavedId?savedId:'none'}`,execution,false,hasSavedId);
  const h=useRead('health',health,true),s=useRead('strategies',strategies,true),cache=useQueryClient();
  const {active,setActive,running:pending,setRunning:setPending}=useSession();
  const result=(hasSavedId?saved.data:active?cache.getQueryData<Execution>(['execution',active]):null)??null;
  const [lastClient,setLastClient]=useState<string|null>(null),[error,setError]=useState<Error|null>(null);
  const [corpus,setCorpus]=useState(''),[strategy,setStrategy]=useState('POOLADAPT_AGENTIC'),[allowance,setAllowance]=useState(20),[generate,setGenerate]=useState(false),[query,setQuery]=useState('');
  const lock=useRef(false);const caps=s.data?.server_limits;
  const available=h.data?.registered_corpora??[];
  const selectedCorpus=corpus||(available.includes('scifact')?'scifact':available[0])||'scifact';
  const entry=s.data?.entries.find(r=>r.id===strategy),isFixed=strategy==='S0'||strategy==='ANCHOR',isFull=strategy==='S1';
  const budgets=(entry?.supported_budgets??[]).filter(k=>k<=(caps?.logical_ce_pairs??0)&&k<=(caps?.ce_attempt_pairs??0));
  const validBudget=budgets.includes(allowance);
  const canInitialize=Boolean(h.data?.execution_environment==='modal_gpu'&&h.data.cloud_initialization_authorized&&available.includes(selectedCorpus));
  const ready=validBudget&&(canInitialize||Boolean(entry?.active&&(h.data?.resource_readiness?.[selectedCorpus]?.operational??h.data?.readiness)));
  const formKey=JSON.stringify([selectedCorpus,strategy,allowance,generate,query]);
  const meta=result?cache.getQueryData<RunMeta>(['execution-meta',result.request_id]):undefined;
  const previous=Boolean(result&&(hasSavedId||!meta||meta.form!==formKey));
  function choose(id:string){
    const row=s.data?.entries.find(r=>r.id===id);
    if(!row||!caps||!s.data?.surfaces)return;
    const choices=(row.supported_budgets??[]).filter(k=>k<=caps.logical_ce_pairs&&k<=caps.ce_attempt_pairs);
    if(!choices.length)return;
    setStrategy(id);setAllowance(choices.includes(20)?20:choices[0]);setError(null);
  }
  async function submit(event:React.FormEvent<HTMLFormElement>){
    event.preventDefault();if(lock.current||pending||!caps||!ready)return;
    const body=executionRequest(new FormData(event.currentTarget),strategy,caps);
    const parsed=queryRequest.safeParse({...body,client_request_id:crypto.randomUUID().replaceAll('-','')});
    if(!parsed.success){setError(new Error('INVALID_REQUEST'));return;}
    lock.current=true;cache.setQueryData(['execution-clock'],Date.now());setPending(true);setError(null);setLastClient(parsed.data.client_request_id??null);
    const browserStarted=performance.now();
    try{
      const data=await readApi('query',execution,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(parsed.data)});
      cache.setQueryData(['execution',data.request_id],data);
      cache.setQueryData(['execution-meta',data.request_id],{corpus:selectedCorpus,client_id:parsed.data.client_request_id,browser_ms:performance.now()-browserStarted,form:formKey});
      window.history.replaceState(null,'','/playground');setActive(data.request_id);
      const retained=cache.getQueryCache().findAll({queryKey:['execution']});retained.slice(0,Math.max(0,retained.length-10)).forEach(item=>cache.removeQueries({queryKey:item.queryKey,exact:true}));
      await cache.invalidateQueries({predicate:item=>item.queryKey[0]==='api'&&/^(health|strategies|metrics|requests)/.test(String(item.queryKey[1]))});
    }catch(reason){setError(reason instanceof Error?reason:new Error('EXECUTION_OUTCOME_UNKNOWN'));}
    finally{lock.current=false;setPending(false);}
  }
  return <><PageHeading eyebrow="AI SEARCH · RESEARCH STUDIO" title="Playground" description="Ask a question, choose how candidates are reranked, and inspect the evidence."/>
    {h.isError?<Failure error={h.error}/>:null}{s.isError?<Failure error={s.error}/>:null}
    <div className="query-workspace">
      <Panel title="Query & configuration" className="query-configuration">
        <form onSubmit={submit} aria-label="Query execution">
          <label className="field">Dataset<select name="corpus_id" disabled={pending} value={selectedCorpus} onChange={e=>setCorpus(e.target.value)}>{['scifact','fiqa',...(available.some(id=>id==='demo'||id==='local')?available.filter(id=>id==='demo'||id==='local'):[])].map(id=><option key={id} value={id}>{datasetName(id)}{!available.includes(id)?' · unavailable':''}</option>)}</select></label>
          <label className="field">Query<textarea name="query" required maxLength={4096} rows={4} disabled={pending} value={query} onChange={e=>setQuery(e.target.value)} placeholder="Ask a question about the selected dataset…"/></label>
          <div className="question-suggestions" aria-label="Example questions">{(examples[selectedCorpus]??['How do retrieval anchors guide candidate selection?']).map(question=><button key={question} type="button" disabled={pending} onClick={()=>setQuery(question)}>{question}</button>)}</div>
          <fieldset className="method-selection" disabled={pending||!caps||!s.data?.surfaces}><legend>Reranking method</legend><div className="strategy-cards">{primaryStrategies.map(id=><label key={id} className={`strategy-card ${strategy===id?'is-active':''}`} style={{'--method-color':strategyColor(id)} as React.CSSProperties}><span className="strategy-radio"><input type="radio" name="strategy" aria-label={strategyName(id)} aria-describedby={`method-${id}-description`} value={id} checked={strategy===id} disabled={pending} onChange={()=>choose(id)}/><strong>{strategyName(id)}</strong></span><p id={`method-${id}-description`}>{descriptions[id]}</p></label>)}</div></fieldset>
          <label className="field">{isFixed?'CE pairs (K)':isFull?'Full pool requirement':'Maximum CE pairs (cap)'}<select name="budget" value={allowance} onChange={e=>setAllowance(Number(e.target.value))} disabled={isFull||pending}>{!budgets.length?<option value={0}>No compatible budget</option>:budgets.map(k=><option key={k} value={k}>{isFull?'Full pool · ':isFixed?'K = ':'Cap = '}{k}</option>)}</select><small title="One CE pair is one query–document scoring operation.">CE pairs measure reranking work. A cap is a maximum.</small></label>
          {['logical','attempts','rounds','retrieval','duration','generation_mode',...(isFixed?['fixed_k']:[])].map(name=><input key={name} type="hidden" name={name} value={name==='logical'||name==='attempts'||name==='fixed_k'?allowance:name==='rounds'?caps?.selection_rounds??1:name==='retrieval'?1:name==='duration'?caps?.duration_ms??30000:generate&&h.data?.corpus_capabilities?.[selectedCorpus]?.generation_ready?'answer':'evidence_only'}/>)}
          <label className="field generation-choice"><span><input type="checkbox" aria-label="Generate Answer" checked={generate} disabled={pending||!h.data?.corpus_capabilities?.[selectedCorpus]?.generation_ready} onChange={e=>setGenerate(e.target.checked)}/> Generate Answer</span><small>Select up to three source sentences with one Groq call. Your question and selected passages are sent to Groq.</small></label>
          <div className="run-actions"><Button disabled={pending||!ready||!s.data?.surfaces||!query.trim()} type="submit"><Play size={16}/>{pending?'Running…':'Run Query'}</Button><Button type="button" variant="outline" disabled={pending} onClick={()=>{setQuery('');setError(null);window.history.replaceState(null,'','/playground');setActive(null);}}>Reset</Button></div>
          <p className="footer-note">{h.data?.actor_role==='guest'?'Guest demo · up to 5 queries and 3 answer attempts daily, subject to the shared daily allowance.':'Only Run Query starts inference.'} No automatic retries.</p>
          {!ready&&!h.isPending&&!s.isPending?<p className="notice">{!available.includes(selectedCorpus)?'This dataset is unavailable.':!validBudget?'Choose a supported budget.':'Backend configuration or authorization is unavailable.'}</p>:null}
        </form>
      </Panel>
      <Panel title="Execution result" className="query-results" description={result?`${datasetName(result.execution_context?.corpus_id??meta?.corpus)} · ${strategyName(result.requested_strategy_id)} · CE budget ${result.usage.logical_limit}`:undefined}>
        {pending?<RunningClock startedAt={cache.getQueryData<number>(['execution-clock'])}/>:null}{error?<Failure error={error}/>:null}
        {error&&lastClient?<Link className="text-link" href={`/playground?client_id=${lastClient}`}>Check saved outcome (no inference replay)</Link>:null}
        {hasSavedId&&saved.isPending?<Loading/>:hasSavedId&&saved.isError?<Failure error={saved.error}/>:null}
        {!result&&!pending?<Empty title="Your results will appear here.">Run a question to see its answer, citations and reranking measurements.</Empty>:null}
        {result?<>
          <div className="result-status"><div>{result.record_kind==='mock'?<Badge tone="warning">Demo fixture</Badge>:null}<Badge tone={result.status==='answered'?'success':result.status==='failed'?'error':'neutral'}>{result.status.replaceAll('_',' ')}</Badge>{previous?<Badge tone="warning">Previous run</Badge>:null}</div><button className="copy-id" title={result.request_id} aria-label="Copy request ID" onClick={()=>void navigator.clipboard.writeText(result.request_id)}><code>{result.request_id.slice(0,8)}…{result.request_id.slice(-4)}</code><Copy size={14}/></button></div>
          {previous?<p className="footer-note">This recorded result belongs to the configuration shown above, independently of the current form.</p>:null}
          <Answer result={result}/>
          <h3 className="section-label">Metrics summary</h3>
          <div className="metrics-grid result-metrics"><MetricCard label="Candidate pool" number={result.candidates.length}/><MetricCard label="Selected documents" number={new Set(result.selection_rounds.flatMap(r=>r.document_ids)).size}/><MetricCard label="CE budget used" number={`${result.usage.logical_spent} / ${result.usage.logical_limit}`} detail="Logical pairs"/><MetricCard label="Selection rounds" number={result.usage.selection_rounds}/><MetricCard label="Cache hits" number={result.usage.cache_hits}/><MetricCard label="Total latency" number={`${value(meta?.browser_ms??result.latency_ms.end_to_end)} ms`} detail={meta?'Browser request':'Backend service; browser N/A'}/></div>
          <StageLatencies result={result}/>
          <details className="secondary-section"><summary>Advanced telemetry & evidence</summary>
            <DefinitionList items={{dataset:datasetName(result.execution_context?.corpus_id??meta?.corpus),requested_method:strategyName(result.requested_strategy_id),effective_method:result.effective_strategy_id?strategyName(result.effective_strategy_id):null,physical_CE_attempts:result.usage.ce_attempts_dispatched,remaining_logical_budget:result.usage.logical_remaining,backend_service_ms:result.latency_ms.end_to_end,browser_request_ms:meta?.browser_ms,initialization_ms:result.latency_ms.initialization,query_embedding_ms:result.latency_ms.query_embedding,policy_ms:result.latency_ms.policy,request_id:result.request_id,client_id:meta?.client_id||(savedId||undefined),citation_validation:result.generation.citation_validation}}/>
            <p className="notice">Stopped after {result.usage.logical_spent} of {result.usage.logical_limit} allowed CE pairs across {result.usage.selection_rounds} rounds. {explainReason(result.termination_reason)}</p>
            <details><summary>Evidence admission signals</summary><DefinitionList items={{policy:result.evidence_assessment.assessor_version,verdict:result.evidence_assessment.status,...Object.fromEntries(Object.entries(result.evidence_assessment.signals).map(([key,v])=>[key,typeof v==='boolean'?String(v):v])),answer_support:result.generation.accounting?.answer_support_status}}/><p className="footer-note">Relevance, exact quotations and retrieval agreement do not establish semantic claim support.</p></details>
            <details><summary>Generation usage and provenance</summary><DefinitionList items={{generation_model:result.generation.accounting?.model_version??result.generation.model_id,provider:result.generation.provider,input_tokens:result.generation.input_tokens,completion_tokens_including_reasoning:result.generation.output_tokens,reasoning_tokens:result.generation.accounting?.thinking_tokens,total_tokens:result.generation.accounting?.total_tokens,generation_latency_ms:result.latency_ms.generation,estimated_cost:result.generation.accounting?.monetary_cost!=null?`${result.generation.accounting.monetary_cost} ${result.generation.accounting.pricing?.currency??''}`:null,cost_status:result.generation.accounting?.cost_status,actual_billed_amount:'Unknown'}}/><p className="footer-note">Reasoning tokens are included in completion tokens.</p></details>
            <details><summary>Retrieved evidence ({result.evidence.length})</summary>{result.evidence.map(row=><article className="evidence-card" key={row.id}><h3>{row.title??'Supporting evidence'}</h3><p>{row.text??'Authorized preview unavailable'}</p><code>{row.id}</code></article>)}</details>
            <details><summary>Ranked documents</summary><div className="table-scroll"><table><thead><tr><th>Rank</th><th>Document</th><th>CE score</th></tr></thead><tbody>{result.candidates.map((row,i)=><tr key={row.id}><td>{i+1}</td><td><code>{row.id}</code></td><td>{value(row.reranker_score,5)}</td></tr>)}</tbody></table></div></details>
            <InferenceCost result={result}/>
          </details>
          <RequestLinks id={result.request_id}/>{meta?.client_id||savedId?<Link className="text-link" href={`/playground?client_id=${meta?.client_id||savedId}`}>Reopen saved result</Link>:null}
        </>:null}
      </Panel>
    </div>
  </>;
}
function Answer({result}:{result:Execution}){
  if(result.status!=='answered'||!result.answer)return <div className="answer-empty"><h3>{result.status==='abstained'?'Insufficient evidence':result.generation.error_code?.includes('RATE')?'Provider rate limit':result.generation.error_code?.includes('BUDGET')?'Answer budget reached':result.status==='evidence_only'?'Evidence retrieved':result.status==='failed'?'Execution unavailable':'Answer unavailable'}</h3><p>{result.generation.error_code?explainReason(result.generation.error_code):result.status==='evidence_only'?'Answer generation was not requested. Explore the retrieved documents below.':'The selected evidence did not support an answer. Retrieved documents and measurements remain available below.'}</p></div>;
  return <article className="answer-card"><div className="answer-heading"><h3>Answer</h3><Badge>{result.generation.accounting?.answer_form==='extractive'?'Source excerpts':'Generated answer'}</Badge></div><p className="answer-text">{result.answer.split(/(\[\d+\])/g).map((part,i)=>{const match=/^\[(\d+)\]$/.exec(part);return match?<a key={i} href={`#citation-${result.request_id}-${match[1]}`} className="citation-link" onClick={()=>document.getElementById(`citation-${result.request_id}-${match[1]}`)?.setAttribute('open','')}>{part}</a>:part;})}</p>
    {result.citations.map((id,i)=>{const preview=result.candidate_previews.find(p=>p.source_id===id),spans=result.generation.citation_spans.filter(s=>s.document_id===id),points=Array.from(preview?.text??'');return <details className="citation-source" id={`citation-${result.request_id}-${i+1}`} key={id}><summary>[{i+1}] {preview?.title||`Source ${id}`}</summary><p><Link className="text-link" href={`/inspector?request_id=${result.request_id}&document=${preview?.document_id??''}`}>Inspect source {id}</Link></p><blockquote>{preview?<HighlightedText points={points} spans={spans}/>:spans.map(s=>s.quote).join(' ')}</blockquote><small>Exact source offsets: {spans.map(s=>`${s.start}–${s.end}`).join(', ')} · Source ID {id}. External URL unavailable.</small></details>;})}
  </article>;
}
function HighlightedText({points,spans}:{points:string[];spans:{start:number;end:number}[]}){
  const cuts=[...new Set([0,points.length,...spans.flatMap(s=>[Math.max(0,s.start),Math.min(points.length,s.end)])])].sort((a,b)=>a-b);
  return cuts.slice(0,-1).map((start,i)=>{const end=cuts[i+1],text=points.slice(start,end).join('');return spans.some(s=>start>=s.start&&end<=s.end)?<mark key={start}>{text}</mark>:text;});
}
function StageLatencies({result}:{result:Execution}){
  const stages=([['retrieval','Retrieval'],['reranker','Reranking'],['evidence','Evidence assessment'],['generation','Answer selection']] as const).filter(([key])=>result.latency_ms[key]!=null);
  const max=Math.max(1,...stages.map(([key])=>result.latency_ms[key]??0));
  return <div className="stage-latencies" aria-label="Recorded execution stages"><h3 className="section-label">Recorded stage latency</h3>{stages.map(([key,label])=><div className="stage-row" key={key}><span>{label}</span><div><i style={{width:`${100*(result.latency_ms[key]??0)/max}%`}}/></div><strong>{value(result.latency_ms[key])} ms</strong></div>)}<p className="footer-note">Recorded scopes may overlap; these bars are not an additive breakdown of total latency.</p></div>;
}
