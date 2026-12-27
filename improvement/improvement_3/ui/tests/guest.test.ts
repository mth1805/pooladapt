import {afterEach,expect,it,vi} from 'vitest';
import {NextRequest} from 'next/server';
vi.mock('server-only',()=>({}));
import {proxy as gate} from '../proxy';
import {identity,guestCookie,newGuestCookie} from '@/lib/server/auth';
import {proxy} from '@/lib/server/backend';

function setup(){
 vi.stubEnv('VERCEL','1');vi.stubEnv('POOLADAPT_APP_ORIGIN','https://studio.example');
 vi.stubEnv('POOLADAPT_USERS_JSON',JSON.stringify({owner:{password:'synthetic-random-password-longer-than-32-chars',role:'owner'}}));
 vi.stubEnv('POOLADAPT_BACKEND_MODE','modal');vi.stubEnv('POOLADAPT_BACKEND_URL','https://mth1805--pooladapt-api-backend.us-east.modal.run');
 vi.stubEnv('POOLADAPT_MODAL_KEY','fictional-key');vi.stubEnv('POOLADAPT_MODAL_SECRET','fictional-secret');
 vi.stubEnv('POOLADAPT_NEON_HISTORY','1');vi.stubEnv('POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED','1');
}
function incoming(cookie:string,path='/playground',method='GET',body?:string){return new NextRequest('https://studio.example'+path,{method,headers:{cookie:`${guestCookie}=${cookie}`,origin:'https://studio.example','content-type':'application/json','X-PoolAdapt-Principal':'pooladapt-owner'},body});}
afterEach(()=>{vi.unstubAllEnvs();vi.unstubAllGlobals();vi.useRealTimers();});
it('issues a private secure anonymous cookie without a login challenge on all six pages',()=>{
 setup();for(const path of ['/','/playground','/inspector','/agent-trace','/experiments','/logs']){
  const response=gate(new NextRequest('https://studio.example'+path));
  expect(response.status).toBe(200);expect(response.headers.has('WWW-Authenticate')).toBe(false);
  const cookie=response.cookies.get(guestCookie);expect(cookie?.httpOnly).toBe(true);expect(cookie?.secure).toBe(true);expect(cookie?.sameSite).toBe('lax');
  expect(identity(incoming(cookie!.value))?.guest).toBe(true);
 }
});
it('isolates random sessions, rejects tampering and expires them without trusting owner headers',()=>{
 setup();vi.useFakeTimers();const a=newGuestCookie()!,b=newGuestCookie()!;
 expect(identity(incoming(a))?.principal).not.toBe(identity(incoming(b))?.principal);
 expect(identity(incoming(a))?.owner).toBe(false);
 expect(identity(incoming(a.slice(0,-1)+(a.endsWith('0')?'1':'0')))).toBeNull();
 vi.advanceTimersByTime(86401000);expect(identity(incoming(a))).toBeNull();
});
it('retains explicit owner authentication and never challenges regular anonymous POSTs',()=>{
 setup();const authorization='Basic '+Buffer.from('owner:synthetic-random-password-longer-than-32-chars').toString('base64');
 expect(identity(new NextRequest('https://studio.example/logs',{headers:{authorization}}))?.owner).toBe(true);
 expect(gate(new NextRequest('https://studio.example/owner')).headers.has('WWW-Authenticate')).toBe(true);
 const denied=gate(new NextRequest('https://studio.example/api/pooladapt/query',{method:'POST'}));
 expect(denied.status).toBe(401);expect(denied.headers.has('WWW-Authenticate')).toBe(false);
});
const body=JSON.stringify({client_request_id:'c'.repeat(32),query:'An authored guest question',corpus_id:'fiqa',strategy_id:'ANCHOR',fixed_k:20,limits:{logical_ce_pairs:20,ce_attempt_pairs:20,retrieval_iterations:1,selection_rounds:10,duration_ms:120000},generation_mode:'answer',allow_fallback:false});
it('rejects a daily reservation on CPU and never invokes the GPU',async()=>{
 setup();const fetcher=vi.fn().mockResolvedValue(new Response(JSON.stringify({detail:'USER_SPENDING_ALLOWANCE_EXHAUSTED'}),{status:409}));vi.stubGlobal('fetch',fetcher);
 const response=await proxy(incoming(newGuestCookie()!,'/api/pooladapt/query','POST',body),'query');
 expect(response.status).toBe(409);expect(fetcher).toHaveBeenCalledTimes(1);
 expect(String(fetcher.mock.calls[0][0])).toContain('pooladapt-api-history.us-east.modal.run/admission/query');
 expect(fetcher.mock.calls[0][1].headers['X-PoolAdapt-Principal']).toMatch(/^guest_/);
 expect(await response.text()).not.toContain('fictional-secret');
});
it('requires CPU admission, dispatches at most once, and reconciles only by GET on failure',async()=>{
 setup();const fetcher=vi.fn().mockResolvedValueOnce(new Response('{"admitted":true}')).mockRejectedValueOnce(new Error('lost')).mockResolvedValueOnce(new Response('{"detail":"EXECUTION_OUTCOME_UNKNOWN"}'));vi.stubGlobal('fetch',fetcher);
 expect((await proxy(incoming(newGuestCookie()!,'/api/pooladapt/query','POST',body),'query')).status).toBe(502);
 expect(fetcher.mock.calls).toHaveLength(3);expect(fetcher.mock.calls[1][1].method).toBe('POST');expect(fetcher.mock.calls[2][1].method).toBeUndefined();
 expect(String(fetcher.mock.calls[2][0])).toContain('/execution/'+'c'.repeat(32));
});
it('denies global metrics and rejects cross-origin dispatch before any network request',async()=>{
 setup();const fetcher=vi.fn();vi.stubGlobal('fetch',fetcher);const cookie=newGuestCookie()!;
 expect((await proxy(incoming(cookie,'/api/pooladapt/metrics'),'metrics')).status).toBe(403);
 const request=incoming(cookie,'/api/pooladapt/query','POST',body);request.headers.set('origin','https://evil.invalid');
 expect((await proxy(request,'query')).status).toBe(403);expect(fetcher).not.toHaveBeenCalled();
});
