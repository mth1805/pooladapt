import {createHash,createHmac,hkdfSync,randomBytes,timingSafeEqual} from 'node:crypto';
import {NextRequest,NextResponse} from 'next/server';

export const guestCookie='pooladapt_guest';
export type Identity={principal:string;owner:boolean;guest?:boolean};
function signingKey():Buffer|null{
  const explicit=process.env.POOLADAPT_GUEST_SECRET;
  if(explicit&&explicit.length>=32)return Buffer.from(explicit);
  try{const users=JSON.parse(process.env.POOLADAPT_USERS_JSON??'{}');
    if(!Object.values(users).some(user=>typeof user==='object'&&user!==null&&'password' in user&&typeof user.password==='string'&&user.password.length>=32))return null;
    return Buffer.from(hkdfSync('sha256',process.env.POOLADAPT_USERS_JSON!,'PoolAdapt guest sessions','cookie signing v1',32));
  }catch{return null;}
}
function signature(value:string,key:Buffer){return createHmac('sha256',key).update(value).digest('hex');}
export function newGuestCookie():string|null{
  const key=signingKey();if(!key)return null;
  const value=`v1.${randomBytes(32).toString('hex')}.${Math.floor(Date.now()/1000)+86400}`;
  return `${value}.${signature(value,key)}`;
}
/** Authenticated random session; ownership is never accepted from browser IDs. */
export function identity(request:NextRequest):Identity|null {
  const local=!process.env.VERCEL&&['localhost','127.0.0.1','[::1]'].includes(request.nextUrl.hostname);
  if(!process.env.POOLADAPT_USERS_JSON&&!process.env.POOLADAPT_GUEST_SECRET)return local?{principal:'pooladapt-owner',owner:true}:null;
  try{
    if(!local&&(!process.env.POOLADAPT_APP_ORIGIN||request.nextUrl.origin!==process.env.POOLADAPT_APP_ORIGIN||request.nextUrl.protocol!=='https:'))return null;
    const header=request.headers.get('authorization')??'';
    if(!header){
      const key=signingKey(),raw=request.cookies.get(guestCookie)?.value??'';
      const match=/^(v1\.([a-f0-9]{64})\.(\d{10}))\.([a-f0-9]{64})$/.exec(raw),now=Math.floor(Date.now()/1000);
      if(!key||!match||Number(match[3])<=now||Number(match[3])>now+86400||!timingSafeEqual(Buffer.from(match[4],'hex'),Buffer.from(signature(match[1],key),'hex')))return null;
      return {principal:`guest_${createHash('sha256').update(match[2]).digest('hex')}`,owner:false,guest:true};
    }
    if(!header.startsWith('Basic ')||header.length>2048)return null;
    const decoded=Buffer.from(header.slice(6),'base64').toString('utf8'),colon=decoded.indexOf(':');
    if(colon<1)return null;
    const username=decoded.slice(0,colon),password=decoded.slice(colon+1);
    const users=JSON.parse(process.env.POOLADAPT_USERS_JSON??'{}');
    if(!Object.hasOwn(users,username))return null;
    const user=users[username];
    if(typeof user.password!=='string'||user.password.length<32||!['owner','user'].includes(user.role))return null;
    const digest=(s:string)=>createHash('sha256').update(s).digest();
    if(!timingSafeEqual(digest(password),digest(user.password)))return null;
    return {principal:user.role==='owner'?'pooladapt-owner':`user_${digest(username).toString('hex')}`,owner:user.role==='owner'};
  }catch{return null;}
}

export function accessDenied(challenge=false){return NextResponse.json({detail:'ACCESS_UNAVAILABLE'},
  {status:401,headers:{...(challenge?{'WWW-Authenticate':'Basic realm="PoolAdapt owner", charset="UTF-8"'}:{}),'Cache-Control':'no-store'}});}

export function sameOrigin(request:NextRequest):boolean {
  const origin=request.headers.get('origin');
  const local=!process.env.VERCEL&&['localhost','127.0.0.1','[::1]'].includes(request.nextUrl.hostname);
  if(local){try{return origin===null||new URL(origin).host===request.headers.get('host');}catch{return false;}}
  return Boolean(process.env.POOLADAPT_APP_ORIGIN&&origin===process.env.POOLADAPT_APP_ORIGIN&&request.nextUrl.origin===origin);
}
