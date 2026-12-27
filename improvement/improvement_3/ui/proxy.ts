import {NextRequest,NextResponse} from 'next/server';
import {identity,accessDenied,guestCookie,newGuestCookie} from './lib/server/auth';

export function proxy(request:NextRequest){
  const user=identity(request);
  if(request.nextUrl.pathname==='/owner')return user?.owner?NextResponse.redirect(new URL('/logs',request.url)):accessDenied(true);
  if(user)return NextResponse.next();
  if(request.headers.has('authorization')||!['GET','HEAD'].includes(request.method))return accessDenied();
  const cookie=newGuestCookie();if(!cookie)return accessDenied();
  const headers=new Headers(request.headers);
  const existing=request.cookies.getAll().filter(row=>row.name!==guestCookie).map(row=>`${row.name}=${row.value}`);
  headers.set('cookie',[...existing,`${guestCookie}=${cookie}`].join('; '));
  const response=NextResponse.next({request:{headers}});
  response.cookies.set(guestCookie,cookie,{httpOnly:true,secure:Boolean(process.env.VERCEL),sameSite:'lax',path:'/',maxAge:86400});
  response.headers.set('Cache-Control','private, no-store');
  return response;
}
export const config={matcher:['/((?!_next/static|_next/image|favicon.ico).*)']};
