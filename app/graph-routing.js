// The line, its label and its call-chain marker share one geometric route.
export function routeSceneEdge({from:p,to:q,positions,width,modules=false,meta={},side}){
 const sameRow=Math.abs(q.y-p.y)<3,feedback=q.y<p.y||(sameRow&&q.x<p.x),cross=Math.abs(p.x-q.x)>20;
 let points,anchor,label;
 if(modules&&cross&&!sameRow){
  const x1=p.x+p.w/2+(feedback?18:-18),y1=feedback?p.y:p.y+p.h,x2=q.x+q.w/2+(feedback?18:-18),y2=feedback?q.y+q.h:q.y;
  const mid=(y1+y2)/2+(feedback?12:-12)+(meta.channel||0)*12;
  points=[[x1,y1],[x1,mid],[x2,mid],[x2,y2]];anchor={x:(x1+x2)/2,y:mid};label={x:anchor.x,y:mid+(feedback?7:-7)};
 }else if(sameRow){
  const x1=feedback?p.x:p.x+p.w,y1=p.y+p.h/2,x2=feedback?q.x+q.w:q.x,y2=q.y+q.h/2,mid=(x1+x2)/2;
  points=[[x1,y1],[mid,y1],[mid,y2],[x2,y2]];anchor={x:mid,y:(y1+y2)/2};label={x:mid,y:Math.min(y1,y2)-9};
 }else{
  const between=[...positions.values()].some(r=>r.y>p.y+3&&r.y<q.y-3);
  if(side||feedback||between){
   const useLeft=side==='left'||(!side&&!feedback&&!cross);
   const lane=useLeft?Math.max(14,Math.min(...[...positions.values()].map(r=>r.x))-36):Math.min(width-14,Math.max(...[...positions.values()].map(r=>r.x+r.w))+36);
   const x1=useLeft?p.x:p.x+p.w,y1=p.y+p.h/2,x2=useLeft?q.x:q.x+q.w,y2=q.y+q.h/2;
   points=[[x1,y1],[lane,y1],[lane,y2],[x2,y2]];anchor={x:lane,y:(y1+y2)/2};label={x:lane+(useLeft?10:-10),y:anchor.y-8};
  }else{
   // Unequal-height siblings share a row. Cross it only below its tallest card.
   const rowBottom=Math.max(...[...positions.values()].filter(r=>Math.abs(r.y-p.y)<3).map(r=>r.y+r.h));
   const x1=p.x+p.w/2,y1=p.y+p.h,x2=q.x+q.w/2,y2=q.y,mid=(rowBottom+y2)/2;
   points=[[x1,y1],[x1,mid],[x2,mid],[x2,y2]];anchor={x:(x1+x2)/2,y:mid};label={x:anchor.x,y:mid-7};
  }
 }
 const d=points.map(([x,y],i)=>(i?'L':'M')+x+' '+y).join('');
 return {d,points,anchor,label,feedback};
}
