import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {routeSceneEdge} from '../app/graph-routing.js';
const atlas=JSON.parse(fs.readFileSync('features/ep/generated/atlas.json','utf8'));
const onSegment=({x,y},a,b)=>Math.abs((x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]))<1e-6&&x>=Math.min(a[0],b[0])-1e-6&&x<=Math.max(a[0],b[0])+1e-6&&y>=Math.min(a[1],b[1])-1e-6&&y<=Math.max(a[1],b[1])+1e-6;
const crosses=(a,b,r)=>a[0]===b[0]?a[0]>r.x&&a[0]<r.x+r.w&&Math.max(a[1],b[1])>r.y&&Math.min(a[1],b[1])<r.y+r.h:a[1]>r.y&&a[1]<r.y+r.h&&Math.max(a[0],b[0])>r.x&&Math.min(a[0],b[0])<r.x+r.w;
test('all source-chain markers sit on their routed line, including branches and bypasses',()=>{
 for(const scene of atlas.scenes)for(const view of [scene,...Object.values(scene.variants||{})]){
  if(!view.connectors?.length)continue;
  const positions=new Map();let y=88;
  view.rows.forEach((row,i)=>{let bottom=y;row.forEach((id,col)=>{if(!id)return;const h=112+(i%2)*24+(id==='routed'?90:0);positions.set(id,{x:75+col*310,y,w:245,h});bottom=Math.max(bottom,y+h)});y=bottom+72});
  for(const c of view.connectors.filter(c=>c.from)){
   assert.ok(view.edges.some(e=>e[0]===c.from&&e[1]===c.to),c.path);
   const route=routeSceneEdge({from:positions.get(c.from),to:positions.get(c.to),positions,width:720,side:c.side});
   assert.ok(route.points.slice(1).some((b,i)=>onSegment(route.anchor,route.points[i],b)),c.path+': floating marker');
   for(const [id,r] of positions){assert.ok(!(route.anchor.x>r.x&&route.anchor.x<r.x+r.w&&route.anchor.y>r.y&&route.anchor.y<r.y+r.h),c.path+': marker inside '+id);for(let i=1;i<route.points.length;i++)assert.ok(!crosses(route.points[i-1],route.points[i],r),c.path+': line through '+id)}
  }
 }
});
test('shared is reached through the same execution implementation as routed',()=>{
 const s=atlas.scenes.find(s=>s.id==='forward');
 assert.ok(s.edges.some(e=>e[0]==='transform'&&e[1]==='forward-entry'));
 for(const to of ['routed','shared'])assert.ok(s.connectors.some(c=>c.from==='forward-entry'&&c.to===to));
 assert.ok(!s.edges.some(e=>e[0]==='runner'&&e[1]==='shared'));
 const p=atlas.transitionPaths.find(p=>p.id==='input-forward-entry');
 assert.ok(p.nodes.some(n=>n.definition.symbol==='_moe_forward'));
 assert.ok(p.nodes.some(n=>n.definition.symbol==='_moe_forward_shared'));
 assert.equal(p.nodes.filter(n=>n.definition.symbol==='AscendMoERunner._forward_impl').length,1);
});
