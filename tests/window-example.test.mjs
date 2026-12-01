import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {stepWindowExample as example} from '../features/ep/window-example.mjs';
import {bindWalkthroughs,walkthroughHtml} from '../app/example-walkthrough.js';

test('window example separates time slots, data writes and dummy clock advancement',()=>{
 const [entry,mark,advance,copy,finish,dummy]=example.frames.map(f=>f.state);
 assert.deepEqual(entry.slots,[-1,0,1]);
 assert.equal(mark.slots[entry.write],entry.p);assert.deepEqual(mark.data,entry.data);
 assert.equal(advance.start,(entry.start+1)%example.capacity);assert.equal(advance.p,entry.p);
 assert.equal(copy.data[entry.p],'本批 C');assert.equal(copy.pass,'已清零');assert.equal(copy.p,(entry.p+1)%example.capacity);
 assert.equal(finish.tick,entry.tick+1);assert.ok(finish.tick<example.interval);
 assert.equal(dummy.slots[finish.write],-1);assert.equal(dummy.mask[finish.write],0);
 assert.equal(dummy.p,finish.p);assert.deepEqual(dummy.data,finish.data);assert.equal(dummy.tick,finish.tick+1);
 const atlas=JSON.parse(fs.readFileSync('features/ep/generated/atlas.json','utf8'));
 const step=atlas.nodes.find(n=>n.id==='step');
 assert.ok(step.sources.some(s=>s.repo==='vllm-project/vllm'&&s.start===757&&s.end===809));
 assert.equal(step.evidence.end,526);assert.ok(!step.lesson.relatedFeatures?.length);
 for(const frame of example.frames)for(const s of [frame.source,frame.extraSource].filter(Boolean)){
  const f=Object.values(atlas.sourceFiles).find(f=>f.repo===s.repo&&f.sha===s.sha&&f.file===s.file);assert.ok(f);
  const code=JSON.parse(fs.readFileSync('features/ep/generated/'+f.url,'utf8')).code.split('\n');
  assert.ok(s.start>0&&s.end<=code.length);assert.ok(code.slice(s.start-1,s.end).some(l=>l.includes('step')||l.includes('is_dummy')||l.includes('index')||l.includes('should_record')));
 }
});

test('walkthrough controls stop at boundaries and reset without changing source data',()=>{
 const selectors=['.walk-frame','[data-walk-prev]','[data-walk-next]','[data-walk-count]','[data-walk-restart]'];
 const elements=Object.fromEntries(selectors.map(s=>[s,{}]));const element={querySelector:s=>elements[s]};
 bindWalkthroughs({querySelectorAll:()=>[element]},[example]);
 const before=JSON.stringify(example);
 for(let i=0;i<example.frames.length+2;i++)elements['[data-walk-next]'].onclick();
 assert.equal(elements['[data-walk-count]'].textContent,'6 / 6');assert.equal(elements['[data-walk-next]'].disabled,true);
 assert.match(elements['.walk-frame'].innerHTML,/再看下一步 dummy/);
 elements['[data-walk-restart]'].onclick();assert.equal(elements['[data-walk-count]'].textContent,'1 / 6');assert.equal(elements['[data-walk-prev]'].disabled,true);
 assert.equal(JSON.stringify(example),before);assert.match(walkthroughHtml(example),/data-walkthrough/);
});
