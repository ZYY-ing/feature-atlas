// A worked state transition, not an execution trace or a tensor dump.
const ascend={repo:'vllm-project/vllm-ascend',sha:'b54afa62e8554caee22715d90ffe6a018d541b42',file:'vllm_ascend/distributed/eplb/eplb_state.py'};
const upstream={repo:'vllm-project/vllm',sha:'6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8',file:'vllm/distributed/eplb/eplb_state.py'};
const source=(ref,start,end)=>({...ref,start,end});
const initial={start:0,write:0,p:2,count:3,tick:3,mask:[0,1,1],slots:[-1,0,1],data:['历史 A','历史 B','旧数据'],pass:'本批 C'};
const marked={...initial,mask:[1,1,1],slots:[2,0,1]};
const advanced={...marked,start:1,write:1};
const copied={...advanced,p:0,data:['历史 A','历史 B','本批 C'],pass:'已清零'};
const finished={...copied,tick:4};
export const stepWindowExample={
 type:'window-walkthrough',caption:'跟着本批 C 走一遍 step()',capacity:3,interval:6,
 intro:'C 就是同一批 a～d 的本次负载。窗口已满；W=3、间隔=6，仅用于演示。',
 frames:[
  {title:'进入 Ascend step()',owner:'Ascend',note:'本步有效：6 − 3 ≤ 3，且阶段匹配。先看两套指针的位置。',operation:'本例：非 dummy / profile，映射未变，无待提交异步结果，关闭日志。',state:initial,source:source(ascend,491,511)},
  {title:'先记“数据将放在哪”',owner:'Ascend',note:'在时间槽 0 标记有效，并指向上游数据槽 2。此时还没复制负载。',operation:'mask[0] = 1；slots[0] = 2',state:marked,activeTime:0,source:source(ascend,511,514)},
  {title:'移动时间指针 → super().step()',owner:'Ascend → vLLM',note:'窗口已满，最旧位置和待写位置都前进一格；占用槽数仍为 3。',operation:'start：0 → 1；write：0 → 1；按时间读：1 → 2 → 0',state:advanced,source:source(ascend,515,526)},
  {title:'上游写入实际负载',owner:'vLLM',note:'将本批 C 复制到数据槽 2，清零本步计数；数据写指针回到槽 0。',operation:'window[2] ← pass；pass 清零；p：2 → 0',state:copied,activeData:2,source:source(upstream,757,770)},
  {title:'推进重排时钟，再返回',owner:'vLLM',note:'计数 3 → 4，还没到 6，本次不请求重排；更新后续采样开关。',operation:'异步全组就绪才提交；到 6 且无在途事务才 self.rearrange() → Ascend。',state:finished,source:source(upstream,772,809)},
  {title:'再看下一步 dummy',owner:'Ascend → vLLM',note:'时间槽照样前进，但不写实际负载。两套指针因此会不同步。',operation:'mask[1]=0，slots[1]=−1；start/write → 2；p 仍为 0；重排计数 → 5',state:{...finished,start:2,write:2,tick:5,mask:[1,0,1],slots:[2,-1,1]},activeTime:1,source:source(ascend,505,526),extraSource:source(upstream,757,776)}
 ],
 legend:[
  ['W','expert_load_window_size','窗口容量，来自 window_size'],
  ['间隔','expert_rearrangement_step_interval','来自 step_interval'],
  ['start','_load_stats_window_start_index','最旧时间槽'],
  ['write','_load_stats_window_write_index','下一待写时间槽'],
  ['占用槽数','_num_recorded_load_steps','含无样本占位，最多 W'],
  ['mask[i]','_local_load_collection_mask[i]','本 rank 该时间槽有无有效样本'],
  ['slots[i]','_physical_load_sample_slots[i]','指向上游数据槽；−1 表示无样本'],
  ['p','expert_load_window_step','上游数据的下一写入槽'],
  ['pass / window','expert_load_pass / expert_load_window','本步计数 / 历史负载'],
  ['重排计数','expert_rearrangement_step','各 EP rank 一致，dummy 也加 1']
 ],
 boundary:'本例走 STAIR 自定义统计。新映射生效后先清除旧时间标记；profile 不走此窗口推进；日志采样条件与提交接口差异见源码。'
};
