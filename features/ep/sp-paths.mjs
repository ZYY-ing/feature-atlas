import {A,V,C,S,L,edge} from './trace-kit.mjs';
import {refs as r,files as f} from './forward-paths.mjs';
const decoder=V('vllm/model_executor/models/deepseek_v2.py','DeepseekV2DecoderLayer.forward');
const moe=V(decoder.file,'DeepseekV2MoE.forward');
const chunk=V('vllm/model_executor/models/utils.py','sequence_parallel_chunk');
const chunkImpl=V(chunk.file,'sequence_parallel_chunk_impl');
const meta=V(f.upRun,'MoERunner._sequence_parallel_context');
const sizes=V('vllm/forward_context.py','DPMetadata.sp_local_sizes');
const opFile='vllm_ascend/ops/register_custom_ops.py';
const agOp=A(opFile,'_maybe_all_gather_and_maybe_unpad_impl');
const rsOp=A(opFile,'_maybe_pad_and_reduce_impl');
const predicate=(id,row,ref,title,source,slot)=>({id,row,definition:ref,title,purpose:'按当前源码条件进入对应分支。',type:'decision',sources:[source],inspection:{steps:[{sourceIndex:0,title:'判断条件',role:'implementation'}]},...(slot?{slot}:{})});
const node=(id,row,ref,purpose,slot)=>({id,row,definition:ref,purpose,type:'function',sources:[ref],...(slot?{slot}:{})});
const terminal=(id,row,ref,title,items,slot)=>({id,row,definition:ref,title,purpose:'本分支返回主干，继续同一次层执行。',type:'state',sources:items.map(s=>s.source),terminal:{description:'继续主干的下一个模块。',steps:items.map(({source,...s},sourceIndex)=>({...s,sourceIndex}))},...(slot?{slot}:{})});
function modelLayout(g){
 const check=C(decoder,'if self.use_sequence_parallel_moe:',1,0,{occurrence:'first'});
 const spCall=C(decoder,'hidden_states = self.mlp(',4,0,{occurrence:'first'});
 const plain=C(decoder,'hidden_states = self.mlp(hidden_states)',1,0);
 const norm=C(decoder,'hidden_states, residual = self.post_attention_layernorm(',1,0);
 g.nodes=[...g.nodes.slice(0,3),predicate('n3',3,decoder,'本层启用 MoE-SP？',check),
  {...node('sp',4,decoder,'SP：pad → TP ReduceScatter；residual 必要时 chunk，再进入 MoE。',[1,3]),title:'SP 开：准备局部 Token 行'},
  {...node('plain',4,decoder,'保留 Attention 输出布局，经同一归一化进入 MoE。',[4,3]),title:'SP 关：沿原布局执行'},
  node('moe',5,moe,'已分片时不重复 chunk；调用工厂创建的 Runner。'),
  {...g.nodes.at(-1),id:'runner',row:6}];
 g.edges=[...g.edges.slice(0,2),{...g.edges[2],to:'n3'},
  edge('n3','sp','是','conditional',[L(check,'SP 分支条件','branch')]),
  edge('n3','plain','否','conditional',[L(check,'未启用：跳过 RS / chunk','branch')]),
  edge('sp','moe','分片后调用 MoE','dispatch',[
   S(C(decoder,'tp_world_size = get_tensor_model_parallel_world_size()',8,0),'pad / RS 与 residual 分片','implementation'),
   L(chunk,'residual chunk 的包装'),L(chunkImpl,'纯行切分实现'),
   S(norm,'两支共有的归一化','implementation'),S(spCall,'传入 already_sequence_parallel=True')]),
  edge('plain','moe','原布局调用 MoE','dispatch',[S(plain),L(norm,'此前的同一归一化位置','resume')]),
  edge('moe','runner','调用同一个 Runner','dispatch',[
   S(C(moe,'if self.is_sequence_parallel and not already_sequence_parallel:',2,0,{occurrence:'first'}),'防止重复 chunk','implementation'),
   S(C(moe,'final_hidden_states = self.experts(',3,0))])];
 g.description='接续本批模型调用；在 Decoder 内按真实 SP 条件分支，随后汇合到同一个 MoE Runner。两支都经过 post_attention_layernorm。';
}
function metadata(g){
 const check=C(meta,'if ctx.dp_metadata',1,0);
 const oldNodes=g.nodes.map(n=>({...n,row:n.row+3}));
 g.nodes=[node('ctx',0,r.impl,'进入本层的来源尺寸上下文；这里不切张量。'),predicate('metadata?',1,meta,'存在 DPMetadata？',check),
  node('sizes',2,sizes,'按 sp_size 维护来源尺寸；退出时清空 local_sizes。',[1,3]),
  {...node('empty',2,C(meta,'else nullcontext()',1,0),'无 DPMetadata：使用空上下文。',[4,3]),title:'不维护来源尺寸'},...oldNodes];
 g.edges=[edge('ctx','metadata?','进入继承方法','inheritance',[S(C(r.impl,'with self._sequence_parallel_context():',1,0))]),
  edge('metadata?','sizes','有：建立尺寸上下文','conditional',[S(C(meta,'ctx.dp_metadata.sp_local_sizes(',5,0))]),
  edge('metadata?','empty','无：空上下文','conditional',[L(check,'条件为假','branch')]),
  edge('sizes','n0','yield：继续本层','flow',[S(C(sizes,'self.local_sizes = _compute_sp_num_tokens(',3,0),'计算来源尺寸','implementation'),S(C(sizes,'yield self.local_sizes',1,0),'交还层内执行','resume'),L(C(sizes,'finally:',2,0),'层返回后清理尺寸','resume')]),
  edge('empty','n0','继续本层','flow',[S(C(meta,'else nullcontext()',1,0),'空上下文','result')]),...g.edges];
 g.description='先维护本层来源尺寸，再检查共享配置并执行专家。实际条件是有无 DPMetadata；SP 开启时 sp_size=P，关闭时通常为1。两种分支都不再切张量。';
}
function prepareBranches(g,kind){
 const isAG=kind==='ALLGATHER',isMC=kind==='MC2';
 const pf=A(f.pf,(isAG?'PrepareAndFinalizeWithAllGather':isMC?'PrepareAndFinalizeWithMC2':'PrepareAndFinalizeWithAll2All')+'.prepare');
 const check=C(pf,isAG?'if self._use_ep_sequence_parallel():':isMC?'if self.replace_allreduce:':'if not self.replace_allreduce:',1,isAG?0:isMC?2:3,{occurrence:'first'});
 const head=g.nodes.slice(0,2),edges=g.edges.slice(0,2);
 const d=predicate('n2',2,pf,isAG?'MoE 启用 SP？':isMC?'输入已由模型做 SP 分片？':'普通输入（非 SP）？',check);
 if(isAG){
  const ep=A(f.pf,'PrepareAndFinalizeWithAllGather._prepare_with_ep_group'),dp=A(f.pf,'PrepareAndFinalizeWithAllGather._prepare_with_dp_group');
  g.nodes=[...head,d,node('ep',3,ep,'SP：在 Router 前聚合 EP 来源的 X 与 logits。',[1,3]),node('dp',3,dp,'非 SP：按 DP 路径准备输入。',[4,3]),
   terminal('ag',4,agOp,'返回 EP 聚合输入',[S(C(agOp,'x = ep_group.all_gather(x, 0)',14,2),'EP 聚合 / 去补齐','result')],[1,3]),
   terminal('dp-end',4,C(dp,'return MoEPrepareOutput(',8,0),'返回 DP 准备结果',[S(C(dp,'hidden_states = self.moe_config.dp_group.all_gather(hidden_states, 0)',2,0),'DP2 示例的聚合','implementation'),S(C(dp,'return MoEPrepareOutput(',8,0),'准备结果','result')],[4,3])];
  g.edges=[...edges,edge('n2','ep','是：EP 路径','conditional',[S(C(pf,'return self._prepare_with_ep_group(',1,0)),L(A(f.pf,'PrepareAndFinalizeWithAllGather._use_ep_sequence_parallel'),'读取 MoE 的 SP 配置')]),edge('n2','dp','否：DP 路径','conditional',[S(C(pf,'return self._prepare_with_dp_group(',1,0))]),edge('ep','ag','EP 收集','dispatch',[S(C(ep,'hidden_states = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(',2,0)),L({repo:'ascend',file:opFile,symbol:'SP gather op registration',anchor:'op_func=_maybe_all_gather_and_maybe_unpad_impl,',lines:3,before:1},'注册到平台实现','prior')]),edge('dp','dp-end','返回准备结果','flow',[L(C(dp,'return MoEPrepareOutput(',8,0),'返回位置','result')])];
 }else{
  const ret=C(pf,'return MoEPrepareOutput(',7,isMC?3:0);
  g.nodes=[...head,d,{...node('normal',3,pf,'非 SP：按 TP 条件 pad / split，保存恢复尺寸。',[1,3]),title:'普通输入准备'},...(isMC?[{...node('sp',3,pf,'SP：只补齐本地 shard 与 mask，不再次 TP split。',[4,3]),title:'SP 局部输入准备'}]:[]),terminal('ready',4,ret,'返回 MoEPrepareOutput',[S(ret,'返回给主干 Router','result')])];
  const normalItems=isMC?[S(C(pf,'self.num_tokens, _ = hidden_states.shape',19,0,{occurrence:'last'}),'非 SP 的 pad / split','implementation')]:[S(C(pf,'self.num_tokens, _ = hidden_states.shape',2,0),'记录尺寸','implementation'),S(C(pf,'if pad_size > 0:',4,0),'按需 pad','implementation'),S(C(pf,'if self.tp_size > 1:',6,0),'按 TP 取行','implementation')];
  g.edges=[...edges,edge('n2','normal',isMC?'否：普通路径':'是：普通路径','conditional',[L(check,'按当前条件进入非 SP 准备','branch')]),edge('normal','ready','返回局部输入','flow',normalItems)];
  if(isMC)g.edges.push(edge('n2','sp','是：SP 路径','conditional',[L(check,'输入已分片','branch')]),edge('sp','ready','保留有效行 / mask','flow',[S(C(pf,'self.num_tokens = hidden_states.shape[0]',8,0),'局部 pad 与有效 mask','implementation')]));
  else g.edges.push(edge('n2','ready','否：SP 已分片，跳过再切分','conditional',[L(check,'不执行普通 pad / split 块','branch')]));
 }
 g.description='主干 Prepare：replace_allreduce 来自本层 is_sequence_parallel。按真实 SP 条件准备输入，返回后继续同一次 Router / Top-K。';
}
function finalizeBranches(g,kind){
 const isAG=kind==='ALLGATHER',isMC=kind==='MC2';
 const pf=A(f.pf,(isAG?'PrepareAndFinalizeWithAllGather':isMC?'PrepareAndFinalizeWithMC2':'PrepareAndFinalizeWithAll2All')+'.finalize');
 const check=C(pf,isAG?'if self._use_ep_sequence_parallel():':isMC?'if self.replace_allreduce:':'if not self.replace_allreduce:',1,0);
 const head=g.nodes.slice(0,2),edges=g.edges.slice(0,2),d=predicate('n2',2,pf,isAG?'MoE 启用 SP？':isMC?'恢复 SP 局部行？':'普通输入（非 SP）？',check);
 if(isAG){
  const ep=A(f.pf,'PrepareAndFinalizeWithAllGather._finalize_with_ep_group'),dp=A(f.pf,'PrepareAndFinalizeWithAllGather._finalize_with_dp_group');
  g.nodes=[...head,d,node('ep',3,ep,'SP：对同一 Token 的贡献求和并重新分片。',[1,3]),node('dp',3,dp,'非 SP：按 DP 来源恢复。',[4,3]),terminal('rs',4,rsOp,'返回 SP 来源行',[S(C(rsOp,'return ep_group.reduce_scatter(x, 0)',1,4,{occurrence:'first'}),'EP ReduceScatter','result')],[1,3]),terminal('dp-end',4,C(dp,'return hidden_states',1,0),'返回 DP 来源行',[S(C(dp,'if self.moe_config.dp_size > 1:',3,0),'DP2 / PCP1 示例的归约与截取','implementation'),S(C(dp,'return hidden_states',1,0),'返回恢复结果','result')],[4,3])];
  g.edges=[...edges,edge('n2','ep','是：EP 恢复','conditional',[S(C(pf,'return self._finalize_with_ep_group(',1,0))]),edge('n2','dp','否：DP 恢复','conditional',[S(C(pf,'return self._finalize_with_dp_group(',1,0))]),edge('ep','rs','归约并分片','dispatch',[S(C(ep,'hidden_states = torch.ops.vllm.maybe_pad_and_reduce(',1,0)),L({repo:'ascend',file:opFile,symbol:'SP reduce op registration',anchor:'op_func=_maybe_pad_and_reduce_impl,',lines:3,before:1},'注册到平台实现','prior')]),edge('dp','dp-end','返回恢复结果','flow',[L(C(dp,'return hidden_states',1,0),'返回位置','result')])];
 }else if(isMC){
  const parent=A(f.pf,'PrepareAndFinalizeWithAll2All.finalize');
  g.nodes=[...head,d,terminal('sp',3,C(pf,'return hidden_states[: self.num_tokens]',1,0),'SP：恢复本地有效行',[S(C(pf,'return hidden_states[: self.num_tokens]',1,0),'裁去局部补齐','result')],[1,3]),node('normal',3,parent,'非 SP：委托 All2All 父类恢复 TP 输入布局。',[4,3]),terminal('normal-end',4,C(parent,'return hidden_states',1,0),'普通路径返回',[S(C(parent,'dist.all_gather(',6,0),'TP>1 时 gather，并按需去 pad','implementation'),S(C(parent,'return hidden_states',1,0),'返回结果','result')],[4,3])];
  g.edges=[...edges,edge('n2','sp','是：局部截取','conditional',[L(check,'SP 分支','branch')]),edge('n2','normal','否：父类恢复','inheritance',[S(C(pf,'return super().finalize(',1,0))]),edge('normal','normal-end','返回恢复结果','flow',[L(C(parent,'return hidden_states',1,0),'父类返回位置','result')])];
 }else{
  const ret=C(pf,'return hidden_states',1,0);
  g.nodes=[...head,d,{...node('normal',3,pf,'非 SP：TP>1 时收集分片，再按原尺寸去 pad。'),title:'恢复普通 TP 布局'},terminal('ready',4,ret,'返回来源布局',[S(ret,'返回 routed_out','result')])];
  g.edges=[...edges,edge('n2','normal','是：恢复普通布局','conditional',[L(check,'非 SP 分支','branch')]),edge('normal','ready','返回结果','flow',[S(C(pf,'dist.all_gather(',6,0),'TP gather 与按需去 pad','implementation')]),edge('n2','ready','否：SP 跳过 TP gather','conditional',[L(check,'保持 SP 来源行','branch')])];
 }
 g.description='主干 Finalize：使用与 Prepare 配对的 SP 状态。AG 用 EP 归约再分片；A2A / MC2 保持或截取本地来源行，避免重复 TP gather。';
}
export function integrateSPPaths(paths){
 const get=id=>paths.find(p=>p.id===id);
 modelLayout(get('context-moe-entry'));metadata(get('forward-entry-routed'));
 const input=get('input-forward-entry').nodes.find(n=>n.id==='n3');
 const signature=C(r.impl,'def _forward_impl(',7,0);
 input.sources=[signature];input.terminal={description:'下一圆点进入尺寸上下文与专家分支。',steps:[{sourceIndex:0,title:'统一实现入口',role:'result'}]};input.purpose='进入统一实现；下一圆点维护尺寸并进入本层专家分支。';
 for(const g of paths){
  const kind=g.id.startsWith('allgather-')?'ALLGATHER':g.id.startsWith('mc2-')||g.id.startsWith('fused-mc2-')?'MC2':g.id.startsWith('alltoall-')?'ALLTOALL':null;
  if(kind&&g.boundary.to==='prepare')prepareBranches(g,kind);
  if(kind&&g.boundary.to==='finalize')finalizeBranches(g,kind);
 }
}
