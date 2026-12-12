'use strict';
const $ = id => document.getElementById(id);
const fragment = new URLSearchParams(location.hash.slice(1));
if (fragment.get('token')) { sessionStorage.setItem('training-token', fragment.get('token')); history.replaceState(null, '', location.pathname); }
let sourceHash = null;
let baseline = null, initial = null, protocol = null, currentJob = null, gpuData = [], browseTarget = null, browseState = null, loadingVersion = 0;
let paperTrial = 'none', paperAutoDelta = false;
let tomatoBaseline = null, featureSuffix = '';
let bcMode = false;
const bcBaseline = 'training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1';
const fields = new Map();
const groupedSamplingModes = new Set(['weighted_replacement', 'stratified_batch_shuffle', 'stratified_batch_replacement']);
function isGroupedSamplingMode(mode) { return groupedSamplingModes.has(mode); }
const terminal = new Set(['completed', 'failed', 'stopped', 'interrupted']);
const statusNames = {queued:'等待准备', waiting_gpu:'排队等卡', running:'运行中', completed:'训练完成', failed:'失败', stopped:'已停止', interrupted:'已中断', orphaned:'管理进程中断，子进程仍运行'};
const definitions = {
  identity: [['owner','配置负责人','text'],['exp_name','实验名称','text']],
  data: [['dataset_root','数据集目录（每行一个，可先添加父目录再识别）','paths'],['repo_id','数据集 repo_id','text'],['dataset_version','数据版本','text'],['sources','数据来源（每行一项）','lines'],['assets_dir','归一化统计父目录','path'],['asset_id','统计名称 asset_id','text']],
  train: [['action_semantics','动作监督','action-semantics'],['batch_size','全局 batch size','int'],['num_train_steps','训练步数','int'],['peak_lr','峰值学习率','float'],['decay_lr','末尾学习率','float'],['warmup_steps','Warmup 步数','int'],['decay_steps','学习率衰减步数','int'],['num_workers','数据 workers','int'],['fsdp_devices','FSDP 分片数','int'],['action_horizon','动作 horizon','int'],['rtc_max_delay','Train RTC 最大延迟（动作步，0=关闭）','int']],
  advanced: [['log_interval','日志间隔','int'],['save_interval','权重保存间隔','int'],['keep_period','长期保留间隔（空=关闭）','optional-int'],['seed','总 seed','int'],['model_seed','模型 seed','int'],['data_seed','采样 seed','int'],['augmentation_seed','增强 seed','int'],['weight_decay','Weight decay','float'],['clip_gradient_norm','梯度裁剪','float'],['save_before_step','分阶段保存切换步数','int'],['save_steps_before','切换前保存步数（逗号分隔）','ints'],['save_interval_after','切换后保存间隔','int']],
  runtime: [['weight_path','基础权重 params 路径 / URL','path'],['project_name','W&B 项目','text'],['stats_batch_size','统计计算 batch size','int']],
};
function node(tag, text, cls) { const el=document.createElement(tag); if(text!==undefined) el.textContent=text; if(cls) el.className=cls; return el; }
function notice(text, error=false) { $('notice').textContent=text; $('notice').className='notice'+(error?' error':''); }
async function api(path, data) {
  const options={headers:{'X-Training-Token':sessionStorage.getItem('training-token')||''}};
  if(data!==undefined){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(data);}
  const response=await fetch(path,options);const result=await response.json();if(!response.ok)throw Error(result.error||'请求失败');return result;
}
async function perform(callback, button) { if(button)button.disabled=true; try{await callback();}catch(error){notice(error.message,true);}finally{if(button)button.disabled=false;} }
function selectedGPUs(){return [...document.querySelectorAll('#gpus input:checked')].map(input=>input.value);}
function updatePath(){
  if(!baseline||!fields.has('owner')||!initial)return;
  if(bcMode){$('save-location').textContent='自动冻结所选示范与 DAgger；数据变化时生成新配置与统计，原实验保留。';return;}
  renderGroupProbabilities();
  try{
    const values=request().values, runFields=new Set(['exp_name','dataset_root','assets_dir','asset_id','project_name','dataset_roots']);
    const changed=Object.keys(initial).filter(k=>!runFields.has(k)&&JSON.stringify(values[k])!==JSON.stringify(initial[k]));
    const task=baseline.split('.')[2];
    $('save-location').textContent=changed.length
      ? '参数已修改，将新建：training_configs/experiments/'+task+'/template/'+fields.get('owner').input.value+'/'+fields.get('exp_name').input.value+'.py'
      : '复用配置：'+baseline.replaceAll('.','/')+'.py（本次运行单独记录）';
  }catch{$('save-location').textContent='填写完整参数后可预览保存方式。';}
}
function independentStats(){const suffix=fields.get('action_semantics').input.value==='delta'?'_delta':'';fields.get('asset_id').input.value='ui_'+fields.get('owner').input.value+'_'+fields.get('exp_name').input.value+suffix;fields.get('asset_id').input.dispatchEvent(new Event('input'));}
function addField(container, definition, value, original) {
  const [key,label,type]=definition; const wrapper=node('label',label,(['path','paths','lines'].includes(type))?'full':'');
  const input=document.createElement(['lines','paths'].includes(type)?'textarea':type==='action-semantics'?'select':'input');input.id='field-'+key;input.name=key;
  if(type==='action-semantics'){
    for(const [mode,text] of [['absolute','absolute · 原始绝对目标'],['delta','delta · 手臂目标减当前状态，手部保持绝对目标']]){const option=node('option',text);option.value=mode;input.append(option);}
    if(!protocol.delta_available){input.querySelector('[value=delta]').disabled=true;wrapper.append(node('small','当前仅 Sharpa 支持 delta。','default'));}
    input.querySelector('[value=absolute]').disabled=paperTrial!=='none';
  }
  if(['int','float','optional-int'].includes(type)){input.type='number';input.step=type==='float'?'any':'1';}
  if(key==='rtc_max_delay'){
    input.min='0';
    wrapper.append(node('small',`训练时均匀抽取 0 到此值的干净动作前缀（含上限），必须小于 horizon。${protocol.action_hz} Hz 下每步约 ${(1000/protocol.action_hz).toFixed(1)} ms；开启后使用新实验名。`,'default'));
  }
  input.value=Array.isArray(value)?value.join(type==='lines'?'\n':', '):(value??'');
  const wrap=['path','paths'].includes(type)?node('div',undefined,'path-input'):wrapper;wrap.append(input);
  let browseButton;
  if(['path','paths'].includes(type)){browseButton=node('button','浏览');browseButton.type='button';browseButton.addEventListener('click',()=>perform(()=>openBrowser(input)));wrap.append(browseButton);wrapper.append(wrap);}
  if(original!==undefined){wrapper.append(node('small','来源值：'+(Array.isArray(original)?original.join(', '):(original??'关闭')),'default'));}
  input.addEventListener('input',()=>{input.classList.toggle('changed',original!==undefined&&input.value!==(Array.isArray(original)?original.join(type==='lines'?'\n':', '):String(original??'')));updatePath();});
  if(['rtc_max_delay','action_semantics','assets_dir','asset_id'].includes(key))input.addEventListener('input',renderProtocol);
  if(key==='dataset_root')input.addEventListener('input',()=>{$('groups-result').textContent='数据目录已变更，请重新读取或核对分组编号。';});
  if(key==='action_horizon'){input.addEventListener('change',()=>{if(Number(input.value)!==initial.action_horizon)independentStats();});}
  if(key==='action_semantics')input.addEventListener('change',()=>{
    const old=input.dataset.previous||initial.action_semantics, name=fields.get('exp_name').input;
    if(name.value.includes('_'+old+'_'))name.value=name.value.replace('_'+old+'_','_'+input.value+'_');
    else if(name.value.endsWith('_'+old))name.value=name.value.slice(0,-old.length)+input.value;
    name.dispatchEvent(new Event('input'));input.dataset.previous=input.value;input.dispatchEvent(new Event('input'));independentStats();
  });
  fields.set(key,{input,type,browseButton});container.append(wrapper);
}
function fillForm(result) {
  $('wandb-mode').value='offline';
  $('dataset-candidates').replaceChildren();$('apply-datasets').classList.add('hidden');
  $('groups-result').textContent='';
  initial=result.values;sourceHash=result.source_sha256;protocol=result.protocol;fields.clear();
  paperTrial=initial.paper_trial||'none';
  paperAutoDelta=false;
  featureSuffix='';
  $('training-input-options').classList.toggle('hidden',!('prompt_mode' in initial));
  $('prompt-mode').value=initial.prompt_mode??'stage';
  $('video-views').value=String(initial.video_views??4);
  $('training-method').value=initial.training_method??'fullft';
  $('training-method').parentElement.classList.toggle('hidden',!('training_method' in initial));
  for(const option of $('video-views').options)option.disabled=!(protocol.available_video_views||[3,4]).includes(Number(option.value));
  $('dataset-release-options').classList.toggle('hidden',!protocol.task_profile);
  $('dataset-release-path').value=protocol.dataset_manifest||'';
  for(const [section,defs] of Object.entries(definitions)){
    const container=$(section+'-fields');container.replaceChildren();
    for(const definition of defs){const key=definition[0];if(section==='advanced'&&!(key in initial))continue;let value=initial[key];if(key==='dataset_root')value=(initial.dataset_roots||[initial.dataset_root]).join('\n');if(key==='owner')value=result.owner;if(key==='exp_name')value=result.suggested_exp_name;if(key==='stats_batch_size')value=512;addField(container,definition,value,initial[key]);}
  }
  renderProtocol();
  if(result.shared_weights){const button=node('button','使用服务器公共权重','text-button');button.addEventListener('click',()=>{fields.get('weight_path').input.value=result.shared_weights;fields.get('weight_path').input.dispatchEvent(new Event('input'));});$('runtime-fields').append(button);}
  $('sampling-mode').value=initial.sampling_mode;$('groups').replaceChildren();for(const group of initial.sampling_groups)addGroup(group);
  $('groups-panel').classList.toggle('hidden',!isGroupedSamplingMode(initial.sampling_mode));
  syncPaperControls();
  $('tomato-training').classList.toggle('hidden',!tomatoBaseline||baseline===tomatoBaseline);
  fields.get('exp_name').input.dispatchEvent(new Event('input'));updatePath();
}
function paperAlgorithm(){
  if(paperTrial==='none')return null;
  const modes={t0:['global_quantile',0],t1:['timestamp_zscore_arms',0],t2:['global_quantile',.5],t3:['timestamp_zscore_arms',.5],tg:['global_zscore_arms',0]};
  const pair=modes[paperTrial];if(!pair)return protocol.paper_algorithm;
  const same=paperTrial===initial.paper_trial&&fields.get('asset_id')?.input.value===initial.asset_id&&fields.get('assets_dir')?.input.value===initial.assets_dir;
  return {mode:pair[0],beta:pair[1],asset_sha256:same?protocol.paper_algorithm?.asset_sha256:null};
}
function renderProtocol(){
  const selectable='prompt_mode' in initial;
  const global=selectable&&$('prompt-mode').value==='global';
  const cameraCount=selectable?Number($('video-views').value):protocol.cameras.length;
  const prompt=selectable?(global?protocol.global_prompt:protocol.stage_prompt):protocol.prompt;
  $('protocol').replaceChildren(node('div',`${cameraCount} 路 RGB · ${protocol.action_dim} 维动作 · 模型 ${protocol.model_action_dim} 维 · ${protocol.action_hz} Hz · 来源监督 ${protocol.actions}`),node('div',(global?'全局 Prompt：':'英文 prompt 示例：')+prompt));
  if(protocol.bc_sources?.length){
    const method={fullft:'VLM＋动作专家全参',vlm_lora_expert_full:'VLM LoRA＋动作专家全量',dual_lora:'VLM＋动作专家双 LoRA'}[protocol.bc_training_method||'fullft'];
    $('protocol').append(node('p','训练方式：'+method+(protocol.bc_initialization?'；加载已有专家权重，保留原归一化。':'')));
    $('protocol').append(node('div','BC 混训 · 固定 30Hz · 在采样策略中调整 demo / bc 权重，默认 7:3，5:5 为对照；比例按有效起点采样，不按包数。'));
    for(const source of protocol.bc_sources){
      const detail=source.role==='bc'?` · 原因 ${(source.reasons||[]).join(' / ')||'旧版'} · 接管 ${source.corrections??'未登记'} · 指令来源 ${(source.prompt_sources||[]).join(' / ')||'旧版控制上下文'}`:'';
      $('protocol').append(node('div',`${source.role} · ${source.episodes} 个片段 · ${source.eligible_starts} 个有效起点${detail} · ${source.root}`));
    }
  }
  const current=key=>fields.get(key)?.input.value??initial[key], paper=paperAlgorithm();
  $('protocol').append(node('div',`${paper?'Paper 专用配置':'普通 π0.5'} · RTC 最大延迟 ${current('rtc_max_delay')} 步 · 动作监督 ${current('action_semantics')}`),node('div','统计资产：'+current('assets_dir')+'/'+current('asset_id')));
  if(paper)$('protocol').append(node('div',`Paper mode=${paper.mode} · beta=${paper.beta} · bundle SHA256=${paper.asset_sha256||'待计算'}`));
  if(protocol.subtask_variant||protocol.task_profile){
    const episodeCount=protocol.training_episodes??'待载入', frameCount=protocol.training_frames??'待载入';
    $('protocol').append(node('div',`${protocol.prompt_profile||'revision2'} · 全部${episodeCount}条 / ${frameCount}帧训练 · 无验证测试留出 · 无Agent · ${initial.action_horizon}步动作窗口`));
    $('protocol').append(node('div','训练环境：JAX=cuda · PREALLOCATE=false · MEM_FRACTION=0.90 · 公共NCCL 2.31.2'));
    if(protocol.bundle_missing)$('protocol').append(node('div','当前机器尚未绑定已准备的数据版本。可预览参数，请载入对应流程的数据版本清单后训练。'));
    const texts=global?[]:Object.values(protocol.action_prompts||{});
    if(texts.length)for(const [i,text] of texts.entries())$('protocol').append(node('div',`${i+1}. ${text}`));
  }else if(protocol.task_view)$('protocol').append(node('div','保留来源配置的任务筛选 / prompt 规则（见最终配置）。'));
}
function inputChanges(){
  if(!('prompt_mode' in initial))return [];
  const changes=[];
  if($('prompt-mode').value!==initial.prompt_mode)changes.push($('prompt-mode').value);
  if(Number($('video-views').value)!==initial.video_views)changes.push('rgb'+$('video-views').value);
  if('training_method' in initial&&$('training-method').value!==initial.training_method)changes.push($('training-method').value);
  return changes;
}
function syncPaperControls(){
  const active=paperTrial!=='none';
  const lockSampling=active&&!protocol.paper_weighted_sampling;
  const paperAvailable=protocol.task_profile?$('training-method')?.value!=='lora':protocol.paper_available;
  $('paper-fields').classList.toggle('hidden',!paperAvailable);
  $('paper-timestamp').checked=['t1','t3'].includes(paperTrial);
  $('paper-correlated').checked=['t2','t3'].includes(paperTrial);
  for(const id of ['paper-timestamp','paper-correlated'])$(id).disabled=paperTrial==='custom';
  $('paper-summary').textContent={
    none:'来源归一化 · 独立高斯噪声',
    t0:'T0 · 全局分位数归一化 · 独立高斯噪声',
    t1:'T1 · 双臂逐时间步 Z-score · 独立高斯噪声',
    t2:'T2 · 全局分位数归一化 · 相关高斯噪声 β=0.5',
    t3:'T3 · 双臂逐时间步 Z-score · 相关高斯噪声 β=0.5',
    tg:'TG · 双臂全局 Z-score · 独立高斯噪声',
    custom:'保留来源配置的归一化与相关噪声',
  }[paperTrial];
  const locked=new Set(protocol.locked_fields||[]);
  if((active&&protocol.paper_available)||inputChanges().length){locked.delete('assets_dir');locked.delete('asset_id');}
  for(const [key,{input,browseButton}] of fields){
    input.disabled=locked.has(key);
    if(browseButton)browseButton.disabled=input.disabled;
  }
  for(const id of ['discover-datasets','apply-datasets'])$(id).disabled=locked.has('dataset_root');
  $('new-stats').disabled=locked.has('asset_id');
  $('sampling-mode').disabled=locked.has('sampling_mode');
  const action=fields.get('action_semantics').input;
  action.querySelector('[value=absolute]').disabled=active;
  if(active)action.value='delta';
  for(const mode of groupedSamplingModes)$('sampling-mode').querySelector(`[value=${mode}]`).disabled=lockSampling;
  if(lockSampling){
    $('sampling-mode').value='epoch_shuffle';
    $('groups').replaceChildren();
    $('groups-panel').classList.add('hidden');
  }
  $('detect-groups').textContent=protocol.bundle_grouping?'按来源读取 A/B 分组':'从数据读取分组';
  $('group-source-help').textContent=protocol.bundle_grouping
    ?'按冻结训练包中的 A/B 来源填入训练 episode 编号，也可以手动划分。启用 T1/T2/T3 时，各组只从完整动作窗口抽样。权重只改变训练抽样比例，归一化统计和噪声估计仍等权。'
    :'单数据集按转换来源识别，多数据集按每个目录分组。读取后保留同名组的权重，新组权重为 1。';
}
function changePaperFeatures(){
  const timestamp=$('paper-timestamp').checked, correlated=$('paper-correlated').checked;
  const wasPaper=paperTrial!=='none';
  paperTrial=timestamp?(correlated?'t3':'t1'):(correlated?'t2':'none');
  const active=paperTrial!=='none';
  if(wasPaper!==active){
    const action=fields.get('action_semantics').input;
    const name=fields.get('exp_name').input;
    if(active&&action.value==='absolute'){
      paperAutoDelta=true;
      action.value='delta';
      name.value=name.value.replace(/_absolute(?=_|$)/,'_delta');
    }else if(!active&&paperAutoDelta){
      paperAutoDelta=false;
      action.value='absolute';
      name.value=name.value.replace(/_delta(?=_|$)/,'_absolute');
    }
    action.dispatchEvent(new Event('input'));
    if(isGroupedSamplingMode($('sampling-mode').value)){
      $('groups-result').textContent='可用动作窗口规则已变更，请核对分组或检查数据与统计。';
    }
  }
  updateFeatureSelection();
}
function updateFeatureSelection(){
  syncPaperControls();
  const changes=inputChanges();
  if(paperTrial!==(initial.paper_trial||'none'))changes.push('paper_'+paperTrial);
  const name=fields.get('exp_name').input;
  if(featureSuffix&&name.value.endsWith(featureSuffix))name.value=name.value.slice(0,-featureSuffix.length);
  featureSuffix=changes.length?'_'+changes.join('_'):'';
  name.value+=featureSuffix;
  const sameData=datasetPaths(fields.get('dataset_root').input.value).join('\n')===(initial.dataset_roots||[initial.dataset_root]).join('\n');
  const sameStatistics=sameData&&fields.get('action_semantics').input.value===initial.action_semantics
    &&Number(fields.get('action_horizon').input.value)===initial.action_horizon;
  if(!changes.length&&sameStatistics){
    for(const key of ['assets_dir','asset_id'])fields.get(key).input.value=initial[key];
    fields.get('asset_id').input.dispatchEvent(new Event('input'));
  }else independentStats();
  renderProtocol();
  name.dispatchEvent(new Event('input'));
}
async function chooseBaseline(module){
  bcMode=false;syncBcMode();
  const version=++loadingVersion;$('start').disabled=true;
  try{const result=await api('/api/baseline?id='+encodeURIComponent(module));if(version!==loadingVersion)return;baseline=module;fillForm(result);for(const el of document.querySelectorAll('#baseline-list button, #personal-list button'))el.classList.toggle('selected',el.dataset.id===module);}
  finally{if(version===loadingVersion)$('start').disabled=Boolean(protocol?.bundle_missing);}
}
function parseIds(text){
  if(!text.trim())return [];
  const result=[];for(const part of text.split(/[,，\s]+/).filter(Boolean)){
    if(/^\d+$/.test(part)){result.push(Number(part));continue;}
    const range=/^(\d+)-(\d+)$/.exec(part);if(!range)throw Error('episode 编号需为整数、逗号分隔或区间，例如 0,2,4-8');const start=Number(range[1]),end=Number(range[2]);if(end<start||end-start>100000)throw Error('episode 区间无效');for(let i=start;i<=end;i++)result.push(i);
  }return result;
}
function appendDatasetPath(current,path){const original=(initial.dataset_roots||[initial.dataset_root]).join('\n');return current===original?path:[...new Set([...datasetPaths(current),path])].join('\n');}
function datasetPaths(text){return text.split('\n').map(p=>p.trim()).filter(Boolean);}
async function discoverDatasets(){
  if(!baseline)throw Error('请先选择配置');
  const version=loadingVersion, input=fields.get('dataset_root').input, original=input.value;
  const result=await api('/api/discover-datasets',{roots:datasetPaths(original)});
  if(version!==loadingVersion||input.value!==original)throw Error('目录或配置已修改，请重新识别');
  $('dataset-candidates').replaceChildren();
  for(const item of result.datasets){
    const label=node('label',undefined,'check'),check=node('input');check.type='checkbox';check.value=item.root;check.checked=item.selected;
    label.append(check,node('span',`${item.root} · ${item.episodes} 条 / ${item.frames} 帧 · ${item.fps} Hz${item.note?' · '+item.note:''}`));$('dataset-candidates').append(label);
  }
  $('apply-datasets').classList.remove('hidden');$('dataset-candidates').dataset.input=original;
  notice('已发现 '+result.datasets.length+' 个数据集，请核对勾选后点击“应用选中数据集”。'+result.warnings.join('；'));
}
function applyDatasets(){
  if(fields.get('dataset_root').input.value!==$('dataset-candidates').dataset.input)throw Error('目录已修改，请重新识别');
  const roots=[...$('dataset-candidates').querySelectorAll('input:checked')].map(el=>el.value);
  if(!roots.length)throw Error('请至少勾选一个数据集');
  fields.get('dataset_root').input.value=roots.join('\n');fields.get('dataset_root').input.dispatchEvent(new Event('input'));
  fields.get('sources').input.value=roots.join('\n');fields.get('sources').input.dispatchEvent(new Event('input'));
  independentStats();$('groups').replaceChildren();
  if(isGroupedSamplingMode($('sampling-mode').value))notice('已更新数据组合并清空旧分组，请点击“从数据读取分组”设置权重。');
  else notice('已应用 '+roots.length+' 个数据集，将联合计算独立归一化统计。请核对数据版本和 repo_id。');
  $('apply-datasets').classList.add('hidden');$('dataset-candidates').replaceChildren();updatePath();
}
function formatIds(ids){
  const sorted=[...new Set(ids)].sort((a,b)=>a-b), ranges=[];
  for(let i=0;i<sorted.length;i++){const start=sorted[i];let end=start;while(i+1<sorted.length&&sorted[i+1]===end+1)end=sorted[++i];ranges.push(start===end?String(start):start+'-'+end);}
  return ranges.join(',');
}
function groupInputs(){return [...$('groups').children].map(row=>Object.fromEntries([...row.querySelectorAll('input')].map(input=>[input.dataset.key,input.value])));}
function groupShares(groups){
  const weights=groups.map(group=>Number(group.weight));
  if(!weights.length||weights.some(weight=>!Number.isFinite(weight)||weight<=0))return [];
  const max=Math.max(...weights), scaled=weights.map(weight=>weight/max);
  const total=scaled.reduce((sum,weight)=>sum+weight,0);
  return scaled.map(weight=>weight/total);
}
function renderGroupProbabilities(){
  const groups=groupInputs(), shares=groupShares(groups);
  $('group-probabilities').textContent=isGroupedSamplingMode($('sampling-mode').value)&&shares.length
    ?'目标抽样比例 '+groups.map((group,i)=>`${group.name||'组 '+(i+1)} ${(shares[i]*100).toFixed(2)}%`).join(' · '):'';
}
async function detectGroups(){
  if(!baseline)throw Error('请先选择配置');
  const module=baseline, version=loadingVersion, root=fields.get('dataset_root').input.value.trim(), previous=groupInputs();
  const mode=$('sampling-mode').value, trial=paperTrial;
  const horizon=fields.get('action_horizon')?.input.value;
  $('groups-result').textContent='正在读取并核对来源记录…';
  try{
    const roots=datasetPaths(root);const result=await api('/api/sampling-groups',{baseline:module,dataset_root:roots[0],dataset_roots:roots,paper_trial:trial,...(trial==='none'?{}:{action_horizon:Number(horizon)})});
    if(version!==loadingVersion||baseline!==module||fields.get('dataset_root').input.value.trim()!==root||$('sampling-mode').value!==mode||paperTrial!==trial||fields.get('action_horizon')?.input.value!==horizon||JSON.stringify(groupInputs())!==JSON.stringify(previous))throw Error('读取期间配置、目录或分组已修改，请重新读取。');
    const weights=new Map(previous.map(g=>[g.name.trim(),{weight:Number(g.weight),loss_weight:Number(g.loss_weight??1)}]));
    $('groups').replaceChildren();
    for(const group of result.groups){const saved=weights.get(group.name);addGroup({...group,episode_text:formatIds(group.episodes),weight:Number.isFinite(saved?.weight)&&saved.weight>0?saved.weight:1,loss_weight:Number.isFinite(saved?.loss_weight)&&saved.loss_weight>0?saved.loss_weight:1});}
    const count=row=>row.eligible_windows===undefined?`${row.frames} 帧`:`${row.eligible_windows} 个可采样窗口`;
    $('groups-result').textContent=`已核对 ${result.episodes} 条 episode / ${count(result)}。`+result.groups.map(g=>`${g.name}：${g.episodes.length} 条 / ${count(g)}（来源 ${g.source_root}）`).join('；')+'。请确认各组采样权重。';
    updatePath();notice('已按来源填入分组。同名组保留原权重，新组权重为 1。');
  }catch(error){if(version===loadingVersion)$('groups-result').textContent='未应用识别结果，现有分组保留。';throw error;}
}
function addGroup(group={name:'',weight:1,episodes:[]}){
  const row=node('div',undefined,'group');for(const [key,label,value] of [['name','组名',group.name],['weight','采样权重',group.weight],['loss_weight','Loss 权重',group.loss_weight??1],['episodes','episode 编号 / 区间',group.episode_text??group.episodes.join(',')]]){
    const wrapper=node('label',label),input=node('input');input.dataset.key=key;input.value=value;input.addEventListener('input',updatePath);if(key==='weight'||key==='loss_weight'){input.type='number';input.step='any';}wrapper.append(input);row.append(wrapper);
  }const remove=node('button','移除');remove.addEventListener('click',()=>{row.remove();updatePath();});row.append(remove);$('groups').append(row);
}
function request(){
  if(!baseline)throw Error('请先选择配置');const values={};let owner,statsBatch;
  for(const [key,{input,type}] of fields){let value=input.value.trim();if(type==='int'||type==='float')value=value===''?NaN:Number(value);if(type==='optional-int')value=value===''?null:Number(value);if(type==='lines')value=value.split('\n').map(v=>v.trim()).filter(Boolean);if(type==='ints')value=parseIds(value);if(typeof value==='number'&&!Number.isFinite(value))throw Error(key+' 请输入有效数值');if(key==='owner')owner=value;else if(key==='stats_batch_size')statsBatch=value;else values[key]=value;}
  const roots=datasetPaths(values.dataset_root);values.dataset_root=roots[0]||'';if(roots.length>1)values.dataset_roots=roots;
  values.paper_trial=paperTrial;
  if(initial)for(const key of ['bc_training_method','bc_initialization','bc_initialization_sha256'])if(key in initial)values[key]=initial[key];
  if(initial&&'prompt_mode' in initial){
    values.prompt_mode=$('prompt-mode').value;
    values.video_views=Number($('video-views').value);
    if('training_method' in initial)values.training_method=$('training-method').value;
    if('dataset_manifest' in initial){values.dataset_manifest=initial.dataset_manifest;values.dataset_manifest_sha256=initial.dataset_manifest_sha256;}
  }
  values.sampling_mode=$('sampling-mode').value;values.sampling_groups=[];
  if(isGroupedSamplingMode(values.sampling_mode))for(const row of $('groups').children){const item={name:row.querySelector('[data-key=name]').value.trim(),weight:Number(row.querySelector('[data-key=weight]').value),episodes:parseIds(row.querySelector('[data-key=episodes]').value)};const lwInput=row.querySelector('[data-key=loss_weight]');if(lwInput&&lwInput.value.trim()!==''){const lw=Number(lwInput.value);if(lw!==1)item.loss_weight=lw;}values.sampling_groups.push(item);}
  return {baseline,source_sha256:sourceHash,owner,values,gpus:selectedGPUs(),wandb_mode:$('wandb-mode').value,auto_norm:$('auto-norm').checked,stats_batch_size:statsBatch};
}
function syncBcMode(){
  for(const id of ['bc-data','bc-prepare'])$(id)?.classList.toggle('hidden',!bcMode);
  for(const id of ['ordinary-data','sampling-options'])$(id)?.classList.toggle('hidden',bcMode);
  $('check').textContent=bcMode?'准备并检查数据与统计':'检查数据与统计';
  $('preview').textContent=bcMode?'查看准备参数':'查看最终配置';
  $('bc-training').classList.toggle('selected',bcMode);
  $('auto-norm').disabled=bcMode;if(bcMode)$('auto-norm').checked=true;
  if(!fields.has('rtc_max_delay'))return;
  if(bcMode){
    $('training-input-options').classList.add('hidden');$('paper-fields').classList.add('hidden');
    $('protocol').replaceChildren(node('p',`${$('bc-views').value} 路 RGB · 58 维动作 · 30 Hz · 双臂 Delta、双手 Absolute`),node('p',`${$('bc-training-method').selectedOptions[0].textContent} · RTC=0 · 每批固定配比；英文指令来自示范标注和 BC 成品。`),node('p','从 pi05_base 开始会准备联合统计；选择已有专家 checkpoint 时保留原统计，并重新绑定当前样本。'));
    for(const [key,value] of [['rtc_max_delay',0],['action_semantics','delta']]){fields.get(key).input.value=value;fields.get(key).input.disabled=true;}
  }
}
async function chooseBcMode(){
  const version=loadingVersion+1;await chooseBaseline(bcBaseline);if(version!==loadingVersion||baseline!==bcBaseline)return;bcMode=true;paperTrial='none';
  fields.get('batch_size').input.value=256;fields.get('num_train_steps').input.value=20000;
  fields.get('fsdp_devices').input.value=8;fields.get('save_interval').input.value=5000;fields.get('keep_period').input.value=5000;
  fields.get('exp_name').input.value=fields.get('owner').input.value+'_demo_dagger_'+Date.now();
  syncBcMode();updatePath();notice('已选择示范＋DAgger混训。选择两类数据目录后可直接准备或启动。');
}
function bcRequest(){
  const result=request();
  for(const key of ['dataset_root','dataset_roots','repo_id','dataset_version','sources','assets_dir','asset_id','sampling_mode','sampling_groups','bc_training_method','bc_initialization','bc_initialization_sha256'])delete result.values[key];
  delete result.baseline;delete result.source_sha256;
  const count=$('bc-demo-count').value.trim();
  result.values.rtc_max_delay=0;result.values.paper_trial='none';
  result.bc={reasons:[['bc-reason-early','F01_early'],['bc-reason-retry','F02_retry'],['bc-reason-roll','F03_roll']].filter(([id])=>$(id).checked).map(([,reason])=>reason),training_method:$('bc-training-method').value,demo:datasetPaths($('bc-demo-roots').value),bc:datasetPaths($('bc-bc-roots').value),video_views:Number($('bc-views').value),expected_demo_episodes:count===''?null:Number(count),demo_weight:Number($('bc-demo-weight').value),bc_weight:Number($('bc-bc-weight').value)};
  return result;
}
async function submitBc(prepareOnly){
  const job=await api(prepareOnly?'/api/bc/prepare':'/api/bc/start',bcRequest());
  notice(prepareOnly?'正在后台生成配置与统计；完成后不会启动训练。':'正在准备配置与统计。所选 GPU 全部空闲后自动训练，可在任务记录中取消排队。');
  await refreshJobs();await showJob(job.id);$('output-section').scrollIntoView({behavior:'smooth'});
}
function jobStatus(job){return job.prepare_only&&job.status==='completed'?'准备完成':statusNames[job.status]||job.status;}
async function refreshGPUs(){const old=new Set(selectedGPUs());const result=await api('/api/gpus');gpuData=result.gpus;$('gpus').replaceChildren();if(result.error){$('gpus').textContent=result.error;return;}
  for(const gpu of gpuData){const card=node('div',undefined,'gpu'),label=node('label',undefined,'check'),input=node('input');input.type='checkbox';input.value=gpu.uuid;input.checked=old.has(gpu.uuid);label.append(input,node('span',`GPU ${gpu.index} · ${gpu.name}`));card.append(label);const meter=node('div',undefined,'meter'),progress=node('progress');progress.max=gpu.total_mb||1;progress.value=gpu.used_mb||0;meter.append(progress);card.append(meter,node('small',`显存 ${gpu.used_mb??'?'} / ${gpu.total_mb??'?'} MiB · 利用率 ${gpu.utilization??'?'}%`));$('gpus').append(card);}
}
async function stopTask(id){
  if(!id)throw Error('请先在任务记录中选择运行中的任务');
  const job=await api('/api/job?id='+id);
  if(job.read_only)throw Error('CLI接入任务仅供查看，请使用原CLI管理训练');
  if(terminal.has(job.status))throw Error('该任务已结束');
  if(!confirm(job.status==='waiting_gpu'?'取消排队 '+job.exp_name+'？若刚开始训练也会停止。':'停止任务 '+job.exp_name+'？准备/下载过程也会停止，只保留已保存的 checkpoint。'))return;
  const result=await api('/api/stop',{id});notice(result.message);
  await refreshJobs();await showJob(id);
}
async function refreshJobs(){
  const records=await api('/api/jobs');$('jobs').replaceChildren();if(!records.length)$('jobs').textContent='还没有任务。';
  for(const job of records){
    const row=node('div',undefined,'job-row'),button=node('button',job.exp_name,'job');
    button.append(node('small',`${jobStatus(job)} · ${job.stage||''} · ${job.created_at}`));
    button.addEventListener('click',()=>perform(async()=>{await showJob(job.id);$('output-section').scrollIntoView({behavior:'smooth',block:'start'});}));row.append(button);
    if(!job.read_only&&!terminal.has(job.status)){const stop=node('button',job.status==='waiting_gpu'?'取消排队':'停止任务','danger');stop.addEventListener('click',()=>perform(()=>stopTask(job.id),stop));row.append(stop);}
    $('jobs').append(row);
  }
}
async function showJob(id){currentJob=id;const job=await api('/api/job?id='+id);if(currentJob!==id)return;$('stop-active').disabled=job.read_only||terminal.has(job.status);$('active-task').textContent=job.exp_name+' · '+jobStatus(job);$('output-title').textContent=job.exp_name;$('output').textContent=job.log||'后台任务准备中…';$('job-status').textContent=jobStatus(job)+' · '+job.stage;$('job-status').classList.remove('hidden');$('stop').classList.toggle('hidden',job.read_only||terminal.has(job.status));$('resume').classList.toggle('hidden',job.read_only||(job.bc_request&&(job.prepare_only||!job.module))||!terminal.has(job.status)||job.status==='completed');$('load-bc-config').classList.toggle('hidden',!(job.prepare_only&&job.status==='completed'&&job.module));$('job-info').textContent=`配置：${job.config_path}\n权重：${job.checkpoint_dir}`+(job.error?'\n错误：'+job.error:'');}
async function showPreview(check){
  if(bcMode){
    if(check)return submitBc(true);
    currentJob=null;$('output-title').textContent='示范＋DAgger准备参数';$('output').textContent=JSON.stringify(bcRequest(),null,2);$('job-info').textContent='冻结数据后自动生成最终配置和联合统计，可选择只准备或直接启动训练。';
    for(const id of ['job-status','stop','resume','load-bc-config'])$(id).classList.add('hidden');
    $('stop-active').disabled=true;$('output-section').scrollIntoView({behavior:'smooth'});return;
  }
  currentJob=null;$('stop-active').disabled=true;$('active-task').textContent='在任务记录中选择要停止的任务。';
  $('output-title').textContent=check?'数据与统计检查':'最终训练配置';
  $('output').textContent=check?'正在校验数据目录、元信息和归一化统计…':'正在生成最终配置…';
  $('job-info').textContent='请等待检查结果。';
  for(const id of ['job-status','stop','resume','load-bc-config'])$(id).classList.add('hidden');
  $('output-section').scrollIntoView({behavior:'smooth',block:'start'});
  try{
    const result=await api(check?'/api/check':'/api/preview',request());
    $('output').textContent=JSON.stringify(result,null,2);
    $('job-info').textContent=(result.creates_config?'将新建个人配置：':'复用配置：')+result.config_path;
    notice(check?'数据检查完成。'+result.statistics:'配置已展开，可在下方核对。');
  }catch(error){
    $('output').textContent=(check?'数据与统计检查失败：':'配置预览失败：')+error.message;
    $('job-info').textContent='请修正表单后重新检查。';
    throw error;
  }
}
async function openBrowser(input){browseTarget=input;try{await browse(input.value.includes('://')?'':input.value.split('\n').filter(Boolean).at(-1));}catch{await browse('');}$('browser').showModal();}
async function browse(path){browseState=await api('/api/browse?path='+encodeURIComponent(path));$('browse-path').value=browseState.path;$('browse-list').replaceChildren();for(const entry of browseState.entries){const button=node('button','▸ '+entry.name);button.addEventListener('click',()=>perform(()=>browse(entry.path)));$('browse-list').append(button);}if(browseState.truncated)$('browse-list').append(node('p','仅显示前 500 个目录，请直接输入路径'));}
$('preview').addEventListener('click',()=>perform(()=>showPreview(false),$('preview')));
for(const id of ['bc-views','bc-training-method'])$(id).addEventListener('change',syncBcMode);
$('bc-training').addEventListener('click',()=>perform(chooseBcMode,$('bc-training')));
$('bc-prepare').addEventListener('click',()=>perform(()=>submitBc(true),$('bc-prepare')));
for(const role of ['demo','bc'])$('bc-browse-'+role).addEventListener('click',()=>perform(()=>openBrowser($('bc-'+role+'-roots'))));
$('load-bc-config').addEventListener('click',()=>perform(async()=>{const job=await api('/api/job?id='+currentJob);await refreshCatalog();await chooseBaseline(job.module);notice('已载入准备完成的个人配置。若样本有变化，请使用示范＋DAgger入口自动生成新版本。');},$('load-bc-config')));

for(const id of ['paper-timestamp','paper-correlated'])$(id).addEventListener('change',changePaperFeatures);
for(const id of ['prompt-mode','video-views'])$(id).addEventListener('change',updateFeatureSelection);
$('tomato-training').addEventListener('click',()=>perform(()=>chooseBaseline(tomatoBaseline)));
$('check').addEventListener('click',()=>perform(()=>showPreview(true),$('check')));
$('start').addEventListener('click',()=>perform(async()=>{if(bcMode)return submitBc(false);const job=await api('/api/start',request());notice((job.creates_config?'已保存新配置':'已复用原配置')+'，本次实验已记录；数据和统计检查通过后等待所选 GPU 全部空闲，再自动训练。');await refreshCatalog();await refreshJobs();await showJob(job.id);$('output-section').scrollIntoView({behavior:'smooth'});},$('start')));
$('reset').addEventListener('click',()=>perform(()=>bcMode?chooseBcMode():chooseBaseline(baseline),$('reset')));
$('new-stats').addEventListener('click',independentStats);
$('sampling-mode').addEventListener('change',()=>{const enabled=isGroupedSamplingMode($('sampling-mode').value);$('groups-panel').classList.toggle('hidden',!enabled);if(enabled&&!$('groups').children.length&&!protocol?.bundle_grouping){addGroup({name:'A',weight:7,episodes:[]});addGroup({name:'B',weight:3,episodes:[]});}updatePath();});
$('discover-datasets').addEventListener('click',()=>perform(discoverDatasets,$('discover-datasets')));
$('apply-datasets').addEventListener('click',()=>perform(async()=>applyDatasets(),$('apply-datasets')));
$('detect-groups').addEventListener('click',()=>perform(detectGroups,$('detect-groups')));
$('add-group').addEventListener('click',()=>addGroup());
$('refresh-gpus').addEventListener('click',()=>perform(refreshGPUs,$('refresh-gpus')));
$('select-free').addEventListener('click',()=>{for(const input of document.querySelectorAll('#gpus input')){const gpu=gpuData.find(g=>g.uuid===input.value);input.checked=gpu.used_mb!==null&&gpu.utilization!==null&&gpu.used_mb<=1024&&gpu.utilization<=5;}});
$('refresh-jobs').addEventListener('click',()=>perform(refreshJobs,$('refresh-jobs')));
for(const id of ['stop','stop-active'])$(id).addEventListener('click',()=>perform(()=>stopTask(currentJob),$(id)));
$('resume').addEventListener('click',()=>perform(async()=>{const selected=selectedGPUs();const payload={id:currentJob};if(selected.length)payload.gpus=selected;const job=await api('/api/resume',payload);notice('使用原配置重试 / 续训，当前表单的参数修改不会应用到旧任务。');await refreshJobs();await showJob(job.id);},$('resume')));
$('browse-close').addEventListener('click',()=>$('browser').close());
$('browse-go').addEventListener('click',()=>perform(()=>browse($('browse-path').value)));
$('browse-parent').addEventListener('click',()=>perform(()=>browse(browseState.parent)));
$('browse-select').addEventListener('click',()=>{browseTarget.value=browseTarget.id.startsWith('bc-')?[...new Set([...datasetPaths(browseTarget.value),browseState.path])].join('\n'):browseTarget.id==='field-dataset_root'?appendDatasetPath(browseTarget.value,browseState.path):browseState.path;browseTarget.dispatchEvent(new Event('input'));browseTarget.dispatchEvent(new Event('change'));$('browser').close();});
async function refreshCatalog(){
  const info=await api('/api/baselines');
  $('queue-help').textContent=info.gpu_queue?'可以勾选忙碌的卡。启动后先用 CPU 准备配置和统计，再等所选 GPU 连续三次全部空闲后自动训练。关掉页面仍会排队，可在任务记录中取消。':'当前服务端尚未启用自动排队，请重启训练 UI 后刷新页面。';
  tomatoBaseline=info.tomato_baseline;
  $('runtime').textContent=(info.host?'服务器：'+(info.server_label||info.host)+' · '+info.host+'\n':'')+info.repository+'\nPython: '+info.python;
  for(const [id,entries] of [['baseline-list',info.baselines],['personal-list',info.personal||[]]]){
    $(id).replaceChildren();
    for(const entry of entries){const button=node('button',entry.label,'baseline');button.dataset.id=entry.id;button.classList.toggle('selected',baseline===entry.id);button.addEventListener('click',()=>perform(()=>chooseBaseline(entry.id)));$(id).append(button);}
    if(!entries.length)$(id).textContent='暂无本地个人配置。';
  }
  return info;
}
$('refresh-configs').addEventListener('click',()=>perform(refreshCatalog,$('refresh-configs')));
perform(async()=>{const info=await refreshCatalog();const selected=info.default_baseline||info.baselines[0]?.id;if(selected)await chooseBaseline(selected);await Promise.all([refreshGPUs(),refreshJobs()]);});
let polling=false;setInterval(async()=>{if(polling||document.hidden)return;polling=true;try{if(currentJob)await showJob(currentJob);await refreshJobs();}catch(error){notice('连接中断：'+error.message,true);}finally{polling=false;}},5000);

$('load-dataset-release').addEventListener('click',()=>perform(async()=>{
  const path=$('dataset-release-path').value.trim();
  if(!path)throw Error('请填写数据版本清单路径');
  const selected=baseline, version=++loadingVersion;
  const result=await api('/api/dataset-release',{id:selected,path});
  if(selected!==baseline||version!==loadingVersion)return;
  fillForm(result);notice('已载入数据版本，训练将绑定此清单及其校验值。');
},$('load-dataset-release')));
$('training-method').addEventListener('change',()=>{
  if($('training-method').value==='lora'&&paperTrial!=='none'){
    $('training-method').value='fullft';notice('请先关闭逐时间步归一化和相关噪声，再切换 LoRA。',true);return;
  }
  const method=$('training-method').value;
  fields.get('batch_size').input.value=method==='lora'?8:(protocol.task_profile==='single_pick'?32:256);
  fields.get('fsdp_devices').input.value=method==='lora'?1:8;
  updateFeatureSelection();
});
