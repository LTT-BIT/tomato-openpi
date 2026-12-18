'use strict';
const $ = id => document.getElementById(id);
const fragment = new URLSearchParams(location.hash.slice(1));
if (fragment.get('token')) { sessionStorage.setItem('training-token', fragment.get('token')); history.replaceState(null, '', location.pathname); }
let sourceHash = null;
let flashTimestamp = false, flashBeta = 0;
let baseline = null, initial = null, protocol = null, currentJob = null, gpuData = [], browseTarget = null, browseState = null, loadingVersion = 0;
const fields = new Map();
const terminal = new Set(['completed', 'failed', 'stopped', 'interrupted']);
const statusNames = {queued:'等待准备', waiting_gpu:'排队等卡', running:'运行中', completed:'训练完成', failed:'失败', stopped:'已停止', interrupted:'已中断', orphaned:'管理进程中断，子进程仍运行'};
const definitions = {
  identity: [['owner','配置负责人','text'],['exp_name','实验名称','text']],
  data: [['dataset_root','数据集目录（每行一个，可先添加父目录再识别）','paths'],['repo_id','数据集 repo_id','text'],['dataset_version','数据版本','text'],['sources','数据来源（每行一项）','lines'],['assets_dir','归一化统计父目录','path'],['asset_id','统计名称 asset_id','text']],
  algorithm: [['network_architecture','动作专家网络','network-architecture'],['output_format','模型预测格式','output-format'],['prompt_mode','Prompt 选择','prompt-mode'],['global_prompt','整体英文 Prompt（切回单一模式时保留）','text'],['video_views','图像输入','video-views'],['action_semantics','动作表示','action-semantics']],
  coefficient: [['flash_representation','多项式表示','representation'],['flash_loss_reduction','系数损失聚合','reduction'],['flash_arm_loss_weight','双臂损失权重','float'],['flash_hand_loss_weight','双手损失权重','float']],
  train: [['batch_size','全局 batch size','int'],['num_train_steps','训练步数','int'],['peak_lr','峰值学习率','float'],['decay_lr','末尾学习率','float'],['warmup_steps','Warmup 步数','int'],['decay_steps','学习率衰减步数','int'],['num_workers','数据 workers','int'],['fsdp_devices','FSDP 分片数','int'],['action_horizon','动作 horizon','int'],['rtc_max_delay','Train RTC 最大延迟（动作步，0=关闭）','int']],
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
  const input=document.createElement(['lines','paths'].includes(type)?'textarea':['action-semantics','prompt-mode','video-views','network-architecture','output-format','representation','reduction'].includes(type)?'select':'input');input.id='field-'+key;input.name=key;
  if(type==='network-architecture'||type==='output-format'){
    const options=type==='network-architecture'?[['transformer','Transformer'],['mamba','Mamba-3（JAX）']]:[['flash','FLASH 多项式重建 50 步动作'],['pi05','π0.5：直接预测50步动作']];
    for(const [mode,text] of options){const option=node('option',text);option.value=mode;input.append(option);}
  }
  if(type==='representation'||type==='reduction'){
    const choices=type==='representation'
      ? [['U6','U6 · 臂 6 / 手 6'],['H6_12','H6_12 · 臂 6 / 手 12（推荐）'],['U12','U12 · 臂 12 / 手 12']]
      : [['valid_mean','有效系数均值'],['group_balanced','臂手分组平衡']];
    for(const [mode,text] of choices){const option=node('option',text);option.value=mode;input.append(option);}
    input.addEventListener('change',()=>changeFlashFeatures(type==='reduction'));
  }
  if(key.endsWith('_loss_weight')){
    input.min='0'; input.max='1';
    input.addEventListener('change',()=>{
      const weight=input.valueAsNumber;
      if(!Number.isFinite(weight)||weight<0||weight>1)return notice('权重应在 0 到 1 之间',true);
      const other=fields.get(key==='flash_arm_loss_weight'?'flash_hand_loss_weight':'flash_arm_loss_weight').input;
      other.value=String(Number((1-weight).toPrecision(15)));
      other.dispatchEvent(new Event('input'));
      changeFlashFeatures(true);
    });
  }
  if(type==='prompt-mode'||type==='video-views'){
    const options=type==='prompt-mode'?[['global','单一整体 Prompt'],['stage','多个阶段 Prompt（缺标注时用 task）']]:[[3,'三路：主视角与双腕'],[4,'四路：增加 interaction 局部图']];
    for(const [mode,text] of options){const option=node('option',text);option.value=mode;input.append(option);}
  }
  if(type==='action-semantics'){
    for(const [mode,text] of [['absolute','Absolute · 双臂和双手绝对目标'],['delta','Delta · 双臂相对当前状态，双手绝对目标']]){const option=node('option',text);option.value=mode;input.append(option);}
    if(protocol.flash&&!protocol.flash_reference)wrapper.append(node('small','这里选择模型内部的动作表示；原始数据仍为 Absolute，不会重复执行 Delta 转换。','default'));
    if(!protocol.delta_available){input.querySelector('[value=delta]').disabled=true;wrapper.append(node('small','当前仅番茄 Wuji / Sharpa 支持 delta。','default'));}
  }
  if(['int','float','optional-int'].includes(type)){input.type='number';input.step=type==='float'?'any':'1';}
  if(key==='rtc_max_delay'){
    input.min='0';
    wrapper.append(node('small',`训练时均匀抽取 0 到此值的干净动作前缀（含上限），必须小于 horizon。${protocol.action_hz} Hz 下每步约 ${(1000/protocol.action_hz).toFixed(1)} ms；开启后使用新实验名。`,'default'));
  }
  input.value=Array.isArray(value)?value.join(type==='lines'?'\n':', '):(value??'');
  const wrap=['path','paths'].includes(type)?node('div',undefined,'path-input'):wrapper;wrap.append(input);
  if(['path','paths'].includes(type)){const browse=node('button','浏览');browse.type='button';browse.addEventListener('click',()=>perform(()=>openBrowser(input)));wrap.append(browse);wrapper.append(wrap);}
  if(original!==undefined){wrapper.append(node('small','来源值：'+(Array.isArray(original)?original.join(', '):(original??'关闭')),'default'));}
  input.addEventListener('input',()=>{input.classList.toggle('changed',original!==undefined&&input.value!==(Array.isArray(original)?original.join(type==='lines'?'\n':', '):String(original??'')));updatePath();});
  if(key==='dataset_root')input.addEventListener('change',()=>{
    if(initial.dataset_root.endsWith('/__select_dataset__')){
      fields.get('sources').input.value=datasetPaths(input.value).join('\n');
      independentStats();
    }
  });
  if(key==='dataset_root')input.addEventListener('input',()=>{$('groups-result').textContent='数据目录已变更，请重新读取或核对分组编号。';});
  if(key==='action_horizon'){input.addEventListener('change',()=>{if(Number(input.value)!==initial.action_horizon)independentStats();});}
  if(key==='network_architecture'||key==='output_format')input.addEventListener('change',changeFlashFeatures);
  if(key==='action_semantics')input.addEventListener('change',()=>{
    const old=input.dataset.previous||initial.action_semantics, name=fields.get('exp_name').input;
    if(name.value.includes('_'+old+'_'))name.value=name.value.replace('_'+old+'_','_'+input.value+'_');
    else if(name.value.endsWith('_'+old))name.value=name.value.slice(0,-old.length)+input.value;
    name.dispatchEvent(new Event('input'));input.dataset.previous=input.value;input.dispatchEvent(new Event('input'));
    if(protocol.flash&&!protocol.flash_reference)changeFlashFeatures();else independentStats();
  });
  if(key==='prompt_mode'||key==='video_views')input.addEventListener('change',()=>{
    const name=fields.get('exp_name').input;
    name.value=name.value.replace(/_(stage|global)_rgb[34]$/,'')+'_'+fields.get('prompt_mode').input.value+'_rgb'+fields.get('video_views').input.value;
    name.dispatchEvent(new Event('input'));independentStats();
    fields.get('global_prompt').input.disabled=fields.get('prompt_mode').input.value!=='global';
  });
  if(key==='global_prompt')input.addEventListener('change',independentStats);
  fields.set(key,{input,type});container.append(wrapper);
}
function fillForm(result) {
  $('dataset-candidates').replaceChildren();$('apply-datasets').classList.add('hidden');
  $('groups-result').textContent='';
  initial=result.values;flashTimestamp=initial.flash_timestamp??false;flashBeta=initial.flash_correlation_beta??0;sourceHash=result.source_sha256;protocol=result.protocol;fields.clear();
  for(const [section,defs] of Object.entries(definitions)){
    const container=$(section+'-fields');container.replaceChildren();
    for(const definition of defs){const key=definition[0];if((section==='advanced'||section==='coefficient'||['network_architecture','output_format','prompt_mode','video_views','global_prompt'].includes(key))&&!(key in initial))continue;let value=initial[key];if(key==='dataset_root')value=(initial.dataset_roots||[initial.dataset_root]).join('\n');if(key==='owner')value=result.owner;if(key==='exp_name')value=result.suggested_exp_name;if(key==='stats_batch_size')value=512;addField(container,definition,value,initial[key]);}
  }
  if(initial.dataset_root.endsWith('/__select_dataset__')){
    fields.get('dataset_root').input.value='';
    independentStats();
    fields.get('dataset_root').input.placeholder='请选择 LeRobot 数据集，或选择父目录后点击识别';
    fields.get('sources').input.value='';
  }
  if(fields.has('global_prompt'))fields.get('global_prompt').input.disabled=fields.get('prompt_mode').input.value!=='global';
  syncFlashFeatures();renderProtocol();
  if(result.shared_weights){const button=node('button','使用服务器公共权重','text-button');button.addEventListener('click',()=>{fields.get('weight_path').input.value=result.shared_weights;fields.get('weight_path').input.dispatchEvent(new Event('input'));});$('runtime-fields').append(button);}
  $('sampling-mode').value=initial.sampling_mode;$('groups').replaceChildren();for(const group of initial.sampling_groups)addGroup(group);
  $('groups-panel').classList.toggle('hidden',initial.sampling_mode!=='weighted_replacement');
  if(protocol.flash){fields.get('rtc_max_delay').input.disabled=true;$('sampling-mode').querySelector('[value=weighted_replacement]').disabled=true;}
  fields.get('exp_name').input.dispatchEvent(new Event('input'));updatePath();
}
function renderProtocol(){
  $('protocol').replaceChildren(node('div',`${protocol.action_dim} 维动作 · 模型 ${protocol.model_action_dim} 维 · ${protocol.action_hz} Hz · ${protocol.flash_reference?'π05 对照 · 同 FLASH 数据':protocol.flash?(fields.has('output_format')&&fields.get('output_format').input.value==='pi05'?'π0.5 动作序列 / 全参':'FLASH · '+(fields.get('flash_representation')?.input.value||'U6')+' / stride=1 / 全参'):'普通 π0.5'} · 模型动作 ${fields.get('action_semantics').input.value}`),node('div','英文 prompt 示例：'+protocol.prompt));
  if(fields.has('network_architecture'))$('protocol').append(node('div','动作专家：'+fields.get('network_architecture').input.value+' · 预测格式：'+fields.get('output_format').input.value+' · 视觉语言骨干保持Transformer'));
  if(protocol.flash&&!protocol.flash_reference)$('protocol').append(node('div','模型动作表示：'+(fields.get('action_semantics').input.value==='delta'?'双臂 Delta / 双手 Absolute':'双臂和双手 Absolute')+' · 原始数据均为 Absolute · RTC=0'));
  if(protocol.flash)$('protocol').append(node('div',protocol.data_policy==='all_sources'?'全部来源参与训练 · 窗口等权 · 不留独立验证源 · 评估为训练内监测':'来源级训练 / 验证划分'));
  if(protocol.task_view)$('protocol').append(node('div','保留来源配置的任务筛选 / prompt 规则（见最终配置）。柠檬数据沿用已记录的 209 条筛选。'));
}
function syncFlashFeatures(){
  const enabled=protocol.flash_features_available;
  $('flash-features').classList.toggle('hidden',!protocol.flash);
  $('flash-timestamp').checked=flashTimestamp;
  $('flash-correlated').checked=flashBeta>0;
  $('flash-timestamp').disabled=!enabled;$('flash-correlated').disabled=!enabled;
  const pi05=fields.has('output_format')&&fields.get('output_format').input.value==='pi05';
  const layout=fields.get('flash_representation')?.input.value;
  const size={U6:406,H6_12:670,U12:754}[layout];
  $('flash-polynomial').classList.toggle('hidden',!enabled||pi05||!layout);
  if(layout){
    const balanced=fields.get('flash_loss_reduction').input.value==='group_balanced';
    for(const [key] of definitions.coefficient)fields.get(key).input.disabled=pi05||!enabled||(!balanced&&key.endsWith('_loss_weight'));
    $('coefficient-help').textContent=(layout==='U6'?7:13)+' 个系数 token，'+size+' 个有效系数。'+(balanced?'两组权重合计为 1，修改一项自动调整另一项。':'所有有效系数等权，忽略组权重。')+'仅调整损失可复用统计。';
  }
  $('flash-features-help').textContent=enabled?`两项独立于网络、Absolute / Delta、图像路数和 Prompt 模式。双臂采用${pi05?'50步动作':'54点时域'}逐时间步 Z-score，双手保持全局 quantile。${pi05?'相关高斯用于训练和推理的50×58动作起始噪声（2900维）':'相关高斯仅用于训练系数扰动（'+size+'维），推理无随机噪声'}，β=${flashBeta>0?flashBeta:0.5}。切换后需重新计算独立统计，RTC=0。`:'当前来源配置不开放这两个T3选项，请选择Sharpa网络与输出组合入口。';
}
function changeFlashFeatures(lossOnly=false){
  if(!protocol.flash_features_available)throw Error('当前配置不支持FLASH算法选项');
  flashTimestamp=$('flash-timestamp').checked;
  flashBeta=$('flash-correlated').checked?(initial.flash_correlation_beta>0?initial.flash_correlation_beta:0.5):0;
  const name=fields.get('exp_name').input, action=fields.get('action_semantics').input.value;
  const inputs=fields.get('prompt_mode').input.value+'_rgb'+fields.get('video_views').input.value;
  const architecture=fields.get('network_architecture').input.value, output=fields.get('output_format').input.value;
  const layout=output==='flash'?fields.get('flash_representation')?.input.value:null;
  const suffix=layout?'_'+layout.toLowerCase():'';
  if(lossOnly===true){syncFlashFeatures();updatePath();return;}
  name.value=name.value.replace('_flash_h6_12_fullft_', '_flash_fullft_').replace(/_(stage|global)_rgb[34]$/,'').replace(/_(u6|h6_12|u12)$/,'').replace(/_(transformer|mamba)_(flash|pi05)_(absolute|delta)_t[01]_b[0-9p]+$/,'').replace(/_flash_(absolute|delta)_t[01]_b[0-9p]+$/,'')+'_'+architecture+'_'+output+'_'+action+'_t'+Number(flashTimestamp)+'_b'+String(flashBeta).replaceAll('.','p')+suffix+'_'+inputs;
  name.dispatchEvent(new Event('input'));
  independentStats();
  $('sampling-mode').value='epoch_shuffle';$('groups').replaceChildren();$('groups-panel').classList.add('hidden');
  syncFlashFeatures();renderProtocol();updatePath();
}
async function chooseBaseline(module){
  const version=++loadingVersion;$('start').disabled=true;
  try{const result=await api('/api/baseline?id='+encodeURIComponent(module));if(version!==loadingVersion)return;baseline=module;fillForm(result);for(const el of document.querySelectorAll('#baseline-list button, #paper-list button, #personal-list button'))el.classList.toggle('selected',el.dataset.id===module);}
  finally{if(version===loadingVersion)$('start').disabled=false;}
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
async function useNormalSharpaData(){
  if(!baseline||baseline.split('.')[2]!=='tomato_sharpa')throw Error('请先选择番茄 Sharpa 配置');
  const input=fields.get('dataset_root').input;
  input.value='/mnt/data/train_platform/datasets/tomato_sharpa/normal/no-block-one';
  input.dispatchEvent(new Event('input'));
  await discoverDatasets();
  applyDatasets();
}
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
  let roots=[...$('dataset-candidates').querySelectorAll('input:checked')].map(el=>el.value);
  if(!roots.length)throw Error('请至少勾选一个数据集');
  const original=initial?.dataset_roots||[initial?.dataset_root];
  const same=roots.length===original.length&&roots.every(root=>original.includes(root));
  if(same)roots=[...original];
  fields.get('dataset_root').input.value=roots.join('\n');fields.get('dataset_root').input.dispatchEvent(new Event('input'));
  fields.get('sources').input.value=roots.join('\n');fields.get('sources').input.dispatchEvent(new Event('input'));
  if(!same){independentStats();$('groups').replaceChildren();}
  if(same)notice('已应用 '+roots.length+' 个数据集，与当前配置相同，保持原顺序并复用现有归一化统计。');
  else if($('sampling-mode').value==='weighted_replacement')notice('已更新数据组合并清空旧分组，请点击“从数据读取分组”设置权重。');
  else notice('已应用 '+roots.length+' 个数据集，将联合计算独立归一化统计。请核对数据版本和 repo_id。');
  $('apply-datasets').classList.add('hidden');$('dataset-candidates').replaceChildren();updatePath();
}
function formatIds(ids){
  const sorted=[...new Set(ids)].sort((a,b)=>a-b), ranges=[];
  for(let i=0;i<sorted.length;i++){const start=sorted[i];let end=start;while(i+1<sorted.length&&sorted[i+1]===end+1)end=sorted[++i];ranges.push(start===end?String(start):start+'-'+end);}
  return ranges.join(',');
}
function groupInputs(){return [...$('groups').children].map(row=>Object.fromEntries([...row.querySelectorAll('input')].map(input=>[input.dataset.key,input.value])));}
async function detectGroups(){
  if(!baseline)throw Error('请先选择配置');
  const module=baseline, version=loadingVersion, root=fields.get('dataset_root').input.value.trim(), previous=groupInputs();
  const mode=$('sampling-mode').value;
  $('groups-result').textContent='正在读取并核对转换来源记录…';
  try{
    const roots=datasetPaths(root);const result=await api('/api/sampling-groups',{baseline:module,dataset_root:roots[0],dataset_roots:roots});
    if(version!==loadingVersion||baseline!==module||fields.get('dataset_root').input.value.trim()!==root||$('sampling-mode').value!==mode||JSON.stringify(groupInputs())!==JSON.stringify(previous))throw Error('读取期间配置、目录或分组已修改，请重新读取。');
    const weights=new Map(previous.map(g=>[g.name.trim(),Number(g.weight)]));
    $('groups').replaceChildren();
    for(const group of result.groups){const weight=weights.get(group.name);addGroup({...group,episode_text:formatIds(group.episodes),weight:Number.isFinite(weight)&&weight>0?weight:1});}
    $('groups-result').textContent=`已核对 ${result.episodes} 条 episode / ${result.frames} 帧。`+result.groups.map(g=>`${g.name}：${g.episodes.length} 条 / ${g.frames} 帧（来源 ${g.source_root}）`).join('；')+'。请确认各组采样权重。';
    updatePath();notice('已从转换来源填入分组；同名组保留原权重，新组权重为 1。');
  }catch(error){if(version===loadingVersion)$('groups-result').textContent='未应用识别结果，现有分组保留。';throw error;}
}
function addGroup(group={name:'',weight:1,episodes:[]}){
  const row=node('div',undefined,'group');for(const [key,label,value] of [['name','组名',group.name],['weight','权重',group.weight],['episodes','episode 编号 / 区间',group.episode_text??group.episodes.join(',')]]){
    const wrapper=node('label',label),input=node('input');input.dataset.key=key;input.value=value;input.addEventListener('input',updatePath);if(key==='weight'){input.type='number';input.step='any';}wrapper.append(input);row.append(wrapper);
  }const remove=node('button','移除');remove.addEventListener('click',()=>{row.remove();updatePath();});row.append(remove);$('groups').append(row);
}
function request(){
  if(!baseline)throw Error('请先选择配置');
  if($('dataset-candidates').children.length)throw Error('请先点击“应用选中数据集”，再检查或启动训练');
  const values={};let owner,statsBatch;
  for(const [key,{input,type}] of fields){
    if(fields.get('output_format')?.input.value==='pi05'&&definitions.coefficient.some(([k])=>k===key))continue;
    let value=input.value.trim();if(type==='int'||type==='float'||type==='video-views')value=value===''?NaN:Number(value);if(type==='optional-int')value=value===''?null:Number(value);if(type==='lines')value=value.split('\n').map(v=>v.trim()).filter(Boolean);if(type==='ints')value=parseIds(value);if(typeof value==='number'&&!Number.isFinite(value))throw Error(key+' 请输入有效数值');if(key==='owner')owner=value;else if(key==='stats_batch_size')statsBatch=value;else values[key]=value;}
  const roots=datasetPaths(values.dataset_root);values.dataset_root=roots[0]||'';if(roots.length>1)values.dataset_roots=roots;
  if(initial?.dataset_root?.endsWith('/__select_dataset__')){
    if(!roots.length)throw Error('请先在「02 数据与个人配置」选择数据集');
    if(!values.sources?.length)values.sources=roots;
  }
  if(protocol.flash&&!protocol.flash_reference){values.flash_timestamp=flashTimestamp;values.flash_correlation_beta=flashBeta;}
  values.sampling_mode=$('sampling-mode').value;values.sampling_groups=[];
  if(values.sampling_mode==='weighted_replacement')for(const row of $('groups').children){values.sampling_groups.push({name:row.querySelector('[data-key=name]').value.trim(),weight:Number(row.querySelector('[data-key=weight]').value),episodes:parseIds(row.querySelector('[data-key=episodes]').value)});}
  return {baseline,source_sha256:sourceHash,owner,values,gpus:selectedGPUs(),wandb_mode:$('wandb-mode').value,auto_norm:$('auto-norm').checked,stats_batch_size:statsBatch};
}
async function refreshGPUs(){const old=new Set(selectedGPUs());const result=await api('/api/gpus');gpuData=result.gpus;$('gpus').replaceChildren();if(result.error){$('gpus').textContent=result.error;return;}
  for(const gpu of gpuData){const card=node('div',undefined,'gpu'),label=node('label',undefined,'check'),input=node('input');input.type='checkbox';input.value=gpu.uuid;input.checked=old.has(gpu.uuid);label.append(input,node('span',`GPU ${gpu.index} · ${gpu.name}`));card.append(label);const meter=node('div',undefined,'meter'),progress=node('progress');progress.max=gpu.total_mb||1;progress.value=gpu.used_mb||0;meter.append(progress);card.append(meter,node('small',`显存 ${gpu.used_mb??'?'} / ${gpu.total_mb??'?'} MiB · 利用率 ${gpu.utilization??'?'}%`));$('gpus').append(card);}
}
async function stopTask(id){
  if(!id)throw Error('请先在任务记录中选择运行中的任务');
  const job=await api('/api/job?id='+id);
  if(terminal.has(job.status))throw Error('该任务已结束');
  if(!confirm(job.status==='waiting_gpu'?'取消排队 '+job.exp_name+'？若刚开始训练也会停止。':'停止任务 '+job.exp_name+'？准备/下载过程也会停止，只保留已保存的 checkpoint。'))return;
  const result=await api('/api/stop',{id});notice(result.message);
  await refreshJobs();await showJob(id);
}
async function refreshJobs(){
  const records=await api('/api/jobs');$('jobs').replaceChildren();if(!records.length)$('jobs').textContent='还没有任务。';
  for(const job of records){
    const row=node('div',undefined,'job-row'),button=node('button',job.exp_name,'job');
    button.append(node('small',`${statusNames[job.status]||job.status} · ${job.stage||''} · ${job.created_at}`));
    button.addEventListener('click',()=>perform(async()=>{await showJob(job.id);$('output-section').scrollIntoView({behavior:'smooth',block:'start'});}));row.append(button);
    if(!terminal.has(job.status)){const stop=node('button',job.status==='waiting_gpu'?'取消排队':'停止任务','danger');stop.addEventListener('click',()=>perform(()=>stopTask(job.id),stop));row.append(stop);}
    $('jobs').append(row);
  }
}
async function showJob(id){currentJob=id;const job=await api('/api/job?id='+id);if(currentJob!==id)return;$('stop-active').disabled=terminal.has(job.status);$('stop-active').textContent=job.status==='waiting_gpu'?'取消选中排队':'停止选中任务';$('stop').textContent=job.status==='waiting_gpu'?'取消排队':'停止任务';$('active-task').textContent=job.exp_name+' · '+(statusNames[job.status]||job.status);$('output-title').textContent=job.exp_name;$('output').textContent=job.log||'后台任务准备中…';$('job-status').textContent=(statusNames[job.status]||job.status)+' · '+job.stage;$('job-status').classList.remove('hidden');$('stop').classList.toggle('hidden',terminal.has(job.status));$('resume').classList.toggle('hidden',!terminal.has(job.status)||job.status==='completed');$('job-info').textContent=`配置：${job.config_path}\n权重：${job.checkpoint_dir}`+(job.error?'\n错误：'+job.error:'');}
async function showPreview(check){
  currentJob=null;$('stop-active').disabled=true;$('active-task').textContent='在任务记录中选择要停止的任务。';
  $('output-title').textContent=check?'数据与统计检查':'最终训练配置';
  $('output').textContent=check?'正在校验数据目录、元信息和归一化统计…':'正在生成最终配置…';
  $('job-info').textContent='请等待检查结果。';
  for(const id of ['job-status','stop','resume'])$(id).classList.add('hidden');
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
$('flash-timestamp').addEventListener('change',()=>perform(changeFlashFeatures));
$('flash-correlated').addEventListener('change',()=>perform(changeFlashFeatures));
$('preview').addEventListener('click',()=>perform(()=>showPreview(false),$('preview')));
$('check').addEventListener('click',()=>perform(()=>showPreview(true),$('check')));
$('start').addEventListener('click',()=>perform(async()=>{const job=await api('/api/start',request());notice((job.creates_config?'已保存新配置':'已复用原配置')+'，本次实验已记录；数据和统计检查通过后排队等待所选 GPU 全部空闲，再自动训练。');await refreshCatalog();await refreshJobs();await showJob(job.id);$('output-section').scrollIntoView({behavior:'smooth'});},$('start')));
$('reset').addEventListener('click',()=>perform(()=>chooseBaseline(baseline),$('reset')));
$('new-stats').addEventListener('click',independentStats);
$('sampling-mode').addEventListener('change',()=>{const enabled=$('sampling-mode').value==='weighted_replacement';$('groups-panel').classList.toggle('hidden',!enabled);if(enabled&&!$('groups').children.length){addGroup({name:'A',weight:7,episodes:[]});addGroup({name:'B',weight:3,episodes:[]});}updatePath();});
$('normal-sharpa-data').addEventListener('click',()=>perform(useNormalSharpaData,$('normal-sharpa-data')));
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
$('browse-select').addEventListener('click',()=>{browseTarget.value=browseTarget.id==='field-dataset_root'?appendDatasetPath(browseTarget.value,browseState.path):browseState.path;browseTarget.dispatchEvent(new Event('input'));browseTarget.dispatchEvent(new Event('change'));$('browser').close();});
async function refreshCatalog(){
  const info=await api('/api/baselines');
  $('queue-help').textContent=info.gpu_queue?'可以勾选忙碌的卡。启动后先用低优先级 CPU 准备和校验配置、数据与统计，再等所选 GPU 连续三次全部空闲后自动训练。关闭页面仍会排队，可在任务记录中取消。':'当前服务端尚未启用自动排队，请重启训练 UI 后刷新页面。';
  $('runtime').textContent=info.repository+'\n'+(info.revision?.branch||'未知分支')+' @ '+(info.revision?.commit||'未知版本')+'\nPython: '+info.python;
  for(const [id,entries] of [['baseline-list',info.baselines.filter(e=>e.kind!=='experiment')],['paper-list',info.baselines.filter(e=>e.kind==='experiment')],['personal-list',(info.personal||[]).filter(e=>e.available!==false)],['history-list',(info.personal||[]).filter(e=>e.available===false)]]){
    $(id).replaceChildren();
    for(const entry of entries){const button=node('button',entry.label,'baseline');button.dataset.id=entry.id;button.title=entry.file;button.disabled=entry.available===false;if(entry.description)button.append(node('small',entry.description,'config-description'));if(entry.owner)button.append(node('small','负责人：'+entry.owner,'config-description'));if(entry.unavailable_reason)button.append(node('small',entry.unavailable_reason,'config-description'));button.classList.toggle('selected',baseline===entry.id);button.addEventListener('click',()=>perform(()=>chooseBaseline(entry.id)));$(id).append(button);}
    if(!entries.length)$(id).textContent=id==='personal-list'?'暂无当前分支的个人配置；请选择上方正式入口。':id==='history-list'?'暂无其他分支的历史配置。':'暂无配置。';
  }
  return info;
}
$('refresh-configs').addEventListener('click',()=>perform(refreshCatalog,$('refresh-configs')));
perform(async()=>{const info=await refreshCatalog();if(info.baselines.length)await chooseBaseline(info.baselines.find(e=>e.id.includes('tomato_sharpa')&&e.id.endsWith('flash_fullft_v2'))?.id||info.baselines[0].id);await Promise.all([refreshGPUs(),refreshJobs()]);});
let polling=false;setInterval(async()=>{if(polling||document.hidden)return;polling=true;try{if(currentJob)await showJob(currentJob);await refreshJobs();}catch(error){notice('连接中断：'+error.message,true);}finally{polling=false;}},5000);
