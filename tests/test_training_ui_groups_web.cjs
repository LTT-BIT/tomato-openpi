// Run with: node --test tests/test_training_ui_groups_web.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');

class Element {
  constructor(tag) { this.tag=tag; this.children=[]; this.dataset={}; this.value=''; this.classList={add(){},remove(){},toggle(){}}; }
  set value(v) { this._value=String(v); }
  get value() { return this._value; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children=children; }
  addEventListener() {}
  dispatchEvent() {}
  querySelector(selector) { const key=selector.match(/^\[data-key=(.*)\]$/)?.[1]; if(key)return this.querySelectorAll('input').find(el=>el.dataset.key===key); const value=selector.match(/^\[value=(.*)\]$/)?.[1]; return this.children.find(el=>el.value===value); }
  querySelectorAll(tag) { return this.children.flatMap(el=>[...((el.tag===tag||(tag==='input:checked'&&el.tag==='input'&&el.checked))?[el]:[]),...el.querySelectorAll(tag)]); }
}
function setup() {
  const elements=new Map(['groups','groups-result','sampling-mode','dataset-candidates','apply-datasets','wandb-mode','auto-norm'].map(id=>[id,new Element('div')]));
  elements.get('sampling-mode').value='weighted_replacement';
  for(const value of ['weighted_replacement','stratified_batch_shuffle','stratified_batch_replacement'])elements.get('sampling-mode').append(Object.assign(new Element('option'),{value}));
  const context=vm.createContext({URLSearchParams,Event:class {},location:{hash:''},document:{
    getElementById:id=>elements.get(id), createElement:tag=>new Element(tag), querySelectorAll:()=>[],
  }});
  const source=fs.readFileSync(path.join(__dirname,'../scripts/training_ui_web/app.js'),'utf8');
  // Load the actual form logic; startup/polling bindings are exercised by the browser.
  vm.runInContext(source.slice(0,source.indexOf("$('preview').addEventListener")),context);
  vm.runInContext(`baseline='example'; fields.set('dataset_root',{input:{value:'/data'}});
    updatePath=()=>{}; notice=()=>{};
    addGroup({name:'A',weight:7,episodes:[99]}); addGroup({name:'B',weight:3,episodes:[]});`,context);
  return {context,elements,run:code=>vm.runInContext(code,context)};
}
const detected={episodes:4,frames:40,groups:[
  {name:'A',episodes:[0,1],frames:20,source_root:'/old/A-subtask'},
  {name:'B',episodes:[4],frames:10,source_root:'/old/B-subtask'},
  {name:'C',episodes:[8],frames:10,source_root:'/old/C'},
]};

test('auto-fill keeps weights, defaults new groups, and compacts episode ranges',async()=>{
  const {context,run,elements}=setup();
  context.result=detected;
  run('api=async()=>result');
  await run('detectGroups()');
  assert.deepEqual(JSON.parse(run('JSON.stringify(groupInputs())')), [
    {name:'A',weight:'7',loss_weight:'1',episodes:'0-1'}, {name:'B',weight:'3',loss_weight:'1',episodes:'4'}, {name:'C',weight:'1',loss_weight:'1',episodes:'8'},
  ]);
  assert.match(elements.get('groups-result').textContent,/4 条 episode/);
  assert.equal(run("JSON.stringify(parseIds(formatIds([5,2,1,0,5])))"),'[0,1,2,5]');
});

test('failed detection preserves existing groups',async()=>{
  const {run}=setup(); const before=run('JSON.stringify(groupInputs())');
  run("api=async()=>{throw Error('missing provenance')}");
  await assert.rejects(run('detectGroups()'),/missing provenance/);
  assert.equal(run('JSON.stringify(groupInputs())'),before);
});

test('loading an existing group preserves its episode order',()=>{
  const {run}=setup();
  run("$('groups').replaceChildren(); addGroup({name:'existing',weight:1,episodes:[5,0,2]})");
  assert.equal(run('groupInputs()[0].episodes'),'5,0,2');
});

for(const mutation of ["fields.get('dataset_root').input.value='/new'",'loadingVersion++',"$('sampling-mode').value='epoch_shuffle'","paperTrial='t3'","addGroup({name:'manual',weight:2,episodes:[9]})"]){
  test('in-flight result cannot overwrite changed input: '+mutation,async()=>{
    const {context,run}=setup(); context.result=detected;
    run('let finish; api=()=>new Promise(resolve=>{finish=resolve})');
    const pending=run('detectGroups()'); run(mutation);
    const changed=run('JSON.stringify(groupInputs())'); run('finish(result)');
    await assert.rejects(pending,/请重新读取/);
    assert.equal(run('JSON.stringify(groupInputs())'),changed);
  });
}

test('target percentages normalize relative weights and reject zero weights',()=>{
  const {run}=setup();
  assert.equal(run("JSON.stringify(groupShares([{weight:7},{weight:3}]))"),'[0.7,0.3]');
  assert.equal(run("JSON.stringify(groupShares([{weight:7},{weight:0}]))"),'[]');
});

test('stop from a task row targets that job, including download/preparation stages',async()=>{
  const {context,run}=setup(); context.calls=[];context.confirm=()=>true;
  run(`currentJob='another-job';
    api=async(path,data)=>{calls.push([path,data]);return path.startsWith('/api/job?')?{status:'running',stage:'下载权重',exp_name:'selected'}:{message:'已请求停止'};};
    refreshJobs=async()=>{};showJob=async id=>{calls.push(['shown',id]);};`);
  await run("stopTask('selected-job')");
  assert.equal(context.calls[1][0],'/api/stop');
  assert.equal(context.calls[1][1].id,'selected-job');
  assert.equal(context.calls[2][1],'selected-job');
});

test('stop cancellation and completed jobs do not send stop requests',async()=>{
  const {context,run}=setup();context.calls=[];context.confirm=()=>false;
  run("api=async(path,data)=>{calls.push(path);return {status:'running',exp_name:'test'};}");
  await run("stopTask('id')");
  assert.equal(context.calls.length,1);
  run("api=async()=>({status:'completed'})");
  await assert.rejects(run("stopTask('id')"),/已结束/);
});

test('parent discovery keeps full selected and subtasks unchecked, then applies only checked roots',async()=>{
  const {context,run,elements}=setup();
  context.discovery={datasets:[
    {root:'/0924/A',episodes:106,frames:10,fps:30,selected:true},
    {root:'/1010/full',episodes:191,frames:20,fps:30,selected:true},
    {root:'/1010/subtasks',episodes:760,frames:20,fps:30,selected:false,note:'alternative'},
  ],warnings:[]};
  run("api=async()=>discovery;fields.get('dataset_root').input.dispatchEvent=()=>{};fields.set('sources',{input:{value:'',dispatchEvent(){}}});independentStats=()=>{};");
  await run('discoverDatasets()');
  assert.equal(elements.get('dataset-candidates').querySelectorAll('input:checked').length,2);
  run('applyDatasets()');
  assert.equal(run("fields.get('dataset_root').input.value"),'/0924/A\n/1010/full');
  assert.equal(run("fields.get('sources').input.value"),'/0924/A\n/1010/full');
  assert.equal(elements.get('groups').children.length,0);
});

test('changed directory cannot apply stale discovery, and browser can append multiple paths',async()=>{
  const {context,run}=setup();context.discovery={datasets:[],warnings:[]};
  run("api=async()=>discovery;initial={dataset_root:'/default'};");
  assert.equal(run("appendDatasetPath('/default','/0924')"),'/0924');
  assert.equal(run("appendDatasetPath('/0924','/1010')"),'/0924\n/1010');
  await run('discoverDatasets()');
  run("fields.get('dataset_root').input.value='/changed'");
  assert.throws(()=>run('applyDatasets()'),/目录已修改/);
});

test('launch request carries every selected root in order while one root keeps legacy shape',()=>{
  const {run}=setup();
  run("$('sampling-mode').value='epoch_shuffle';fields.get('dataset_root').input.value='/a\\n/b';fields.set('owner',{input:{value:'tester'},type:'text'});");
  assert.equal(run('JSON.stringify(request().values.dataset_roots)'),'["/a","/b"]');
  assert.equal(run('request().values.dataset_root'),'/a');
  run("fields.get('dataset_root').input.value='/a'");
  assert.equal(run('request().values.dataset_roots'),undefined);
});

test('four-mode summary shows effective RTC and Paper details only for Paper',()=>{
  const {run,elements}=setup();
  elements.set('protocol',new Element('div'));
  run(`initial={rtc_max_delay:0,action_semantics:'absolute',assets_dir:'/assets',asset_id:'ordinary'};
    protocol={action_dim:58,model_action_dim:58,action_hz:30,cameras:['base','left','right'],prompt:'Pick tomato.'};
    fields.set('rtc_max_delay',{input:{value:10}});renderProtocol();`);
  let text=elements.get('protocol').children.map(el=>el.textContent).join('\n');
  assert.match(text,/普通 π0.5.*RTC 最大延迟 10/);
  assert.doesNotMatch(text,/beta=/);
  assert.match(text,/\/assets\/ordinary/);
  run(`paperTrial='t3';initial.paper_trial='t3';
    fields.set('assets_dir',{input:{value:initial.assets_dir}});fields.set('asset_id',{input:{value:initial.asset_id}});
    protocol.paper_algorithm={mode:'timestamp_zscore_arms',beta:.5,asset_sha256:'fixture-hash'};renderProtocol();`);
  text=elements.get('protocol').children.map(el=>el.textContent).join('\n');
  assert.match(text,/Paper 专用配置.*RTC 最大延迟 10/);
  assert.match(text,/timestamp_zscore_arms.*beta=0.5.*fixture-hash/);
});

test('Paper action selector disables absolute without affecting ordinary baseline',()=>{
  const {run,context}=setup();
  context.container=new Element('div');
  run(`paperTrial='t1';initial={action_semantics:'delta'};protocol={delta_available:true,paper_algorithm:{mode:'timestamp_zscore_arms'}};
    addField(container,['action_semantics','监督','action-semantics'],'delta','delta');`);
  assert.equal(run("fields.get('action_semantics').input.querySelector('[value=absolute]').disabled"),true);
  run(`paperTrial='none';protocol={delta_available:true};addField(container,['action_semantics','监督','action-semantics'],'absolute','absolute');`);
  assert.notEqual(run("fields.get('action_semantics').input.querySelector('[value=absolute]').disabled"),true);
});

test('GUI checkboxes select T1/T2/T3, lock sampling, rotate assets and restore native mode',()=>{
  const {run,elements,context}=setup();
  for(const id of ['paper-timestamp','paper-correlated','paper-fields','paper-summary','protocol','groups-panel','discover-datasets','new-stats','detect-groups','group-source-help'])elements.set(id,new Element('div'));
  for(const value of ['weighted_replacement','stratified_batch_shuffle','stratified_batch_replacement'])elements.get('sampling-mode').append(Object.assign(new Element('option'),{value}));
  run(`initial={paper_trial:'none',asset_id:'ordinary',assets_dir:'/assets',dataset_root:'/data',action_semantics:'absolute',action_horizon:50};
    protocol={paper_available:true,action_dim:58,model_action_dim:58,action_hz:30,cameras:['base','left','right'],prompt:'Pick tomato.'};
    for(const [key,value] of Object.entries({exp_name:'run01',asset_id:'ordinary',assets_dir:'/assets',action_horizon:'50',rtc_max_delay:'10'}))fields.set(key,{input:Object.assign(document.createElement('input'),{value})});
    `);
  const input=new Element('select');input.value='absolute';input.append(Object.assign(new Element('option'),{value:'absolute'}));
  context.inputForTest=input;
  run("fields.set('action_semantics',{input:inputForTest});independentStats=()=>{fields.get('asset_id').input.value='independent_paper_'+paperTrial};");
  elements.get('paper-timestamp').checked=true;
  run('changePaperFeatures()');
  assert.equal(run('paperTrial'),'t1');
  assert.equal(input.value,'delta');
  assert.equal(input.querySelector('[value=absolute]').disabled,true);
  assert.equal(elements.get('sampling-mode').value,'epoch_shuffle');
  assert.equal(run('groupInputs().length'),0);
  assert.equal(run('paperAlgorithm().beta'),0);
  assert.match(run("fields.get('asset_id').input.value"),/paper_t1$/);
  elements.get('paper-correlated').checked=true;run('changePaperFeatures()');
  assert.equal(run('paperTrial'),'t3');assert.equal(run('paperAlgorithm().beta'),.5);
  elements.get('paper-timestamp').checked=false;run('changePaperFeatures()');
  assert.equal(run('paperTrial'),'t2');assert.equal(run('paperAlgorithm().mode'),'global_quantile');
  elements.get('paper-correlated').checked=false;run('changePaperFeatures()');
  assert.equal(run('paperTrial'),'none');assert.equal(run('paperAlgorithm()'),null);
  assert.equal(input.querySelector('[value=absolute]').disabled,false);
  assert.equal(run("fields.get('asset_id').input.value"),'ordinary');
  assert.equal(run('request().values.paper_trial'),'none');
});

test('T3 on the ordinary form preserves selected roots, RTC and group weights',()=>{
  const {elements,run}=setup();
  for(const id of ['paper-fields','paper-timestamp','paper-correlated','paper-summary','discover-datasets','new-stats','detect-groups','group-source-help']){
    elements.set(id,new Element('div'));
  }
  run(`initial={dataset_root:'/original',action_semantics:'absolute',action_horizon:50,paper_trial:'none'};
    protocol={paper_available:true,paper_weighted_sampling:true};renderProtocol=()=>{};
    fields.get('dataset_root').input.value='/different location\\n/other/source';
    independentStats=()=>{};
    for(const [key,value] of Object.entries({exp_name:'experiment_absolute',action_horizon:'50',rtc_max_delay:'10',action_semantics:'absolute'})){
      fields.set(key,{input:Object.assign(document.createElement('input'),{value})});
    }
    fields.get('action_semantics').input.append(Object.assign(document.createElement('option'),{value:'absolute'}));`);
  const before=run('JSON.stringify(groupInputs())');
  elements.get('paper-timestamp').checked=true;
  elements.get('paper-correlated').checked=true;
  run('changePaperFeatures()');
  assert.equal(run('paperTrial'),'t3');
  assert.equal(run("fields.get('action_semantics').input.value"),'delta');
  assert.equal(run("fields.get('rtc_max_delay').input.value"),'10');
  assert.equal(run("fields.get('dataset_root').input.value"),'/different location\n/other/source');
  assert.equal(run('JSON.stringify(groupInputs())'),before);
  assert.equal(elements.get('sampling-mode').value,'weighted_replacement');
});

for(const mode of ['stratified_batch_shuffle','stratified_batch_replacement']){
  test('group loss weights survive detection and request: '+mode,async()=>{
    const {context,run}=setup();context.result=detected;
    run(`$('sampling-mode').value='${mode}';$('groups').replaceChildren();addGroup({name:'A',weight:7,loss_weight:2.5,episodes:[99]});api=async()=>result`);
    await run('detectGroups()');
    assert.equal(Number(run('groupInputs()[0].loss_weight')),2.5);
    const values=JSON.parse(run('JSON.stringify(request().values)'));
    assert.equal(values.sampling_mode,mode);
    assert.equal(values.sampling_groups[0].loss_weight,2.5);
    assert.equal(values.sampling_groups[1].loss_weight,undefined);
    assert.equal(values.sampling_groups[0].weight,7);
  });
}

test('BC protocol shows delivered reasons, eligible starts and fixed 30Hz sampling guidance',()=>{
  const {run,elements}=setup();
  elements.set('protocol',new Element('div'));
  run(`initial={assets_dir:'/assets',asset_id:'bc',rtc_max_delay:0,action_semantics:'delta'};
    protocol={cameras:['cam0','cam2','cam1'],action_dim:58,model_action_dim:58,action_hz:30,actions:'delta',prompt:'Harvest',
      bc_sources:[{role:'bc',episodes:12,eligible_starts:240,reasons:['F01_early','F02_retry'],corrections:8,prompt_sources:['operator_reason_mapping'],root:'/bc/batch'}]};
    renderProtocol();`);
  const text=elements.get('protocol').children.map(el=>el.textContent).join('\n');
  assert.match(text,/固定 30Hz/);
  assert.match(text,/7:3，5:5/);
  assert.match(text,/F01_early \/ F02_retry/);
  assert.match(text,/240 个有效起点/);
  assert.match(text,/接管 8/);
  assert.match(text,/operator_reason_mapping/);
});

test('BC preparation uses selected pools and automatic count without unrelated baseline data',()=>{
  const {run,elements}=setup();
  for(const [id,value] of Object.entries({'bc-demo-roots':'/demo/a\n/demo/b','bc-bc-roots':'/bc/delivery','bc-views':'4','bc-training-method':'vlm_lora_expert_full','bc-demo-count':'','bc-demo-weight':'7','bc-bc-weight':'3'}))elements.set(id,Object.assign(new Element('input'),{value}));
  for(const [id,checked] of [['bc-reason-early',false],['bc-reason-retry',true],['bc-reason-roll',false]])elements.set(id,Object.assign(new Element('input'),{checked}));
  run(`$('sampling-mode').value='epoch_shuffle';
    fields.set('owner',{input:{value:'tester'},type:'text'});
    fields.set('exp_name',{input:{value:'bc_trial'},type:'text'});
    fields.set('batch_size',{input:{value:'256'},type:'int'});
    fields.set('sources',{input:{value:'unrelated-source'},type:'lines'});
    fields.set('asset_id',{input:{value:'unrelated-statistics'},type:'text'});`);
  const payload=JSON.parse(run('JSON.stringify(bcRequest())'));
  assert.deepEqual(payload.bc,{reasons:['F02_retry'],training_method:'vlm_lora_expert_full',demo:['/demo/a','/demo/b'],bc:['/bc/delivery'],video_views:4,expected_demo_episodes:null,demo_weight:7,bc_weight:3});
  assert.equal(payload.values.batch_size,256);
  assert.equal(payload.values.exp_name,'bc_trial');
  assert.equal(payload.values.rtc_max_delay,0);
  for(const key of ['dataset_root','sources','asset_id','sampling_mode'])assert.equal(payload.values[key],undefined);
});

for(const prepareOnly of [true,false])test('BC submission chooses explicit preparation or training: '+prepareOnly,async()=>{
  const {run,context,elements}=setup();context.calls=[];
  elements.set('output-section',Object.assign(new Element('div'),{scrollIntoView(){}}));
  run(`bcRequest=()=>({bc:{demo:['/demo'],bc:['/bc']}});
    api=async(path,body)=>{calls.push([path,body]);return {id:'prepared-job'};};
    refreshJobs=async()=>{};showJob=async id=>calls.push(['shown',id]);`);
  await run(`submitBc(${prepareOnly})`);
  assert.equal(context.calls[0][0],prepareOnly?'/api/bc/prepare':'/api/bc/start');
  assert.equal(context.calls[1][1],'prepared-job');
  assert.equal(run("jobStatus({status:'completed',prepare_only:true})"),'准备完成');
});

test('waiting jobs show the blocker and allow cancellation',async()=>{
  const {run,context,elements}=setup();
  const jobs=new Element('div');elements.set('jobs',jobs);
  context.queue=[{id:'test',exp_name:'demo',status:'waiting_gpu',stage:'仍在使用的 GPU 3'}];
  run("api=async()=>queue");
  await run("refreshJobs()");
  const [button,cancel]=jobs.children[0].children;
  assert.match(button.children.at(-1).textContent,/排队等卡.*GPU 3/);
  assert.equal(cancel.textContent,'取消排队');
});
