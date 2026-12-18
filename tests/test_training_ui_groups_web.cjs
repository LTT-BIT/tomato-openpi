// Run with: node --test tests/test_training_ui_groups_web.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');

class Element {
  constructor(tag) { this.tag=tag; this.children=[]; this.dataset={}; this.value=''; this.classList={add(){},remove(){},toggle(){}}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children=children; }
  addEventListener() {}
  dispatchEvent() {}
  querySelectorAll(tag) { return this.children.flatMap(el=>[...((el.tag===tag||(tag==='input:checked'&&el.tag==='input'&&el.checked))?[el]:[]),...el.querySelectorAll(tag)]); }
}
function setup() {
  const elements=new Map(['groups-panel','flash-polynomial','coefficient-help','flash-features','flash-timestamp','flash-correlated','flash-features-help','protocol','groups','groups-result','sampling-mode','dataset-candidates','apply-datasets','wandb-mode','auto-norm'].map(id=>[id,new Element('div')]));
  elements.get('sampling-mode').value='weighted_replacement';
  const context=vm.createContext({URLSearchParams,Event:class {},location:{hash:''},document:{
    getElementById:id=>elements.get(id), createElement:tag=>new Element(tag), querySelectorAll:()=>[],
  }});
  const source=fs.readFileSync(path.join(__dirname,'../scripts/training_ui_web/app.js'),'utf8');
  // Load the actual form logic; startup/polling bindings are exercised by the browser.
  vm.runInContext(source.slice(0,source.indexOf("$('preview').addEventListener")),context);
  vm.runInContext(`baseline='example'; protocol={}; fields.set('dataset_root',{input:{value:'/data'}});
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
    {name:'A',weight:7,episodes:'0-1'}, {name:'B',weight:3,episodes:'4'}, {name:'C',weight:1,episodes:'8'},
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

for(const mutation of ["fields.get('dataset_root').input.value='/new'",'loadingVersion++',"$('sampling-mode').value='epoch_shuffle'","addGroup({name:'manual',weight:2,episodes:[9]})"]){
  test('in-flight result cannot overwrite changed input: '+mutation,async()=>{
    const {context,run}=setup(); context.result=detected;
    run('let finish; api=()=>new Promise(resolve=>{finish=resolve})');
    const pending=run('detectGroups()'); run(mutation);
    const changed=run('JSON.stringify(groupInputs())'); run('finish(result)');
    await assert.rejects(pending,/请重新读取/);
    assert.equal(run('JSON.stringify(groupInputs())'),changed);
  });
}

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


test('normal shortcut applies actual members in sealed order and reuses existing stats',async()=>{
  const {context,run,elements}=setup();
  context.calls=[];context.statsChanges=0;
  run(`baseline='training_configs.experiments.tomato_sharpa.baseline.example';protocol={};
    initial={dataset_roots:['/normal/b','/normal/a']};
    fields.get('dataset_root').input.dispatchEvent=()=>{};
    fields.set('sources',{input:{value:'',dispatchEvent(){}}});independentStats=()=>statsChanges++;
    api=async(path,data)=>{calls.push([path,data]);return {datasets:[{root:'/normal/a',selected:true},{root:'/normal/b',selected:true}],warnings:[]}};`);
  await run('useNormalSharpaData()');
  assert.equal(context.calls.length,1);
  assert.equal(context.calls[0][0],'/api/discover-datasets');
  assert.equal(context.calls[0][1].roots[0],'/mnt/data/train_platform/datasets/tomato_sharpa/normal/no-block-one');
  assert.equal(run("fields.get('dataset_root').input.value"),'/normal/b\n/normal/a');
  assert.equal(run("fields.get('sources').input.value"),'/normal/b\n/normal/a');
  assert.equal(context.statsChanges,0);
  assert.equal(elements.get('dataset-candidates').children.length,0);
});

test('pending discovered choices cannot be submitted before applying',()=>{
  const {run,elements}=setup();
  elements.get('dataset-candidates').append(new Element('label'));
  assert.throws(()=>run('request()'),/应用选中数据集/);
});

test('algorithm checkboxes remain independent across networks and output formats',()=>{
  const {run,elements}=setup();
  run(`initial={flash_correlation_beta:.3,action_horizon:50,asset_id:'original',dataset_root:'/data'};
    protocol={flash:true,flash_features_available:true,action_dim:58,model_action_dim:58,action_hz:30,actions:'absolute',prompt:'Pick tomato.'};
    for(const [key,value] of Object.entries({owner:'user',exp_name:'run01',asset_id:'original',action_horizon:'50',action_semantics:'absolute',network_architecture:'mamba',output_format:'pi05',prompt_mode:'stage',video_views:'4'}))fields.set(key,{input:{value,dispatchEvent(){}},type:'text'});`);
  for(const timestamp of [false,true])for(const correlated of [false,true]){
    elements.get('flash-timestamp').checked=timestamp;
    elements.get('flash-correlated').checked=correlated;
    run('changeFlashFeatures()');
    assert.equal(run('request().values.flash_timestamp'),timestamp);
    assert.equal(run('request().values.flash_correlation_beta'),correlated?.3:0);
    assert.equal(elements.get('flash-timestamp').disabled,false);
    assert.equal(elements.get('flash-correlated').disabled,false);
    assert.match(run("fields.get('exp_name').input.value"),/mamba_pi05_absolute/);
    assert.notEqual(run("fields.get('asset_id').input.value"),'original');
  }
});

test('T3 feature controls reject unsupported recipes',()=>{
  const {run,elements}=setup();
  run("initial={};protocol={flash:false,flash_features_available:false};syncFlashFeatures()");
  assert.equal(elements.get('flash-timestamp').disabled,true);
  assert.equal(elements.get('flash-correlated').disabled,true);
  assert.throws(()=>run('changeFlashFeatures()'),/不支持/);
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

test('FLASH coefficient choices, statistics identity, and pi05 isolation',()=>{
  const {run,elements}=setup();
  run(`initial={flash_correlation_beta:0,dataset_root:'/data'};
    $('sampling-mode').value='epoch_shuffle';
    protocol={flash:true,flash_features_available:true};
    for(const [key,value] of Object.entries({owner:'user',exp_name:'run01',asset_id:'keep',action_semantics:'absolute',network_architecture:'mamba',output_format:'flash',prompt_mode:'stage',video_views:'4',flash_representation:'H6_12',flash_loss_reduction:'group_balanced',flash_arm_loss_weight:'0.3',flash_hand_loss_weight:'0.7'}))
      fields.set(key,{input:{value,dispatchEvent(){}},type:key.endsWith('_weight')?'float':'text'});
    changeFlashFeatures(true);`);
  assert.equal(run('request().values.flash_arm_loss_weight'),.3);
  assert.equal(run('request().values.asset_id'),'keep');
  assert.match(elements.get('flash-features-help').textContent,/670维/);
  run("fields.get('flash_loss_reduction').input.value='valid_mean';changeFlashFeatures(true)");
  assert.equal(run("fields.get('flash_hand_loss_weight').input.disabled"),true);
  assert.equal(run('request().values.asset_id'),'keep');
  run("fields.get('flash_representation').input.value='U12';changeFlashFeatures()");
  assert.match(elements.get('flash-features-help').textContent,/754维/);
  assert.match(run('request().values.asset_id'),/_u12_/);
  run("fields.get('output_format').input.value='pi05';changeFlashFeatures()");
  assert.equal(run('request().values.flash_representation'),undefined);
  assert.equal(run("fields.get('flash_loss_reduction').input.disabled"),true);
  assert.match(elements.get('flash-features-help').textContent,/2900维/);
});
