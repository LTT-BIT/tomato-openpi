> 2026-12-15 清理：RECAP v1（单头 TD、全局反馈、`recap_head`／`recap_inputs`／`recap_features`／`recap_dataset`／`recap_policy`、`scripts.recap*` 五个 v1 入口、`policy.py`、`v1.json`、`formal_2s.json`）已删除，需要时从 e4a17c2 取回。`checkpoint_identity` 移到 `openpi.training.recap`，计算方法不变。v2 的 experience／价值代码是 v3 的底座，保留。

# Franka–Sharpa RECAP v3（默认入口）

默认配置为 `v3.json`、`policy_config.py`、`b32_s20000.json`，正式模块为 `scripts.recap_v3`。下方 v1/v2、BCE、gamma=1 与旧 TD 配置仅供历史复核，不能作为本轮入口。本次提交只归档、CPU 复现和推送，不更新正在运行的服务器代码快照，不停止、不重启、不另开训练。`auto_start=false` 表示配置不会自动开训，不能把这个静态字段当作服务器当前训练状态。

## 第三步：从全量缓存到条件发布

349 条、1,236,503 帧（209 条示范 + 140 条 DAgger），统一30Hz。π⁰为 in_hand204_b_crop full-FT 15000，沿用它的 crop、delta_v3、58维顺序和 norm。全量特征提取最终使用 batch24、每卡8个单线程CPU预处理worker、6张 NVIDIA RTX PRO 5000 72GB Blackwell；float32缓存为2048维VLA前缀+58维state。分片按整episode分配，合并按冻结清单的UID/帧号/时间戳回到原序，校验重复、缺失、有限值、SHA、逐行与分片相等及源文件不变。已发布缓存不重写。

| 固定输入 | SHA256 |
|---|---|
| conditions-v3/frames.parquet | `cc70887248a02979773d4e09ac21c17c84503183e03eae320bcc2305e8507364` |
| 全量 features.npy | `d5148ebe6c55c965168205b44b3cb71dc570ffa1decff370f45d2ccbefefa437` |
| π⁰ norm_stats.json | `a623ccc815822fe086d66e8c2ce6f65d0f948189bb28ca49fb875506e95f5386` |
| Value因果覆盖537帧 features.npy | `1b32c1928848296d8700bc52d963a3a66da82b39ed4c221348458893217997c0` |

**v1不采用**：无折扣MC的远期回报尺度大，50帧成对误差差分std为0.04363，超过0.0052的50帧步进尺度和0.0155的接管成本尺度，原始A易被误差主导。**v2不采用**：加入标准化、正则化及因果输入仍不足，普通策略帧A的std为0.04710（要求<0.0155），Retry/Roll负窗口原始A为负仅65.67%（要求≥85%），原预先声明的固定窗口预警检验也未全部通过。历史记录见 `v3_acceptance.json`，不删除失败结果。

**v3的训练变化是折扣MC目标**：gamma=1−1/300，有效时域约300帧/10秒；`G[t]=reward[t]+gamma*G[t+1]`，真实成功终点后续为0，不bootstrap。每步成本、接管成本C=150和归一化分母9672不变。Advantage相应为 `A[t]=sum(gamma**k*r[t+k], k=0..49)+gamma**50*V[t+50]-V[t]`，尾部截断到episode末尾，不跨episode。

保持单一整体标量Head，离线episode五折OOF，不做五头平均。每折输入：2106维基础特征按该折训练集mean/std标准化（std下限1e-6），再接6维因果输入（保留帧计时/9672 + 五类阶段one-hot，含UNKNOWN），2112→256→1。只用当前/过去阶段；开头537个空阶段不能用未来首个阶段，Value前缀改用 `Current task stage is unknown` 重新编码的只读覆盖层；基础缓存不变。策略仍遵循已审阅的阶段填补规则。禁止加入最终episode长度、未来接管、最终进度或标签作为Value输入。

Huber、AdamW(lr=1e-4/3, weight_decay=.01)、隐藏层GELU后dropout=.2；batch256中64个近接管/人工帧、192个其余训练帧；验证按自然分布，patience10、min_delta1e-6、max_epochs100。外折只生成OOF，不参与早停。五折均训练14轮、最佳第4轮。合并OOF MAE=0.0028794、RMSE=0.0041838；成对残差std=0.0028246，接管附近std=0.0033849，均低于0.0052与0.0155。这些是冻结349条数据上的OOF结果，不是机器人闭环成功率。

**明确验收边界**：v3的初始四项检查并非全部通过：未来5秒接管的−V AUC=0.78544、Retry/Roll原始A为负90.46%、最佳轮次检查通过；但旧的独立−A预警AUC=0.44431，未达到0.60。不能把 `diagnostics/report.json` 的 `all_checks_pass=false` 改成true。随后用户确认的增量检验排除包含接管惩罚或端点已越过下次接管的窗口，在V(t)十个等频组内用−A预测(t+50,t+200]的human_start：431,159个合格策略帧，按正样本数加权AUC=0.6118617≥0.60，10/10组AUC>0.5（要求至少8组）。Early=0.65860、Retry=0.61029；精确值及定义见 `v3_acceptance.json`。条件发布使用的是这份增量检验的放行证明。

条件规则保持：示范/人工强制正，Retry/Roll已有2秒负窗口强制负，其余有效策略帧按A前30%为正；stage_filled等例外始终无条件。发布共886,753正、323,368负、26,382无条件；其中Retry/Roll强制负12,438。没有改变原始local01字段或动作监督。

## 仓库入口与复现

以下是需要显式运行的命令示例，本次归档不执行训练或重提取。输出均指向**全新版本目录**，原始数据、已发布目录及正在运行快照只读。Python环境复用服务器已固定的pi05公共环境；模块根需加入PYTHONPATH。`RECAP_RUNTIME_ROOT` 默认为 `/home/mengxiang/workspace/training_runtimes`。

1. 全量特征：设置 `RECAP_FEATURE_RUN_DIR=<全新目录>`、`RECAP_FEATURE_SHARDS=6`、`RECAP_INPUTS=<冻结experience>`；运行 `python -m scripts.recap_v3.features.runner prepare`。为每个rank显式分配一张空闲GPU，运行 `python -m scripts.recap_v3.features.runner extract --batch 24 --rank <rank>`；每个GPU仅用原Dataset/编码器，保留resume-mask已提交行。全部分片完成后，CPU执行 `python -m scripts.recap_v3.features.merge`。独立只读核验：`python -m scripts.recap_v3.features.verify --cache <cache> --inputs <experience>`。运行使用不可变代码快照；无.git的快照需设置 `RECAP_SOURCE_COMMIT=<归档提交号>`。源码指纹变化时拒绝续提或合并。
2. Value：`RECAP_VALUE_DIR=<全新value目录> JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m scripts.recap_v3.value.prepare`；读取冻结experience/已发布缓存，复用历史value-v2因果覆盖层。然后保持相同环境，对fold0..4逐一运行 `python -m scripts.recap_v3.value.train_fold --fold <fold>`；完成后 `python -m scripts.recap_v3.value.merge_predictions`、`python -m scripts.recap_v3.value.evaluate`。不依赖临时目录里的Python代码；历史清单和复核结果仍为只读输入。
3. 增量检验：`RECAP_VALUE_DIR=<value目录> RECAP_VALIDITY_DIR=<全新检验目录> JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m scripts.recap_v3.incremental_validity`。原来的独立预警结果与后续增量验收分别保留。
4. 复现已发布conditions-v3（不重新拟合）：`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m scripts.recap_v3.publish_conditions --output <全新目录>`。读取冻结v3输入、OOF预测、增量放行证明及norm；重新计算A/百分位/条件，按原PyArrow顺序、类型与zstd写帧表。输出frames SHA必须与上表一致；发布者代码SHA和新manifest允许变化，不冒充旧manifest。精确文件复现需沿用原pi05环境中的PyArrow版本。禁止输出到现有conditions-v3。

## π¹正式训练配置归档

`policy_config.py` 默认读取conditions-v3，严格验证帧表/manifest SHA；基础权重和norm沿用π⁰，由 `StrictFullftLoRALoader`逐叶检查，禁止随机补基础参数。仅VLM rank16与action expert rank32 LoRA更新，vision及所有projection冻结；条件句训练时30%丢弃，推理固定positive、不开CFG。flow matching动作监督仅由逐维action_mask × 逐步有效horizon决定，无known或条件门控。

`b32_s20000.json`：global batch32、默认FSDP8（可按原入口8/4/2卡分摊）、32个CPU loader worker、20,000步；全349条逐帧均匀epoch_shuffle，data_seed42001，不设来源比例。总消费640,000个互不重复起点，约全量51.76%，不是完整一轮。lr warmup1000、peak2.5e-5、decay_steps30000、decay_lr2.5e-6；AdamW b1=.9/b2=.95/eps1e-8/weight_decay1e-10，梯度裁剪1。动作块50步，execute_steps15只作部署记录。每完成2500步保存并保留2500..20000，W&B offline，checkpoint位于本人home工程的checkpoints下，不写临时任务目录。

`RECAP_POLICY_RUN_DIR=<全新job目录>` 指向运行状态而非代码。先创建新job并显式运行CPU loader测量 `python -m scripts.recap_v3.policy.decode`，再由用户授权执行 `python -m scripts.recap_v3.policy.launch smoke --execute`。smoke检查仅LoRA变化、保存恢复及下一批一致性；通过后仍需显式 `formal --execute`，没有自动gate/排队。新源码不能直接接管当前b32_s20000或复用它的进程。归档配置与当前运行快照并存，不回写服务器共享checkout。

---

# 历史：Franka–Sharpa RECAP v2

历史 v2 入口是 `v2.json`、`policy_v2.py` 和 `python -m scripts.recap_v2`。`auto_start=false`，没有启动正式训练。下方 v1 说明仅用于复核历史产物，不再作为 v2 的目标、缓存或策略入口。

## d1bc748 审阅后：阶段映射与五折交叉拟合（历史 v2 规则）

DAgger不读取task_prompt作为训练指令，按只读 `value/episode_value_index.parquet` 中的 recorded_stage、UID、帧号及源时间戳严格关联；映射表在v2.json。pickup→grasps/lifts，harvest_1/harvest_2→picks tomatoes，adjust_in_hand→adjusts，return_stem→returns，与209条示范已审核阶段指令集合必须完全一致。Value缓存与策略都只消费新experience的 `stage_prompt`，旧task_prompt产物禁止作为入口。

537个原始空阶段帧已逐episode只读核查：26条episode、全部开头，HOLD514/RESUMING23，human_start前后5秒内0帧；单条最多47帧，占比最高1.23%。按用户授权开头沿用首个有效阶段pickup，中尾沿用前一有效阶段；保留原recorded_stage=null，新增resolved_recorded_stage、stage_filled、stage_fill_position。填补帧始终condition=null且不进入百分位，合法动作监督与MC Value照常使用填补后的prompt。发现单条缺失超过150帧或5%、整条无阶段、未知阶段、或中间空段夹在不同阶段之间时先失败等待复核，不回退任务目标。详见最新crossfit报告及26条逐条审计表。

Value架构仍为2106→256→1，但离线训练5个episode外折Head。按episode和来源确定性分成5折；每折外部约20%episode只负责OOF评分，其余episode再划20%为内验证、其余训练。内验证的自然分布Huber决定最佳checkpoint与早停，外折不参与模型选择。默认patience=5、min_delta=1e-6；max_epochs=100是上限，不固定10轮。每帧predicted_value只来自从未训练过该episode的那一折；不训练第六个全量Head、不取五折平均。发布时校验完整覆盖、折号和训练/内验证/外折episode互斥，拒绝旧的in-sample评分。

Value训练专用近接管池：源时间戳位于任意human_start前5秒且is_policy的保留帧，联合全部is_human帧。每batch256固定抽64个近接管、192个其余训练帧，两池均打乱循环，不抽验证或外折帧；每轮长短取覆盖两个池所需batch数的较大值。MC目标及Huber不变，无重要性权重。内外验证保持自然分布。策略仍全保留帧均匀epoch_shuffle，采样与损失不使用value_near_takeover。

五折共享同一份349条真实VLA缓存，不重复提取五次；映射prompt改变了输入，旧task_prompt缓存不能重绑定复用。`fit`的--resume指向完整交叉拟合运行目录，恢复各折最近完整epoch及optimizer、最佳checkpoint和耐心计数；所有恢复输出写新目录。`selected`仅用于该折评分，训练恢复读取epoch检查点。

`fit`输出全帧OOF predictions.parquet（含prediction_fold）、predictions.json（含五折episode计划及权重指纹）、每折report.json和合并validation.json。`analyze`重新报告每折及合并的global/near_takeover MAE、RMSE和[(V[t+50]-V[t])-(G[t+50]-G[t])]标准差；仅使用同episode成对帧，近接管成对统计要求两端都在近接管池。同时给出相对0.0052/0.0155的比值和是否低于阈值，不将CPU合成测试当作真实模型性能。

## 数据与目标

349 条、1,236,503 帧、30Hz：209 示范 610,022 帧，140 DAgger 626,481 帧。只读原始数据，独立 experience 版本保存 reward、MC `return_target`、待推理的 predicted_value/raw_advantage/condition/indicator_source 和原始 local01 标签。`return_target=G_t=sum(reward[t:episode_end])`，gamma=1，不 bootstrap，不使用 BCE。清洗时间断点和接管开始/结束不终止轨迹。最后成功帧 reward=0；其余每帧 -1，393 次接管分别在 human_start 之前最后一个保留策略帧额外 -150，统一除以 9672。`execute_steps=15` 仅记录部署元数据，模型动作块50步。

N=50 仅用于 `A=sum(reward[t:t+50])+V(t+50)-V(t)`；到真实终点取剩余 reward，终点之外 Value 为0，不跨 episode。experience 中 `td_*` 是这项 Advantage 窗口的可校验索引，不是 Value 的训练目标。发布条件不会覆盖 MC return_target。

条件优先级：stage_filled帧始终无条件；其余示范=1、人工=1、已有 Local 2s 负窗口中 Retry/Roll 策略帧=0；其余 is_policy & action_valid 的 DAgger 帧按 A 排序，前30%为1（ceil，UID/帧打破并列）。剩余帧 condition=null、indicator_source=unconditioned，始终只保留阶段指令。`early_pre_window` 默认为 advantage，备选 unconditioned 仅排除已有 Early 2s 窗口策略帧；也可在 publish 时传 `--early-pre-window unconditioned` 写入全新条件版本，复用同一缓存/MC Value，无需重新提取特征。local01 Unknown 保留原值，既不作负例，也不屏蔽动作监督。

标准 LeRobotDataset 读取14个示范包及 Local RECAP；调用已有 canonical_vectors 具名映射，按全部保留帧均匀 epoch_shuffle，不按来源加权。动作权重只取 full 的 source_recap.action_mask × max_horizon（并与真实episode尾部有效位相交），不取 local known、不因缺条件清零、不乘置信度。包括无条件帧在内，合法动作照常监督。

历史d1bc748的未映射输入中，示范与 DAgger prompt 集合不相同：共同项只有 harvest 阶段指令；示范另有 pickup/adjust/return 三条阶段指令，DAgger另有整任务目标指令。训练侧保留原文，不将整任务目标伪装成粗阶段标注；详细字符串见 audit 的 report.json。本轮已按recorded_stage修正，最新派生输入必须通过集合完全相同的断言，不再保留该差异作为训练入口。

## 冻结特征与策略

π⁰ 固定为 v2.json 指定的 in_hand204_b_crop full-FT 15000。直接调用原训练模块的 data factory，复用 DeltaActions（双臂 delta，手部 absolute）、四视图 crop 输入、224 resize、状态token化与 checkpoint 自带58维 quantile norm。只增加具名相机别名及 canonical58 标记，不另写映射或 crop 算法。已有 interaction 视频直接输入，不重新生成ROI；availability 使用显式字段或既有 BC 的导出视频可用约定（原checkpoint数据准备器 prepare_tomato_in_hand.py 也对导出crop逐帧写入 available=true），独立于定位质量。原checkpoint的离线ROI使用未来标注，不能据此宣称在线crop已验证。

每折Value均为同一个2048+58→256→1标量Head结构。新缓存需要覆盖全部349条，用原阶段指令且不带 Advantage，保存输入manifest、checkpoint参数和norm哈希。旧626,481帧缓存路径已失效，受限目录搜索未找到；旧模型/归一化身份也不适用于本次π⁰，不能伪造复用。

旧10轮/单一80:20划分及37,330步计划已归档在 `v2_report.json`，仅用于复核d1bc748，不再执行；当前读取上述五折内验证早停配置。

策略用 `PI05_RECAP_EXPERIENCE=<conditions_ready目录>` 和 `policy_v2.build_config()` 进入既有 `scripts.run_training` 入口；准备阶段不执行。batch32、FSDP8、20000步；VLM/action expert 均LoRA（attention+FFN，rank分别16/32），仅适配器参与优化，其余基础参数全部冻结。51个基础叶必须完整匹配、逐项校验；新增LoRA A为确定性余弦基、B为0，初始增量为0，禁止随机补基础权重。阶段指令在前，后接 `Advantage: positive.` / `Advantage: negative.`；30%训练条件丢弃选择阶段-only token，不删阶段、不改动作权重。推理默认positive，无CFG；传入None明确表示无条件。

## 准备、检查与后续顺序

> 2026-12-14 清理：v2 已被 v3 取代，下面第2、3步的 `recap_v2_audit`、`recap_v2_cpu_smoke` 已删除，需要时从 793800e 取回。

1. `python -m scripts.recap_v2 prepare --config training_configs/experiments/tomato_sharpa/recap/v2.json --output <全新experience目录>`：纯CPU生成MC目标及Advantage窗口索引，Value/条件保持null。
2. `python -m scripts.recap_v2_audit --demo-manifest <冻结清单> --local-root <Local2s> --experience <experience目录> --output <全新audit目录>`：输出report.json与140条逐条dagger_masks.csv。
3. `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m scripts.recap_v2_cpu_smoke --inputs <experience> --output <新smoke目录> --check-weights`：真实LeRobot/预处理与CPU权重检查；Head smoke使用明确标记的零前缀，不是实际VLA特征或正式Value训练。
4. 资源报告获准后，才运行 `recap_v2 extract --inputs ... --output ... --gpu-approved`，随后 `JAX_PLATFORMS=cpu recap_v2 fit --device cpu --inputs ... --cache ... --output ...`（本地CPU可训练Head；若用GPU则指定 `--device gpu --gpu-approved`）。此轮不执行。GPU验证命令锁定当前29主机且只允许一张已确认空闲卡；主机身份变化需重新核查。缓存占10,416,301,272字节（10.42GB），五折共享该矩阵，含索引/临时文件及各折Head检查点建议预留25GB；提取暂估32–40GB显存、batch8–16，单卡时间待实测。先前8卡3–6小时估算未经基准，不构成当前执行授权。
5. `recap_v2 analyze --inputs <输入experience> --predictions <fit输出predictions.parquet> --output <新诊断目录>`：每折及合并OOF、全局及接管附近的MAE/RMSE和同episode成对残差 `[(V[t+50]-V[t])-(G[t+50]-G[t])]` 的标准差。与50/9672=0.00516956、150/9672=0.01550869比较，报告比值。建议成对残差std小于0.00517后再相信细粒度50帧优势；只小于0.01551最多支持接管成本尺度，不能据此宣称细粒度排序可靠。上述为验收参考，不是本轮测得性能。
6. `publish --inputs ... --values <带MC训练证明的predictions.parquet> --output <全新conditions_ready目录>`，再执行 `analyze --inputs <conditions_ready> --output <新分析目录>`：全体及分来源正/无条件比例、demo/DAgger A分布、Retry/Roll原始A正负、Early前A曲线、V/ΔV曲线与同episode同阶段正常窗口。匹配不到的事件单独计数，不跨阶段伪造对照。这些都是后续离线诊断，不是对比或消融实验。
7. 策略获准训练完成后 `probe --inputs <conditions_ready> --policy-params <策略params> --indices ... --output <新目录> --gpu-approved`：同观测同噪声positive/negative各输出50×58完整动作块，记录物理目标动作差异；本轮只提供脚本。

原始MCAP审计另需 `mcap`、`lz4`、`zstandard`；可安装在独立审计环境或临时依赖目录，不改清洗仓库及公共训练环境。

`recap_prediction_audit.py`独立只读扫描MCAP的JSON/String topics与events.jsonl，按human_start前最近prediction_installed统计完整50×58动作块；逐事件结果不用于重新标注或训练。没有事件和有事件但缺完整块分开报告，executed frame action不能当作未执行完整动作块。

## 历史 v1（保留兼容，不作为本轮入口）


本实验统一使用新版2秒 Local RECAP 标准 LeRobot v2.1 数据。训练分支为 `franka-sharpa-recap`；现有整体局部反馈直接监督一个标量 Value Head。数据、视频、既有VLA权重与原特征缓存均只读，训练产物另存。

## 新版2秒整体标签

正式入口：`/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/RECAP/local/2.0s/v1-20261209`，manifest SHA256 为 `d862b0c8b00f3c669225b02612f556ed5f9a4b56c54b14911ed0e198949b1e95`。140条录制、626,481帧、30Hz。

`data/chunk-000/episode_*.parquet` 已存储 `quality_label`、`quality_known`、`quality_conflict`。训练准备直接消费这些整体字段，不从底层部位数组重新归并；按 `meta/episodes.jsonl` 的 `source_episode_uid` 和 `source_frame_index` 对齐。0为有效接管前2秒窗口的策略负反馈，1为有效人工纠偏正反馈。0有19,962帧、1有130,210帧，有效共150,172帧；Unknown为476,309帧，冲突0。发布文件中Unknown为NaN、known=false；派生Arrow文件可使用null，质量损失权重始终为0。保留原始窗口、动作掩码、权重和Horizon，不重新标注。

## 复用全量特征缓存

原626,481帧缓存不含标签，继续只读复用。`scripts.recap bind-features` 生成独立的元数据视图，核对新发布manifest、缓存完成证明、全部UID/帧顺序、源状态/时间戳/任务指令/图像掩码、视频映射及内容哈希。视图只引用原内存映射数组，不复制或修改5.28GB特征。`binding.json` 同时记录原缓存与新数据的真实指纹，Head/评分使用该视图，不能将旧缓存manifest改成新值来绕过校验。

## 单标量模型及训练顺序

输入使用当前帧多路RGB、已归一化的58维状态、现有英文任务指令。冻结已加载π0.5的视觉语言前缀编码，按有效token池化后拼接状态，接一个256维MLP和一个标量输出。编码函数是`openpi.models.recap_value.encode_observation`，输入复用既有VLA图像、状态和prompt变换。动作、接管ID、控制归属、0/1标签、未来帧和结果不进入特征。

**第一阶段：行为质量。** 直接以现有0/1做BCE监督，只训练单标量Head。每个有效帧只形成一条监督记录；正类权重按训练集负/正数量计算，避免正类数量占优。`sigmoid(logit)`导出为`quality_score`，表示本弱反馈目标下的行为质量评分。它没有经过成功概率校准。按录制UID哈希约80/20固定划分训练/验证，同一录制的所有帧保持同一集合。

**第二阶段：反馈回报Value。** 使用同一Head结构，保留第一阶段隐藏特征，将标量输出层归零并重置Adam，再用分段内n-step TD目标做Huber回归。导出`expected_return`，此时输出才具有累计回报的Value含义。阶段切换后单独保存checkpoint和目标版本。没有并行的部位Head，也没有把0/1分类输出直接代入Bellman公式。

`scripts.recap extract-features` 已接通实际 Orbax 权重、V1 图像/状态引用、相机映射、归一化、严格分词及冻结视觉语言编码。模型结构必须与完整权重一致，LoRA 权重不能被丢弃或随机补齐。缓存绑定 UID/帧号、V1 manifest、全部骨干权重、tokenizer、预处理及统计 SHA；策略条件不进入 Value 特征。

默认提取全部 V1 帧；显式 `--selection` 只提取 UID/帧号清单，并标记为 `diagnostic-subset`。v2 缓存使用 `features.npy` 内存映射文件，按批写入、默认每32批同步文件与进度，记录逐批 chunk 哈希；`--resume` 验证已同步的块后继续。视频按同 UID 批量解码，保持原逐帧 nearest-PTS 规则及像素。同目录排他锁禁止并发写入。只有最终 `_SUCCESS` 校验通过的缓存可进入 Head 训练。源文件只读；`--source-map` 可把原路径映射到内容哈希一致的本机只读副本，不改写 V1 中的原始引用。

### 多卡全量缓存与合并验收

`scripts.recap_full_cache prepare` 按完整 UID 平衡各卡帧数；每个 UID 只属于一个分片，所有帧均参与，包含没有局部反馈的帧。分片仍使用明确的子集标记。`merge` 校验每个分片的完成证明、模型/统计/预处理身份、UID/帧覆盖和源文件完整性，再按 V1 原帧序写入 `scope=full-v1` 的全量缓存。合并结果复用现有 Head 缓存读取接口。

```bash
bash scripts/python.sh -m scripts.recap_full_cache prepare \
  --v1 "$V1" --work /path/to/new/cache-job --shards 8
# 各 GPU 分别读取 cache-job/shard-XX-selection.json，运行 extract-features。
# 所有分片均完成后：
bash scripts/python.sh -m scripts.recap_full_cache merge \
  --v1 "$V1" --work /path/to/cache-job --output /path/to/full-features --params "$VLA_PARAMS"
bash scripts/python.sh -m scripts.recap_full_cache verify \
  --v1 "$V1" --output /path/to/full-features
```

默认强制核对626,481帧。`integrity-report.json` 记录完整覆盖、有限值、文件 SHA 和只读来源检查。若原索引目录由外部操作移走，可以在独立输入树使用所有文件哈希与冻结 V1 完全一致的已有索引副本，保持其原始 full 来源引用；不向原目录写回、重标注或重新封包。

训练器读取 v2 缓存或其新版关联视图时保留内存映射，核对缓存与反馈身份，保存 Head、优化器、采样 RNG/step、实际英文 prompt、实验名、归一化指纹及本地/W&B offline 日志。

## Reward → Return → Value → Advantage

`v1.json`明确当前实验的奖励方案：

```text
local_t = +1  (quality_known 且 label=1)
          -1  (quality_known 且 label=0)
           0  (没有观测到局部反馈事件)
r_t = (feedback_per_second * local_t - time_cost_per_second) / fps
      + confirmed_success_t * success_bonus
      - confirmed_failure_t * failure_penalty
```

默认`fps=30`、反馈强度1/秒、过程时间成本0、成功奖励0、失败惩罚1。Unknown的局部贡献为0只表达稀疏反馈缺席，不能据此生成“行为质量为中性/负类”的标签。当前140条均经人工审核成功，因此本轮没有失败终点奖励。局部弱反馈是我们的任务奖励定义，目标是优先改善接管前后行为。

折扣按秒定义`discount_per_second=0.95`，每步`gamma=0.95**(1/30)`。MC审计回报仍为`G_t=r_t+gamma*G_(t+1)`；只有能沿有效路径抵达已确认终点时才有值。正式Value训练改用下述n-step TD，不要求整段到达录制末尾。Reward、TD目标和Value使用相同单位；缺失转移继续屏蔽。

终点由配置选择：`reviewed-success-last-retained`将已复核成功录制的最后保留帧作为**训练侧近似Episode末端**，不把它解释为精确物理成功时刻，不改V1 nullable终点字段。`published`只使用V1已有明确terminal且非truncated的末端。当前配方使用前者，训练文件完整保留该选择。未知结果不补成失败。

当前配方 `target_mode=nstep_td`、`gap_mode=cut`。原 `return_target/return_valid` 保留为MC审计列，不再作为唯一回归监督。新v2目标文件额外存储：

| 字段 | 语义 |
| --- | --- |
| `td_reward_return` | 起点至bootstrap状态之前，已观测奖励的折扣和R；尚不是完整Return标签 |
| `td_bootstrap_index` | 同UID、同连续有效段内的后继状态全局行号；真实终点用-1 |
| `td_bootstrap_discount` | gamma的实际步数次幂；真实终点为0 |
| `td_horizon` | 实际使用的奖励步数，1～50 |
| `td_valid` | 是否存在上述有效目标；孤立非终点／缺失转移边界为false |

训练目标为 `y_t = R_t + discount_t * stop_gradient(V_snapshot[bootstrap_index])`；真实终点仅取R。到达时钟断口、F04等排除区间或未知末端时，停止在断口前最后已观测且有效的状态，bootstrap该状态，不消费其缺少后继转移的奖励；不跨断口、不跳过排除状态、不把截断伪装成终点。单独一个非终点状态没有可用转移，仍无TD目标。Unknown反馈只贡献“未观测到局部反馈事件”的0奖励，质量标签仍为Unknown，不变为负类。

始终只有一个可训练标量Head。每100个优化步读取同一Head的全量预测，保存为脱离梯度的固定数值向量，随后100步复用；不增加目标网络或部位Head。Value初始输出为0只是估计初始化，不能当作真实终点标签；分类logit不进入Bellman目标。bootstrap和起点保持同UID，训练UID的目标不依赖验证UID奖励。

Advantage复用同一TD计划，`A_t=R_t+discount_t*V(bootstrap)-V(t)`。实际horizon最多50步（30Hz下约1.67秒），临近断口允许缩短到已观测有效状态；输出 `advantage_valid` 和整体 `improvement_condition=(A>0)`。导出端要求匹配的TD训练checkpoint及目标指纹；质量分类checkpoint和旧目标产物不能替代它。

截断保留bootstrap、真实终止不bootstrap的原则参考[Gymnasium官方说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。这里额外针对离线缺失转移回退到最后已观测有效状态；不声称原RECAP论文的MC实现与此改造完全相同。

正式策略训练使用 `LocalRecapDataConfig` → 标准 `LeRobotDataset` → 原生 `data_loader/scripts.train` JAX/FSDP 路径。旧 `RecapPolicyDataset` 仅保留历史诊断兼容，不再由正式配置选择。按UID/源帧关联模型导出的Advantage，必须完整覆盖发布版本且条件等于Advantage的符号。无效Advantage保持无条件并将动作损失权重置0；不以quality_label替代策略条件。Advantage身份进入可复现采样记录。整帧条件进入任务文本：`Behavior quality: positive. <task>` 或 `Behavior quality: negative. <task>`；训练与推理共用同一拼接及分词函数，超过 token 预算明确报错。推理 API `conditioned_actions` 默认使用正条件，返回规范58维目标，不发送机器人指令。

动作监督直接沿用 full 包现有的 `recap.action_mask/action_weight/max_horizon`，兼容旧 `dagger.*` 命名；同一全局条件不会制造缺失的动作真值。动作窗口在物理末尾、源时钟断口、既有阶段/接管边界及维度无效区间停止。负条件仍使用正常的非负流匹配损失。Unknown 不补成负条件。人工纠偏标签和模型 Advantage 分别留存。

正式策略配置 `training_configs.experiments.tomato_sharpa.recap.policy` 只接受已绑定 V1 的模型 Advantage 产物。带 `diagnostic_only=true` 的Advantage只供显式离线检查，正式配置/transform/preflight均拒绝。原 BC 默认训练入口保持原行为。

[RECAP原论文](https://arxiv.org/html/2511.14759v1#S4)提供价值估计、n-step advantage与优势条件策略的框架。本实验采用局部接管反馈奖励和单标量Head；论文的任务时间奖励与201档分布价值属于其具体实现。当前代码和产物应按本实验目标命名，不声称复现论文全部配置。

## 明确执行各阶段

当前正式目标覆盖已修复并由全量核对确认。以下是显式阶段接口；质量／Value训练效果验收和正式策略容量检查仍未完成，不构成自动训练队列。

下列命令只在显式执行时运行各自阶段。数据检查不会开训；所有输出路径均应位于训练缓存/实验目录。

```bash
V1=/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/RECAP/local/2.0s/v1-20261209
RECIPE=training_configs/experiments/tomato_sharpa/recap/v1.json
bash scripts/python.sh -m scripts.recap audit --v1 "$V1"
bash scripts/python.sh -m scripts.recap prepare --v1 "$V1" --output .cache/recap/feedback-v1

# 已有缓存保持只读；生成经过核验的新版数据关联视图。
ORIGINAL_FEATURES=/mnt/data/users/mengxiang/workspace/recap-feature-cache-v1-20261209/features-full-v1
bash scripts/python.sh -m scripts.recap bind-features --v1 "$V1" \
  --features "$ORIGINAL_FEATURES" --output .cache/recap/features-2s-bound
# 下列train命令是显式开训入口；准备和离线检查不自动执行它们。
bash scripts/python.sh -m scripts.recap train-quality \
  --features .cache/recap/features-2s-bound --feedback .cache/recap/feedback-v1 \
  --output checkpoints/recap/quality-v1

bash scripts/python.sh -m scripts.recap targets --v1 "$V1" \
  --feedback .cache/recap/feedback-v1 --recipe "$RECIPE" --output .cache/recap/targets-td-v2
bash scripts/python.sh -m scripts.recap train-value \
  --features .cache/recap/features-2s-bound --feedback .cache/recap/feedback-v1 \
  --targets .cache/recap/targets-td-v2 --initialize-head checkpoints/recap/quality-v1 \
  --output checkpoints/recap/value-v1
bash scripts/python.sh -m scripts.recap score --features .cache/recap/features-2s-bound \
  --checkpoint checkpoints/recap/value-v1 --output .cache/recap/value-v1.parquet
bash scripts/python.sh -m scripts.recap advantage --targets .cache/recap/targets-td-v2 \
  --predictions .cache/recap/value-v1.parquet --output .cache/recap/advantage-v1
```

## 策略 release 与只检查入口

`PI05_RECAP_POLICY_RELEASE` 指向训练侧新建的 JSON，schema 为 `recap-policy-release-v1`，必须明确包含：

- `dataset_root`（新版2秒标准LeRobot根目录）、`advantage_root`、`advantage_metadata_sha256`；
- `params`（Orbax params目录）、`params_sha256`（`checkpoint_identity` 计算的完整权重指纹）；
- `model_spec`、`model_spec_sha256`、`norm_file`、`norm_sha256`；
- `experiment`、`batch_size`、`fsdp_devices`、`num_train_steps`。

发布 JSON 绑定的模型/统计/Advantage 变化时直接拒绝；权重加载再次严格核对完整叶子集合、形状和 LoRA。checkpoint 保存正条件协议及原统计文件。只检查命令不会开训：

```bash
PI05_RECAP_POLICY_RELEASE=/path/to/new/policy-release.json \
  bash scripts/python.sh -m scripts.run_training \
  training_configs.experiments.tomato_sharpa.recap.policy --check --wandb-mode offline
```

当前原生入口使用 `epoch_shuffle` 和 `num_workers=0`，继承现有 checkpoint/optimizer/采样位置恢复与 FSDP。正式训练仍需用户另行启动。

## 历史V1诊断兼容入口

```bash
bash scripts/python.sh -m scripts.recap_simulation --v1 "$V1" \
  --features /path/to/diagnostic-subset-cache --params "$VLA_PARAMS" \
  --model-spec "$MODEL_SPEC" --norm-file "$NORM_FILE" --output .cache/recap/new-simulation
```

仿真显式限制为 2～64 个真实帧：验证实际 VLA 编码与缓存直接重算一致、单标量 Head 的8步独立诊断更新及保存恢复、同噪声下正/负条件实际进入 VLA 并输出有限50×58动作、真实既有动作掩码下的非零前向损失。正式策略权重的优化器更新次数为0；原数据与预训练权重均复核不变。该流程不启动完整 Value/策略训练，不连接机器人。

先前本机 RTX 5090 离线仿真使用16帧 V1 真实样本及本机已有 canonical58 LoRA checkpoint（tier_a_b1_20hz/20000），其自有统计与结构均绑定指纹。这个历史权重也用于下述全量特征提取，并非已经训练出的 RECAP 模型。完整缓存功能、原生策略数据/优化器路径和条件推理已有针对性验收；训练效果、GPU正式训练容量、物理闭环及任务成功率尚未验证。

仿真的 `report.json`、诊断 Head 和动作数组保存在独立 `.cache/recap/` 下，不进入 Git。Head 的正式训练入口保存优化器和采样状态，仍拒绝覆盖已有实验；Head CLI 续训尚未开放。


## V1 全量特征缓存验收

2026-12-09 在29服务器独立冻结执行快照中完成8卡提取及合并。缓存目录为 `/mnt/data/users/mengxiang/workspace/recap-feature-cache-v1-20261209/features-full-v1`，覆盖140条录制全部626,481帧，`float32[626481, 2106]`（2048维冻结视觉语言特征＋58维归一化实测状态）。`scope=full-v1`，UID/帧顺序与冻结V1完全一致，缺失0、重复0、全部有限。`features.npy` SHA256 为 `1796caf5ba01ed1da603b1fc85c7a9b2e713a8100c5e583914e5bfab6d827f67`。

每个分片首尾批次共369帧重新读取真实图像/状态并编码，16批结果与合并缓存逐值完全一致，最大绝对误差0。模型完整权重指纹为 `e6b88370fb07f767d5141428d40d2440120c66862631c5f07644971644e50a43`，归一化指纹为 `fa0683198f0b9aae888454fbddf80fdf0f1b3b2f44ed36f516e139323dd8304d`；权重保持不变。

原发布索引路径在任务期间被外部移走，实际提取使用独立只读输入树 `/mnt/data/users/mengxiang/workspace/recap-frozen-inputs-20261209/local01/v1-20261208`。其17个索引文件与原冻结副本逐字节一致，manifest仍为 `ea27442d5fd0bc17ec25e96cc452a2c940f369d118abb8abee2b2d68dae65359`，原full引用未改写。前后核验1,241个原full源文件内容不变；全部1,258个提取输入的内容及修改属性核验通过（读取时间不参与比较）。未向原数据目录写回或恢复文件。

机器可读验收记录包括缓存内 `integrity-report.json`，同级工作根目录的 `source-integrity-after.json`、`direct-sample-verification.json` 和 `completion-report.json`；本机核对副本位于 `.cache/recap/full-v1-20261209/`，不提交数据、权重或缓存。全部帧均缓存，包括Unknown；特征不读取反馈0/1，因此后续训练侧“接管前2秒标为0”的派生标签可复用这份缓存，Unknown仍不作负样本。保持一个整体标量Value Head。本次仅完成特征提取与验收，未启动正式训练。


## 标准入口的有限离线验收

`scripts.recap_standard_check` 显式读取已准备的新版反馈/Return和缓存关联视图。单一诊断Head只执行4步质量BCE＋4步Return回归，再导出诊断Value/Advantage；不会调用正式训练入口，策略优化器更新数为0。使用标准LeRobot真实帧重编码32帧，与既有缓存逐值比较，检查原生Batch的整体标量监督和真实条件策略前向。所有诊断产物标记 `diagnostic_only`，禁止用于正式策略发布。

```bash
bash scripts/python.sh -m scripts.recap_standard_check --dataset-root "$V1" \
  --features /path/to/features-2s-bound --feedback /path/to/feedback-2s \
  --targets /path/to/targets-2s --params "$VLA_PARAMS" \
  --model-spec "$MODEL_SPEC" --norm-file "$NORM_FILE" --output /path/to/new-offline-check
```

2026-12-09 初版MC链路的历史工程验收（其targets不再用于正式Value训练）：缓存关联覆盖626,481帧；整体监督150,172帧（0为19,962、1为130,210），有效MC Return为51,300帧。独立目录 `/mnt/data/users/mengxiang/workspace/recap-standard-v2-20261209` 保存 `features-bound`、`feedback`、`targets`；这些是正式训练前的只读输入关联/训练侧派生产物。`offline-check-final/report.json` 记录标准LeRobot的32帧重编码最大误差0、原生4项Batch及 `(2,)` 整体监督、单一诊断Head的8步更新和有限条件策略前向损失（1.1757878）。诊断Advantage的525,383个有效值只验证链路，不代表正式训练结果，也不得作为正式策略发布输入。策略优化器更新数0，未启动正式训练。


## 正式训练配置与晋级标准（未启动）

版本化配置为 `formal_2s.json`，配套 `policy.release.example.json` 保持未放行状态。`scripts.recap_formal` 只读检查配置/输入或评估已训练Head，从不调用训练。策略配置明确读取release中的学习率计划、AdamW、随机种子和检查点参数，不隐式沿用其他实验超参数。

| 阶段 | 首轮参数 | 当前状态及晋级要求 |
| --- | --- | --- |
| 整体质量Head | 2106→256→1，Adam，lr=1e-4，batch256，2000步，seed0 | 服务器输入通过；本地输入待准备。验证集balanced accuracy≥0.60、两类recall均≥0.50、balanced BCE<ln2 |
| 同一Head回报Value | 质量隐藏特征初始化，输出层归零，重置Adam，lr=1e-4，batch256，1000步，bootstrap预测每100步刷新 | TD目标已准备；验证集全部／负反馈／正反馈三组TD残差MAE分别低于零Value基线；MC锚点审计MAE/RMSE分别低于训练集median/mean常数基线 |
| 全量Value预测／Advantage | 626481帧评分；既有奖励/折扣/50步Advantage定义暂不自动改变 | 只使用已验收的正式Return Head，禁止诊断产物；UID/帧完整，动作监督起点需同时存在正负条件，无效条件动作损失为0 |
| 策略LoRA训练 | 沿用既有canonical58 π0.5 LoRA；8卡、总batch32、20000步；lr1e-5→1e-6，warmup1000，cosine20000；AdamW β=.9/.95、eps1e-8、weight_decay1e-10、clip1；模型seed0/数据seed1/增强seed2 | 只读正式LeRobot＋模型Advantage；需先通过原生多卡反向/优化器容量检查。保存间隔1000，keep_period1000，遵循原训练器目录编号，最终TrainState.step=20000；未实测容量，不自动占卡开训 |
| 策略结果验收 | 正负条件token不同；输出动作、掩码损失、梯度及参数有限；检查点及采样状态完整 | 全140条参加首轮策略训练，因此Head验证集不是独立策略测试集。离线指标不代表机器人闭环成功率，机器人评测单独授权 |

Head按UID固定划分114条训练、26条验证：质量训练116823帧（负16017／正100806），验证33349帧（负3945／正29404）；TD训练起点486962、验证120790；MC审计仍为训练42033、验证9267。质量正类权重只按训练集16017/100806计算，不看验证集分布。当前Head训练器只保存阶段末checkpoint、optimizer和采样状态；CLI尚不支持续训或自动挑选最佳检查点。阶段末未过门槛时停止晋级，保留结果并使用新实验名复查。

**Return覆盖修复已验证：** 原MC列51300帧、仅1043非零及无负反馈的问题作为审计保留。新版TD有607752个有效训练起点，覆盖负反馈19939/19962（99.88%）、正反馈129986/130210（99.83%），非零已观测奖励和169759帧、来自118条录制。余下23帧负反馈、224帧正反馈没有可用后继转移，明确屏蔽；未用跨断口或伪终点补齐。派生目标在 `/mnt/data/users/mengxiang/workspace/recap-td-v2-20261209/targets`，旧目标目录保留不覆盖。字段`td_valid`表示可构造TD目标，不代表已观测完整MC回报或模型训练已经成功。正式配置绑定新目标SHA，拒绝混用旧目标。

```bash
# 本地可检查配置；该入口从不启动训练。
bash scripts/python.sh -m scripts.recap_formal
# 在已具备输入访问条件的机器上核验全部输入及划分：
bash scripts/python.sh -m scripts.recap_formal --check-inputs
# 未来质量Head完成并由scripts.recap score导出全量分数后：
bash scripts/python.sh -m scripts.recap_formal --assess quality \
  --checkpoint /path/to/formal-quality --predictions /path/to/formal-quality-scores.parquet
# Value完成后用 --assess value 检查三组TD残差与MC审计基线；未通过时不得晋级。
```

本机RTX5090（约32GB显存）、约60GiB内存足够训练539649参数的整体Head。Head仅需约5.28GB特征矩阵、UID/帧号、已校验的反馈/Return及绑定证据，不需重新加载VLA或解码视频。当前绑定视图仍引用服务器发布数据，直接复制矩阵尚不能满足本地校验：本地正式执行前还需准备可离线校验的输入包，或提供只读远程访问。本机已有可用环境 `/home/user/sharpa-pi05/.venv/bin/python`，运行时需将当前仓库及src/openpi-client加入PYTHONPATH；本仓库`.venv`启动器尚未配置。本轮没有搬运全量缓存，也没有启动质量、Value或策略正式训练。TD修复仅执行了单一诊断Head的8步有限更新，诊断产物由正式入口拒绝。


2026-12-09 TD修复验收：`/mnt/data/users/mengxiang/workspace/recap-td-v2-20261209/offline-check/report.json` 记录607752个有效TD起点、冻结bootstrap刷新、单一诊断Head的8步更新及标准LeRobot重编码32帧与缓存逐值一致。条件策略前向损失1.1761495，策略优化器更新数0。旧MC数据和指标作为审计保留，原始发布数据、VLA权重和原特征缓存均未修改。诊断产物带diagnostic_only，不能用于正式策略发布；训练效果仍由未来正式验收决定。
