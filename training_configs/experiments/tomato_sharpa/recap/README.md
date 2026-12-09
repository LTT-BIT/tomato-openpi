# Franka–Sharpa RECAP：整体行为质量与反馈回报

本实验读取冻结的 `local01/v1-20261208`，处理代码基准 `31f5bee`。训练分支为 `franka-sharpa-recap`。现有接管前后局部反馈直接监督整体行为质量；模型始终只有一个标量输出，不按身体部位设置评价头。V1、full、RECAP、视频和来源评价均只读，训练适配产物另存。

## V1 实际标签

28 服务器入口：

```text
/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/local01/v1-20261208
```

该版 manifest SHA256 为 `ea27442d5fd0bc17ec25e96cc452a2c940f369d118abb8abee2b2d68dae65359`。

| 文件 | 字段 | 含义 |
| --- | --- | --- |
| `samples/local01_labels.parquet` | `episode_uid`、`source_frame_index`、`source_timestamp` | 全部626,481帧的录制身份、帧号和源时钟 |
| 同上 | `local01_condition`、`local01_known` | 原底层数组；0=接管前策略行为负候选，1=人工纠偏正候选；Unknown=null且known=false |
| `samples/local01_candidates.parquet` | `local01_condition`、`local01_known`、`label_source`、`label_quality` | 展开的有效候选；标签来源为`policy_prewindow_observed_takeover_part`或`observed_human_existing_bc_mask`；语义为行为弱反馈 |
| `value/episode_value_index.parquet` | `observation_reference`、`state_reference`、`task_prompt`、`coarse_stage` | 对齐的图像、状态和语言引用 |
| 同上 | `scalar_reward`、`return_target` | V1尚未赋值；训练侧单独计算 |

标签已经生成，直接使用。按 `(episode_uid, source_frame_index)` 归并后，0有**9,928帧**，1有**130,210帧**，有效共**140,138帧**；Unknown有**486,343帧**，0/1冲突为0。候选文件的280,694行包含重复帧标签，不能当作280,694个独立整体行为样本。

归并规则只有一条：同帧已知标签一致时取该0/1，重复标签不增加权重；全Unknown时不产生质量目标；冲突时屏蔽该帧。训练侧字段为`quality_label`、`quality_known`、`quality_conflict`。不重做接管窗口、不重新标注、不分别统计部位。Unknown保留null且质量损失权重为0，绝不填成负类0。

## 单标量模型及训练顺序

输入使用当前帧多路RGB、已归一化的58维状态、现有英文任务指令。冻结已加载π0.5的视觉语言前缀编码，按有效token池化后拼接状态，接一个256维MLP和一个标量输出。编码函数是`openpi.models.recap_value.encode_observation`，输入复用既有VLA图像、状态和prompt变换。动作、接管ID、控制归属、0/1标签、未来帧和结果不进入特征。

**第一阶段：行为质量。** 直接以现有0/1做BCE监督，只训练单标量Head。每个有效帧只形成一条监督记录；正类权重按训练集负/正数量计算，避免正类数量占优。`sigmoid(logit)`导出为`quality_score`，表示本弱反馈目标下的行为质量评分。它没有经过成功概率校准。按录制UID哈希约80/20固定划分训练/验证，同一录制的所有帧保持同一集合。

**第二阶段：反馈回报Value。** 使用同一Head结构，以第一阶段参数初始化，再用Return目标做Huber回归。导出`expected_return`，此时输出才具有累计回报的Value含义。阶段切换后单独保存checkpoint和目标版本。没有并行的部位Head，也没有把0/1分类输出直接代入Bellman公式。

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

训练器读取 v2 缓存时保留内存映射，核对缓存与反馈身份，保存 Head、优化器、采样 RNG/step、实际英文 prompt、实验名、归一化指纹及本地/W&B offline 日志。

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

折扣按秒定义`discount_per_second=0.95`，每步`gamma=0.95**(1/30)`。回报为`G_t=r_t+gamma*G_(t+1)`。Reward、Return和Value始终使用相同单位。正常奖励值0和无效目标null分开保存。

终点由配置选择：`reviewed-success-last-retained`将已复核成功录制的最后保留帧作为**训练侧近似Episode末端**，不把它解释为精确物理成功时刻，不改V1 nullable终点字段。`published`只使用V1已有明确terminal且非truncated的末端。当前配方使用前者，训练文件完整保留该选择。未知结果不补成失败。

默认`gap_mode=cut`：源时钟断口、既有RECAP `value_mask=false`（含F04）和未知末端切断回报目标；无法到达有效终点的MC目标为null，不用零填充。`compressed`是显式备选，按清洗后时钟连接同UID保留行，训练元数据记录该压缩时间口径。普通存储切片和接管事件不自动构成任务终止。质量分类阶段不依赖这些Return目标。

用第二阶段的真实Value预测计算：

```text
A_t = sum(k=0..n-1, gamma**k * r_(t+k)) + gamma**n * V_(t+n) - V_t
```

默认50步，在30Hz下约1.67秒。遇真实终点时去掉后继Value；遇断口、F04、未知尾部或不完整窗口则按有效性屏蔽，不跨UID bootstrap。输出`advantage`、`advantage_valid`、`improvement_condition=(advantage>0)`；分类阶段checkpoint不能生成Advantage。

策略训练已通过 `RecapPolicyDataset` 接入现有 `data_loader`、`scripts.train` 原生 JAX/FSDP 优化器及可复现采样路径。整帧条件进入任务文本：`Behavior quality: positive. <task>` 或 `Behavior quality: negative. <task>`；训练与推理共用同一拼接及分词函数，超过 token 预算明确报错。推理 API `conditioned_actions` 默认使用正条件，返回规范58维目标，不发送机器人指令。

动作监督直接沿用 full 包现有的 `recap.action_mask/action_weight/max_horizon`，兼容旧 `dagger.*` 命名；同一全局条件不会制造缺失的动作真值。动作窗口在物理末尾、源时钟断口、既有阶段/接管边界及维度无效区间停止。负条件仍使用正常的非负流匹配损失。Unknown 不补成负条件。人工纠偏标签和模型 Advantage 分别留存。

正式策略配置 `training_configs.experiments.tomato_sharpa.recap.policy` 只接受已绑定 V1 的模型 Advantage 产物。`local-feedback` 入口只供离线诊断，正式 preflight 会拒绝。原 BC 默认训练入口保持原行为。

[RECAP原论文](https://arxiv.org/html/2511.14759v1#S4)提供价值估计、n-step advantage与优势条件策略的框架。本实验采用局部接管反馈奖励和单标量Head；论文的任务时间奖励与201档分布价值属于其具体实现。当前代码和产物应按本实验目标命名，不声称复现论文全部配置。

## 明确执行各阶段

下列命令只在显式执行时运行各自阶段。数据检查不会开训；所有输出路径均应位于训练缓存/实验目录。

```bash
V1=/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/local01/v1-20261208
RECIPE=training_configs/experiments/tomato_sharpa/recap/v1.json
bash scripts/python.sh -m scripts.recap audit --v1 "$V1"
bash scripts/python.sh -m scripts.recap prepare --v1 "$V1" --output .cache/recap/feedback-v1

# VLA_PARAMS、NORM_FILE 指向实际匹配权重的只读资产；LoRA须使用匹配模型结构。
MODEL_SPEC=training_configs/experiments/tomato_sharpa/recap/model.example.json
bash scripts/python.sh -m scripts.recap extract-features --v1 "$V1" \
  --params "$VLA_PARAMS" --model-spec "$MODEL_SPEC" --norm-file "$NORM_FILE" \
  --output .cache/recap/features-v2 --extraction-batch-size 2
# 中断后在相同参数和输出目录加 --resume；不提供 --selection 才是全量范围。
bash scripts/python.sh -m scripts.recap train-quality \
  --features .cache/recap/features-v2 --feedback .cache/recap/feedback-v1 \
  --output checkpoints/recap/quality-v1

bash scripts/python.sh -m scripts.recap targets --v1 "$V1" \
  --feedback .cache/recap/feedback-v1 --recipe "$RECIPE" --output .cache/recap/targets-v1
bash scripts/python.sh -m scripts.recap train-value \
  --features .cache/recap/features-v2 --feedback .cache/recap/feedback-v1 \
  --targets .cache/recap/targets-v1 --initialize-head checkpoints/recap/quality-v1 \
  --output checkpoints/recap/value-v1
bash scripts/python.sh -m scripts.recap score --features .cache/recap/features-v2 \
  --checkpoint checkpoints/recap/value-v1 --output .cache/recap/value-v1.parquet
bash scripts/python.sh -m scripts.recap advantage --targets .cache/recap/targets-v1 \
  --predictions .cache/recap/value-v1.parquet --output .cache/recap/advantage-v1
```

## 策略 release 与只检查入口

`PI05_RECAP_POLICY_RELEASE` 指向训练侧新建的 JSON，schema 为 `recap-policy-release-v1`，必须明确包含：

- `v1_root`、`advantage_root`、`advantage_metadata_sha256`；
- `params`（Orbax params目录）、`params_sha256`（`checkpoint_identity` 计算的完整权重指纹）；
- `model_spec`、`model_spec_sha256`、`norm_file`、`norm_sha256`；
- `experiment`、`batch_size`、`fsdp_devices`、`num_train_steps`，及可选 `source_map_file`。

发布 JSON 绑定的模型/统计/Advantage 变化时直接拒绝；权重加载再次严格核对完整叶子集合、形状和 LoRA。checkpoint 保存正条件协议及原统计文件。只检查命令不会开训：

```bash
PI05_RECAP_POLICY_RELEASE=/path/to/new/policy-release.json \
  bash scripts/python.sh -m scripts.run_training \
  training_configs.experiments.tomato_sharpa.recap.policy --check --wandb-mode offline
```

当前原生入口使用 `epoch_shuffle` 和 `num_workers=0`，继承现有 checkpoint/optimizer/采样位置恢复与 FSDP。正式训练仍需用户另行启动。

## 离线链路仿真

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
