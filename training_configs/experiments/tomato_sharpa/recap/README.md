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

冻结特征缓存绑定UID/帧号、V1 manifest、骨干权重SHA和状态归一化SHA。`save_features`只接收当前观测编码结果；正式特征提取时还需调用工程已有模型加载及预处理。训练器会核对缓存与反馈身份，保存Head、优化器、采样RNG/step、实际英文prompt、实验名、归一化指纹及本地/W&B offline日志。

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

后续策略训练将该**整体标量条件**加入prompt/prefix，以原有动作监督掩码训练普通流匹配损失，推理使用正条件。负条件表示该行为的训练上下文，不能把动作loss取负或把正标签扩写为58维专家动作真值。人工纠偏的质量标签与模型Advantage分别留存。本轮不修改既有BC训练默认行为；策略条件接入是后续工程步骤。

[RECAP原论文](https://arxiv.org/html/2511.14759v1#S4)提供价值估计、n-step advantage与优势条件策略的框架。本实验采用局部接管反馈奖励和单标量Head；论文的任务时间奖励与201档分布价值属于其具体实现。当前代码和产物应按本实验目标命名，不声称复现论文全部配置。

## 明确执行各阶段

下列命令只在显式执行时运行各自阶段。数据检查不会开训；所有输出路径均应位于训练缓存/实验目录。

```bash
V1=/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/local01/v1-20261208
RECIPE=training_configs/experiments/tomato_sharpa/recap/v1.json
bash scripts/python.sh -m scripts.recap audit --v1 "$V1"
bash scripts/python.sh -m scripts.recap prepare --v1 "$V1" --output .cache/recap/feedback-v1

# 先用已加载π0.5和既有预处理调用encode_observation，
# 再以save_features保存features.npz及绑定元数据；完整Value/Advantage阶段需覆盖全部UID/帧。
bash scripts/python.sh -m scripts.recap train-quality \
  --features .cache/recap/features.npz --feedback .cache/recap/feedback-v1 \
  --output checkpoints/recap/quality-v1

bash scripts/python.sh -m scripts.recap targets --v1 "$V1" \
  --feedback .cache/recap/feedback-v1 --recipe "$RECIPE" --output .cache/recap/targets-v1
bash scripts/python.sh -m scripts.recap train-value \
  --features .cache/recap/features.npz --feedback .cache/recap/feedback-v1 \
  --targets .cache/recap/targets-v1 --initialize-head checkpoints/recap/quality-v1 \
  --output checkpoints/recap/value-v1
bash scripts/python.sh -m scripts.recap score --features .cache/recap/features.npz \
  --checkpoint checkpoints/recap/value-v1 --output .cache/recap/value-v1.parquet
bash scripts/python.sh -m scripts.recap advantage --targets .cache/recap/targets-v1 \
  --predictions .cache/recap/value-v1.parquet --output .cache/recap/advantage-v1
```

当前验收范围：V1实际标签只读校验、适配器、单Head训练/保存恢复评分、Reward/Return与Advantage数值及合成端到端链路。尚未生成完整预训练VLA真实特征缓存，未运行正式140条Value训练或策略训练，未验证GPU容量、训练效果或实机表现。正式训练需先完成真实特征缓存及对应训练资产验收。checkpoint保存优化器和采样状态；本入口当前拒绝覆盖已有实验，尚不提供CLI续训。
