# Sharpa 番茄工程协作

本分支只维护 Sharpa 番茄采摘。安装和启动见[仓库说明](README.md)，数据准备、版本发布和训练选项见[Sharpa说明](training_configs/experiments/tomato_sharpa/README.md)。

## 目录与配置的组合关系

```text
training_configs/
├── common.py                       # 数据身份和仓库路径
├── recipes/                        # π0.5全参、LoRA公共训练配方
├── embodiments/fr3_sharpa*.py       # Sharpa本体、具名向量和相机协议
└── experiments/tomato_sharpa/
    ├── tasks/
    │   ├── single_pick.py          # 普通单颗采摘入口
    │   ├── truss_plate.py          # 整串托盘调整入口
    │   ├── truss_in_hand.py        # 整串手中调整入口
    │   ├── profiles.py             # 流程、阶段、英文指令
    │   ├── dataset.py              # 数据版本协议和监督检查
    │   └── common.py               # 流程＋版本＋训练配方组合
    ├── baseline/                  # 两份普通Sharpa参考配置
    ├── subtasks/                  # 历史实验兼容入口和真实来源记录
    └── template/<负责人>/         # UI生成的本地个人配置，Git忽略
```

训练入口固定；数据数量、来源清单、版本和统计身份属于数据发布。不要为新增条数复制训练模块。新增流程必须有不同的任务语义，不能只因Prompt或视图不同新建流程入口。

## 修改与验证

- 公共模型、数据加载、归一化位于 `src/openpi/`；实验模块组合现有能力，不复制训练循环。
- `scripts.compute_experiment_norm` 和 `scripts.run_training` 使用同一个配置，统计与训练共用向量变换。共享向量统计实现为 `scripts.compute_robot_norm_stats`；旧examples路径仅作兼容导入。
- 阶段标注变化、数据增量、动作监督或视图变化，发布新数据／实验身份并重新核对统计。新版本不得修改旧数据目录、统计或checkpoint。
- UI保存完整参数及数据清单SHA256。个人配置不上传Git；公共修改在本分支中文提交并推送。数据、权重、密钥和本地缓存不进入Git。
- 修改公共行为时运行 `scripts/check_training.sh` 对应的静态检查、配置dry-run和CPU回归；GPU训练和机器人验证另行记录，不能用CPU测试替代。

## 运行中的服务器

本次本机整理期间不更新27/28共享checkout，不修改或重启四路训练、三路冻结队列及部署。训练及队列结束后另行核对最终checkpoint、运行配置和待同步提交，再同步工程。旧任务继续使用原代码、原数据与原统计。

## Sharpa 示范与 DAgger 混合训练

在当前 `tomato-subtask-policy` 分支开发和保存 Sharpa 任务配置。训练工作台的“采样策略”支持逐轮打乱、按长期概率有放回、每批固定配比且组内无放回循环、每批固定配比且组内有放回四种模式。每组分别填写采样权重和 Loss 权重；Loss 权重默认 1。重新读取来源分组时保留同名组的两种权重。

多目录先按选择顺序建立联合 episode 编号，再按编号定义互不重叠且完整覆盖的分组。原始示范与纠正数据可以分别放在不同 LeRobot 目录；不复制、重编号或修改原始文件。普通 Sharpa 全参配置支持多目录，已冻结的204条实验继续锁定原输入；新混合数据使用新的个人配置、数据版本、统计目录及实验名。

```python
from dataclasses import replace
from openpi.training.sampling import SamplingGroup

# 在实际 Sharpa 任务 build_config() 中，数据目录和统计身份配置完成后设置：
config = replace(
    config,
    sampling_mode="stratified_batch_shuffle",
    sampling_groups=(
        SamplingGroup("demo", episodes=(0, 1), weight=7),
        SamplingGroup("dagger", episodes=(2,), weight=3, loss_weight=1.0),
    ),
)
```

示例 episode 编号须替换为“从数据读取分组”或数据检查报告里的联合编号。7:3 表示组的抽样比例，组内按帧／有效窗口均匀抽样；每批固定配比无法整除时以确定性整数轮换分配，例如 batch256 对应179/180个示范和77/76个纠正样本。组内无放回指遍历完该组后重新打乱循环，小组会在训练中反复使用。

Loss 权重作用为 `sum(per_sample_loss * loss_weight) / sum(loss_weight)`，与采样比例独立。全为1时沿用原等权损失。归一化仍覆盖联合数据的全部有效帧／完整窗口，采样和Loss权重均不改变统计；改变数据成员或窗口规则需重新计算统计。三／四路、Prompt、手臂Delta及手部Absolute沿用所选任务协议，各来源必须兼容。

采样计划、分组、Loss权重和实际数据指纹进入复现审计，按完成步恢复采样位置；改变比例或权重必须新建实验。软件CPU回归不能代替实际混合数据验收、完整模型GPU容量检查或实机评估。
