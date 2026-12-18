# Tomato OpenPI 训练仓库

基于 OpenPI 的 π0.5 训练仓库，使用统一 JAX 入口，支持 FR3/Wuji、FR3/Sharpa、单臂 Franka、双 UR/O30 的 LoRA 与全参数微调。数据转换在独立仓库完成，这里负责数据校验、归一化统计和训练。

本页说明下载安装和运行；本地个人配置、公共 baseline 变更和多人协作见 [多人开发 README](多人开发README.md)。

多人在同一服务器训练时，各自在自己的目录独立 clone。日常训练直接使用公共 baseline，或在本地 `template/<负责人>/` 保存个人配置；个人配置已被 Git 忽略，不创建分支、不提交、不上传。只有团队决定新增或修改公共 baseline 时才进入公共开发流程。目录和配置类的组合关系见[开发结构说明](多人开发README.md#目录与配置的组合关系)。

## 500028 服务器：复用公共环境

服务器环境已经准备好，直接使用以下路径和命令。账号需属于 `ai_researchers` 组。

| 内容 | 路径 |
| --- | --- |
| 公共环境 | `/mnt/data/public_tools/training/environments/pi05/20261014` |
| 基础权重 | `/mnt/data/public_ckpt/pi05/pi05_base/params` |
| 仓库启动入口 | `bash scripts/python.sh` |

**下载代码**（已有仓库直接进入自己的仓库目录）：

```bash
git clone --branch main \
  ssh://git@gitlab.litchibot.top:2222/fruit-train/tomato-openpi.git
cd tomato-openpi
```

**启动图形界面**，在自己的仓库根目录执行：

```bash
export PI05_SHARED_ENV=/mnt/data/public_tools/training/environments/pi05/20261014
# 联网记录 W&B 时首次登录；选择 offline 时不需要登录。
bash scripts/python.sh -m wandb login
bash scripts/python.sh -m scripts.training_ui --port 8765
```

**在自己的电脑打开服务器 UI**：服务监听服务器的 `127.0.0.1:8765`，需要通过 SSH 转发到本地。

- **使用 VS Code Remote SSH**：连接服务器后，在底部“端口”面板点击“转发端口”，输入 `8765`。浏览器打开启动终端打印的完整地址，保留 `#token=...`。如果 VS Code 显示的本地端口不是 8765，把地址里的端口改成本地端口。
- **没有 VS Code**：服务器终端保持 UI 服务运行；另开自己电脑的终端（Linux/macOS Terminal 或 Windows PowerShell），执行：

  ```bash
  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 zhiwei500028
  ```

  `zhiwei500028` 是本机 SSH 配置中的服务器别名。如果没有别名，替换为 `用户名@服务器地址`，非默认 SSH 端口加 `-p SSH端口`。保持该终端开启，然后在本机浏览器打开 `http://127.0.0.1:8765/#token=启动时打印的token`。

**多人使用时会有端口冲突**：同一台服务器上的 UI 端口由所有用户共享，即使账号、仓库目录不同，也不能同时使用 `127.0.0.1:8765`。每人启动一个 UI，选不同的服务端口，例如 8765、8766、8767；一个 UI 可以管理多个训练任务，无需为每次训练再开端口。端口分配与 GPU 分配是两回事，仍需协调显卡使用。

例如服务器的 8765 已被别人使用，你可以使用服务器 8766，并转发到自己电脑的 18766：

```bash
# 服务器终端：在自己的仓库目录启动 UI
bash scripts/python.sh -m scripts.training_ui --port 8766
```

```bash
# 自己电脑的终端：保持 SSH 转发运行
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18766:127.0.0.1:8766 zhiwei500028
```

浏览器打开 `http://127.0.0.1:18766/#token=本次UI启动时打印的token`。转发命令中 `18766` 是本机端口，最后的 `8766` 是服务器 UI 端口，必须与 `--port` 一致。VS Code 用户直接转发服务器端口 8766，然后使用端口面板显示的本地地址并附上 token。

本机端口只需在自己的电脑上空闲，不同人的电脑可以使用相同本机端口。UI 启动出现 `Address already in use` 时换服务器端口；SSH 转发提示本地端口被占用时，只换本机端口。不要为了腾端口停止别人的服务。可在服务器 tmux 中运行 UI，断开 SSH 后仍可重新连接页面。

服务器无需重新安装 Python 环境或前端依赖。启动脚本依次选择：显式 `PI05_SHARED_ENV`、服务器公共 `20261014` 环境、本机 `.venv`。服务器公共环境优先于仓库内旧 `.venv`；公共目录存在但不可执行时直接报错。`20261014` 环境为 RTX PRO Blackwell 多卡训练预加载已验证的 NCCL 2.31.2；必须通过 `bash scripts/python.sh` 进入，不能绕过公共 `run-python` 直接调用环境内 Python。

**全部八份 baseline 默认读取公共权重 `/mnt/data/public_ckpt/pi05/pi05_base/params`，无需手动点击切换，也不会因该目录缺失自动回退到云端下载。**旧个人配置保留原参数；选中后检查“基础权重”字段，若仍为 `gs://...`，点击“使用服务器公共权重”或手动填写公共目录。tokenizer 首次使用仍需下载或提前准备仓库缓存。

## 图形界面：配置和启动训练

自己的电脑完成下方环境安装后，同样执行 `bash scripts/python.sh -m scripts.training_ui --port 8765`，打开终端打印的地址。

1. **选择配置**：可选公共 baseline 或本地 `template/<用户名>/*.py` 中已有个人配置，包含手写配置和 UI 创建的配置。点击“刷新配置”发现新文件；选择后读取实际参数、本体维度、频率和英文 prompt。高级模型及 subtask 设置沿用来源配置。
2. **选择数据**：可多次浏览添加目录，或在数据目录框每行输入一个路径。选择父目录后点击“识别目录内的数据集”，核对勾选并点击“应用选中数据集”；默认不把同级 `full` 和 `subtasks` 同时选入。路径属于运行 UI 的训练机器，浏览器不上传本机数据。确认数据版本、repo_id、来源和统计位置；应用选择会填写实际来源并建议独立统计目录。仅搬迁完全相同的数据可校验复用原统计；换数据组合需重新计算统计。
3. **修改参数**：可修改 batch、步数、学习率计划、workers、FSDP、随机种子、保存间隔、基础权重和 W&B 项目。支持 A/B 权重及 episode 分组有放回采样。番茄 Wuji / Sharpa 可选 absolute 或 delta 动作监督；其他本体保持 absolute。本体维度、模型结构和任务视图沿用所选 baseline。
4. **选择 GPU 和 W&B 模式**：界面读取 `nvidia-smi` 的显存和利用率，可多选。全局 batch 必须能被卡数整除；卡数必须能被 FSDP 分片数整除。online 需要预先在终端登录，offline 明确保留本地记录，之后按下文同步。
5. **启动实验**：最终训练参数与来源相同时复用原配置；修改训练参数才保存新的个人 Python 文件。每次启动自动记录独立实验，后台依次校验数据、缺少时计算统计、核对统计绑定并启动训练。可先点击“检查数据与统计”，它只核验所填数据目录的 LeRobot 元信息、频率、维度、相机、英文 prompt 和已有归一化统计，不会训练或生成统计；进度与错误显示在页面下方“运行详情”。“查看最终配置”用于核对实际生效参数。任何阶段失败都会显示错误和日志，不继续下一阶段。

新增个人配置保存在所选任务的 `template/<用户名>/<实验名>.py`，与 `baseline/` 同级；Git 忽略，不用创建分支或上传。仅修改实验名称、数据目录、统计目录/名称、W&B 项目、GPU 或 W&B 模式不会新增配置文件，这些设置写入本次任务的 `run.json`。更改 batch、学习率、步数、采样策略、基础权重、数据身份/来源等参数才新建文件；改回来源值会复用原文件。页面及“查看最终配置”会提示保存方式。

**自动读取采样分组**：选择数据目录，将“采样策略”改为“按分组权重，有放回采样”，点击“从数据读取分组”。单数据集读取 `conversion/manifest.json` 和 `conversion/records/*.json` 恢复来源分组；多个数据集则按每个目录建立分组，并显示全局 episode 编号、条数、帧数和来源。同名组保留已有权重，新组默认权重 1；需要 7:3 时将对应两组权重设为 7、3。编号区间包含两端，比例是长期采样概率，不是每个 batch 的固定配额。

读取成功会替换表单中的分组，失败则保留原值；不会修改数据或立即创建配置。启动时，具体分组编号随最终参数保存到配置（如有参数变化）及本次实验记录。更换数据目录后需重新读取或手动核对编号。历史来源路径只作为标识，不要求原目录仍可访问，也不根据历史 `source_recording_id` 猜组。单数据集缺少转换来源、记录冲突或覆盖不全时请手动填写；带任务/阶段筛选的配置目前也需按有效训练 episode 手动填写。普通逐轮打乱采样不需要设置分组。

**多目录联合训练示例**：本机 `harvest-tomato/0924-250ep` 下有 `A`、`B`，`1010` 下有 `full`、`subtasks`。添加两个父目录并识别后，默认勾选 `0924-250ep/A`、`0924-250ep/B`、`1010/full`；需点击“应用选中数据集”确认。当前这组本机数据共 441 条 episode、481,223 帧。`1010/subtasks` 是另一种任务组织方式，默认不选；可按实际任务改选，但不要无意中同时加入重复样本。

联合训练直接读取各目录，不复制数据或改写原 episode 编号；每个目录独立生成动作窗口、读取自己的英文 task。默认逐轮打乱覆盖所有目录的全部帧，归一化统计也由组合中的全部帧共同计算，采样权重不改变统计计算方式。频率、向量维度/顺序、相机等不兼容时会拒绝启动。当前不支持把带 `TaskView` 筛选规则的配置扩展为多目录，需使用无此筛选的配置。

多目录的采样编号按表单目录顺序、各目录原 episode 编号升序连续分配。上例为 `0-105`、`106-249`、`250-440`；这些是联合采样编号，原文件内编号保持不变。“检查数据与统计”展示映射，实验审计保存每个来源的内容指纹及原编号到全局编号的映射。增删或重排数据目录后重新核对分组并计算统计，使用新实验名；续训会拒绝数据组合或内容改变。

同一配置可反复运行，每次从头训练使用不同实验名，日志与权重独立保存。新配置保留来源源码与所选参数，不覆盖已有个人文件；配置名和实验运行记录各自管理。用户名及新实验名使用英文字母、数字、下划线，不能以数字开头。

关闭网页或退出 UI 服务不会停止后台任务；任务记录在重开界面后仍可读取。**停止任务：直接点击右侧任务记录中对应任务的“停止任务”，或先选中任务，再点击启动区的“停止选中任务”；页面底部详情也保留停止按钮。**准备数据、下载权重和训练阶段都可请求停止，等待状态显示“已停止”。停止不删除记录，也不保证额外保存一次权重，只能从已有 checkpoint 恢复；还未产生 checkpoint 但已创建实验目录时，请换实验名。重试/续训读取原任务保存的运行设置（包括当时覆盖的数据目录），不会应用当前表单修改；配置被改动时会拒绝续训。新增其他个人实验文件不影响本次续训；公共源码更新仍会触发严格校验，旧版本训练需保留原 checkout。共享磁盘上的任务需要回到原服务器 UI 操作。

UI 流程日志和状态在 `logs/training_ui/<任务ID>/`；正式训练仍按现有规则写入 `logs/`、`checkpoints/`、`wandb/`，不会写入公共环境。参照 `tomato-subtask-policy@df75402` 接入自动排队：点击“启动训练”或重试/续训后，先用 CPU 准备和校验数据、统计（nice=10，OMP / OpenBLAS / MKL 各 1 线程，不使用 GPU），再进入“排队等卡”。允许直接勾选忙碌的卡，无须额外命令行参数。同一服务器、同一仓库中选卡重叠的任务按提交票号顺序等待；重试排到队尾。每隔 10 秒检查全部所选 GPU，连续 3 次显存占用 ≤1024 MiB、利用率 ≤5% 且无计算进程才启动；缺卡、计数未知或查询失败时继续等待。训练进程完成校验后、初始化模型前再次检查，若卡变忙则返回队列，不重复已完成的统计准备。任务记录显示等待原因并可“取消排队”，关闭页面或 UI 服务后 worker 仍继续。排队期间改动配置或出现同名 checkpoint 会拒绝启动。其他 clone、用户及独立命令行程序不受本仓库队列约束，因此不保证跨系统独占，也不会停止其他进程。运行期间不要修改正在使用的源码或配置。

UI 只管理本仓库训练，不安装驱动或环境、不转换数据、不修改 W&B 登录凭据。除首次准备环境、登录 W&B 和启动 UI 外，日常数据准备检查、统计计算、参数选择及训练操作都可在页面完成。下面的命令行流程仍可使用。

## 自己的电脑：安装本地环境


适用于 Linux + NVIDIA GPU 训练机。先确认 `nvidia-smi` 正常，并将本机 SSH 公钥加入 GitLab 账号。环境使用 Python 3.11、JAX CUDA 12 和 PyTorch CUDA 12.8，驱动需支持对应版本。

Ubuntu/Debian 安装基础工具和视频依赖：

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates openssh-client ffmpeg libgl1 libglib2.0-0
curl -LsSf https://astral.sh/uv/0.12.10/install.sh | sh
```

重新打开终端，确认 `uv --version` 可用，然后下载仓库、安装环境：

```bash
git clone --branch main \
  ssh://git@gitlab.litchibot.top:2222/fruit-train/tomato-openpi.git
cd tomato-openpi
unset PI05_SHARED_ENV
bash scripts/setup_training_env.sh --local
```

安装脚本按 `uv.lock` 在当前仓库创建 `.venv/`，并打印 JAX 设备和 Torch CUDA 状态。正式训练前应看到 GPU 设备及 `CUDA=True`。以后使用 `bash scripts/python.sh` 自动读取本地 `.venv`。

baseline 默认基础权重为服务器路径 `/mnt/data/public_ckpt/pi05/pi05_base/params`。自己的电脑若没有该挂载，在 UI 的“基础权重”中填写已下载的本地 `params` 目录，或明确填写 `gs://openpi-assets/checkpoints/pi05_base/params` 以下载官方权重；命令行可用 `--weight-loader.params-path` 覆盖。离线训练前还需准备 tokenizer 缓存。默认不会自动下载基础权重。

## 任务与 baseline

| 任务 | 说明和配置 | 当前状态 |
| --- | --- | --- |
| 番茄-Wuji | [tomato_wuji](training_configs/experiments/tomato_wuji/README.md) | LoRA / 全参 v1 baseline |
| 番茄-Sharpa | [tomato_sharpa](training_configs/experiments/tomato_sharpa/README.md) | 统一使用 baseline 下的 LoRA / 全参配置，支持转换器 116D→58D RGB 输入；完整训练和实机待验证 |
| 铲柠檬 | [lemon_scooping](training_configs/experiments/lemon_scooping/README.md) | 双 UR/O30 LoRA / 全参 v1 baseline；209 条有效数据全部训练 |
| 抓取杯子 | [cup_grasping](training_configs/experiments/cup_grasping/README.md) | 单臂 Franka LoRA / 全参 v1 baseline；v2.1 数据待准备 |

每个任务下的 `baseline/` 存放团队发布的参考配置，`template/` 供每个人在自己的机器上保存个人实验配置。`template/` 内容由 `.gitignore` 排除，不上传 GitLab；数据、统计和训练结果也不随仓库分发。

当前八份 baseline：

| 任务 / 方案 | baseline 文件 | 动作维度 | 总步数 | 默认数据目录 |
| --- | --- | ---: | ---: | --- |
| 番茄-Wuji LoRA | [tomato_fr3_lora_v1.py](training_configs/experiments/tomato_wuji/baseline/tomato_fr3_lora_v1.py) | 54 | 30,000 | `data/tomato_fulltask_v1` |
| 番茄-Wuji 全参 | [tomato_fr3_fullft_v1.py](training_configs/experiments/tomato_wuji/baseline/tomato_fr3_fullft_v1.py) | 54 | 30,000 | `data/tomato_all_full_v1` |
| 番茄-Sharpa LoRA | [tomato_fr3_sharpa_lora_v1.py](training_configs/experiments/tomato_sharpa/baseline/tomato_fr3_sharpa_lora_v1.py) | 58 | 30,000 | `/mnt/data/users/tairan/workspace/data/10.16_2_data_lerobot` |
| 番茄-Sharpa 全参 | [tomato_fr3_sharpa_fullft_v1.py](training_configs/experiments/tomato_sharpa/baseline/tomato_fr3_sharpa_fullft_v1.py) | 58 | 30,000 | `/mnt/data/users/tairan/workspace/data/10.16_2_data_lerobot` |
| 抓取杯子 LoRA | [cup_single_franka_lora_v1.py](training_configs/experiments/cup_grasping/baseline/cup_single_franka_lora_v1.py) | 7（模型补零至 32） | 30,000 | `data/cup_grasping_v1` |
| 抓取杯子 全参 | [cup_single_franka_fullft_v1.py](training_configs/experiments/cup_grasping/baseline/cup_single_franka_fullft_v1.py) | 7（模型补零至 32） | 30,000 | `data/cup_grasping_v1` |
| 铲柠檬 LoRA | [lemon_ur_o30_lora_v1.py](training_configs/experiments/lemon_scooping/baseline/lemon_ur_o30_lora_v1.py) | 12（模型 32，状态 52） | 30,000 | `data/lemon_wrist_reset_v1` |
| 铲柠檬 全参 | [lemon_ur_o30_fullft_v1.py](training_configs/experiments/lemon_scooping/baseline/lemon_ur_o30_fullft_v1.py) | 12（模型 32，状态 52） | 30,000 | `data/lemon_wrist_reset_v1` |

番茄与杯子配置采用以下公共训练参数；Sharpa 全参覆盖为 batch 32、FSDP 8（默认 8 卡），Sharpa LoRA 保持 batch 8、FSDP 1，两者从转换器 116D 状态提取 58D 位置并重排动作，详见 [Sharpa 说明](training_configs/experiments/tomato_sharpa/README.md)。柠檬 LoRA 复用公共训练配方，柠檬全参学习率与公共配方一致，日志与 checkpoint 保存设置沿用来源任务记录，详见[柠檬说明](training_configs/experiments/lemon_scooping/README.md)。以下公共参数中的频率与动作语义以各任务协议为准。

本体协议、数据身份、统计及英文 prompt 见对应任务说明。

## π0.5 全参微调加入 Train RTC

JAX 入口支持 training-time RTC，依据 [Physical Intelligence 官方实现（9296f31）](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py)和[训练时动作条件论文](https://arxiv.org/abs/2512.05964)。当前状态：**代码及小模型前向、反向、采样验证已完成；任务完整训练和实机验证尚未完成。**不改变现有八份 baseline，默认 `model.rtc_max_delay=0` 关闭；PyTorch 入口遇到启用 RTC 的配置会明确报错。

开启后，每条样本独立均匀抽取整数延迟 `d ∈ [0, rtc_max_delay]`（含上限）。前 `d` 个动作使用同一动作窗口中的干净真值，后缀保持原有 Beta 时间分布和 flow matching 噪声；每个动作 token 单独接收时间编码和 adaRMS 条件。OpenPI 的干净动作时间为 **0**，与官方 Kinetix 的 **1** 相反。仅后缀参与损失，按 batch 内有效后缀 token 总数归一化，再对动作维度取平均。模型参数名称、形状和全参可训练范围保持不变，可加载普通 π0.5 全参权重。

这里的均匀延迟分布采用论文实机实验的设置；官方 Kinetix 模拟代码使用指数递减采样，并以 `simulated_delay` 表示不包含的上界，不能直接照搬其数值。`rtc_max_delay` 必须小于动作 horizon；例如 30 Hz 下设为 10 覆盖约 333 ms 的延迟，10 Hz 下则是 1 s。应依据部署端测得的端到端延迟选择，`10` 只是配置示例。

**图形界面**：选择对应任务的全参 baseline 或个人全参配置，在“Train RTC 最大延迟（动作步，0=关闭）”填写上限，并使用新的实验名称。修改会保存到独立个人配置、最终配置预览和运行记录中。只改变 RTC 不改变数据变换，因此数据、horizon、动作语义均相同时可继续使用经过来源校验的原归一化统计；同时更换数据、horizon 或 absolute/delta 时仍需按现有规则重新统计。

**命令行**：以下以 Wuji 全参为例，Sharpa / 杯子 / 柠檬替换为各自全参模块。先按任务说明准备数据、英文 `tasks.jsonl` 和归一化统计，再检查最终配置：

```bash
export MODULE=training_configs.experiments.tomato_wuji.baseline.tomato_fr3_fullft_v1
export EXP=tomato_fullft_rtc_d10_s42_run01
bash scripts/python.sh -m scripts.run_training "$MODULE" \
  --exp-name "$EXP" --model.rtc-max-delay 10 --dry-run
```

启动时使用完全相同的参数，把 `--dry-run` 换为 `--wandb-mode online`；无法联网时明确使用 `--wandb-mode offline`。本地日志、完整生效配置、数据来源、实际英文 prompt、统计路径和哈希仍由统一入口保存，W&B 同时记录；离线 run 联网后执行 `bash scripts/python.sh -m wandb sync wandb/offline-run-...`。

上例默认从所选配置的基础权重开始全参 RTC 微调。若要在**已经训练好的同本体全参 checkpoint** 上追加 RTC 训练，复制该实验配置为新的个人配置（保留它的数据、动作监督、统计和模型设置），将权重加载器设置为严格加载：

```python
from dataclasses import replace
from openpi.training.weight_loaders import CheckpointWeightLoader

# config 为原全参实验的 TrainConfig；路径替换为实际 checkpoint 的 params 目录。
config = replace(
    config,
    name=config.name + "_rtc_v1_d10",
    exp_name="tomato_fullft_rtc_stage2_s42_run01",
    model=replace(config.model, rtc_max_delay=10),
    weight_loader=CheckpointWeightLoader("/path/to/checkpoints/config/experiment/step/params"),
    resume=False,
)
```

这是一个从已有模型权重初始化的新训练阶段，优化器、学习率计划和步数重新开始；按实验预算设置，不自动假定 30,000 步合适。不能用普通实验的 `--resume` 来切换 RTC；`--resume` 仅用于配置保持一致的 RTC 实验中断恢复。旧数据、checkpoint 和统计不会随代码分发。

训练后的模型提供 `sample_actions(..., prefix_actions=..., prefix_length=d)`，逐次去噪并在最终输出保留已提交前缀。`prefix_actions` 必须是与**当前观测**一致的归一化模型动作空间，形状为 `[batch, horizon, action_dim]`，仅前 `d` 步有效；不能直接传物理单位或旧观测下的 delta 动作。`d` 是不超过训练上限的静态整数；使用 `module_jit` 时加 `static_argnames=("prefix_length",)`。初次推理可使用 `d=0`。

该接口返回完整动作窗口。部署端还需按观测时刻对齐旧队列中的已提交动作，在后台生成后缀，并避免重复执行前缀；执行步数 `s` 需满足 `d <= horizon - s`。本仓库没有接入机器人异步执行队列，接口测试不能替代实机衔接、延迟和任务成功率验证。

## 公共训练参数

| 参数 | 默认值 |
| --- | --- |
| 模型 / 精度 | π0.5，bfloat16；max_token_len=256，discrete_state_input=True |
| LoRA | VLM `gemma_2b_lora` rank/alpha=16/16；Expert `gemma_300m_lora` rank/alpha=32/32；视觉及投影可训练 |
| 全参 | `gemma_2b` + `gemma_300m`，所有参数可训练 |
| 频率 / horizon | 30 Hz / 50；所有 baseline 使用 absolute 动作目标；数据 action 必须为绝对目标值 |
| batch / workers / FSDP | 全局 batch：LoRA 8、全参 64 / workers 8 / fsdp_devices=1 |
| 采样 / seed | epoch_shuffle；seed=42、model_seed=42、data_seed=42001、augmentation_seed=42002 |
| 学习率 | cosine；warmup=1,000，peak=2.5e-5，decay_steps=30,000，end=2.5e-6 |
| 优化器 | AdamW；β1=0.9、β2=0.95、eps=1e-8、weight_decay=1e-10、clip=1.0 |
| EMA | 关闭 |
| 日志 / checkpoint | log_interval=10、save_interval=2,000、keep_period=10,000 |
| W&B | 启用，project=openpi；联网 online，离线显式 offline |

番茄 Wuji / Sharpa 的 UI“动作监督”默认 absolute。选择 delta 时，仅将左右机械臂各 7 维绝对关节目标减去当前 state，手部目标仍为 absolute；两种模式均要求原始数据的 action 是绝对目标，不能把已经是 delta 的原始数据再转换一次。切换模式会生成新的个人配置和实验名，并要求新的 asset_id 与独立归一化统计；UI 会自动建议独立统计名称。必须核对数据语义后重新统计和开始新实验，不能复用另一模式的统计或 checkpoint。杯子与柠檬暂不提供切换。

需要 A/B 按 7:3 等比例有放回采样时，只需在本地个人配置中设置 `sampling_mode="weighted_replacement"` 和 `sampling_groups`，见[采样配置示例](多人开发README.md#可选-ab-采样比例)。不设置时沿用 baseline 的逐轮打乱采样。

LoRA 和全参默认均训练 30,000 步，学习率计划的 decay_steps 同为 30,000；步数不随数据量自动调整。个人实验可按实际训练计划覆盖。

以下以 Wuji LoRA 为例，选择模块并展开配置，无需数据、权重或 GPU：

```bash
export MODULE=training_configs.experiments.tomato_wuji.baseline.tomato_fr3_lora_v1
export EXP=alice_tomato_wuji_lora_s42_run01
bash scripts/python.sh -m scripts.run_training "$MODULE" --exp-name "$EXP" --dry-run
```

更换方案时修改 MODULE。个人修改数据路径、学习率或预算时，按 [多人开发 README](多人开发README.md) 在本地复制 baseline，再将 MODULE 指向本地模块；不需要创建分支或同步 GitLab。

## 数据与统计

将数据仓库产出的 LeRobot v2.1 数据放入 `data/`，包含 `meta/`、`data/`、`videos/`。在所选实验的 `build_dataset()` 中确认 root、repo_id、来源、版本、assets_dir、asset_id 和英文 prompt 示例。`root` 是实际目录，`repo_id` 是数据身份；训练实际英文指令来自 `meta/tasks.jsonl`。

数据应满足任务的关节顺序、单位、相机映射和采样频率：番茄与杯子为 30 Hz，柠檬为 10 Hz。新数据使用新的版本和 asset_id；同一内容仅搬迁路径时保留身份。

新数据先计算统计：

```bash
bash scripts/python.sh -m scripts.compute_experiment_norm "$MODULE" --stats-batch-size 512
```

统计保存到 `<assets_dir>/<asset_id>/`，包含 `norm_stats.json` 和 `norm_metadata.json`。已有配套统计时跳过计算，迁移时两个文件一起复制。不要提前创建最终 asset_id 目录：工具拒绝覆盖已有目录，包括空目录；同一目标的重复计算进程也会被拒绝。

统计绑定数据文件、输入变换和 horizon。改变这些内容后重新计算；仅改学习率或 batch 可复用。常量关节允许 std=0，归一化使用 epsilon。番茄 Wuji / Sharpa 已切换为 absolute，四份 baseline 使用带 absolute 的新 asset_id 与默认实验名。必须重新计算统计，不能复用旧 delta 统计或对旧 checkpoint 直接 resume。

## 本机检查与训练

服务器启动命令见上方“500028 服务器”部分，包含公共基础权重路径。以下命令用于本机默认基础权重。

```bash
bash scripts/python.sh -m scripts.run_training "$MODULE" --exp-name "$EXP" --check
bash scripts/python.sh -m wandb login
CUDA_VISIBLE_DEVICES=0 bash scripts/python.sh -u -m scripts.run_training \
  "$MODULE" --exp-name "$EXP" --wandb-mode online
```

`--check` 验证数据元信息、fps、维度、相机、英文 task、统计数值及数据/变换绑定，需要已有统计，不构建模型。正式启动还核对实际帧数并记录数据文件与采样审计。它们不能代替关节语义、单位及视频/动作时间对齐的验收。

GPU 编号按分配修改，全局 batch 必须能被可见设备数整除；单 GPU 命令仅为示例。可临时用 `--batch-size 4` 等 CLI 参数调试，正式实验将设置写入本地个人模块。个人模块不提交；训练启动器会把它自动复制到日志目录，并在运行清单中记录文件哈希和当前公共仓库 commit。训练期间不要修改正在运行的目录。

多卡训练启动时，W&B 样例图只从一个本地 GPU 分片复制到主机，不会为了记录图片跨卡聚合整个 batch；这不影响实际训练数据和 FSDP 分片。

无网络时使用 `--wandb-mode offline`，本地日志和 W&B 仍保存。恢复联网后逐个同步离线段：

```bash
bash scripts/python.sh -m wandb login
bash scripts/python.sh -m wandb sync wandb/offline-run-实际编号
```

## 输出与续训

训练输出和可写缓存默认位于当前仓库；服务器公共环境与基础权重使用上方服务器部分列出的共享路径：

| 内容 | 位置 |
| --- | --- |
| 本地环境 | 自己电脑使用 `.venv/`；服务器使用公共环境 |
| 缓存 | `.cache/`；JAX 编译缓存 `.cache/jax/` |
| 数据 / 统计 | `data/`、`assets/` |
| 本地日志、运行清单及配置源码快照 | `logs/<配置名>/<实验名>/` |
| checkpoint | `checkpoints/<配置名>/<实验名>/<step>/` |
| W&B | `wandb/` |

每个 checkpoint 的 `params/` 保存权重，`train_state/` 保存优化器等恢复状态，`assets/` 保存配套统计。运行清单记录 commit、最终配置、数据来源、实际 prompt、统计摘要和运行结果。

恢复未完成实验时使用原 commit、模块、配置、数据、统计和实验名。服务器使用上方服务器训练命令并加 `--resume`；本机执行：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/python.sh -u -m scripts.run_training \
  "$MODULE" --exp-name "$EXP" --resume --wandb-mode online
```

迁移续训保留完整实验目录，包括 checkpoint、`reproducibility/`、`wandb_id.txt` 和 `wandb_sessions/`，以及未同步的 W&B 日志。只有 params 不足以精确续训。缺少有效 checkpoint 会报错；已完成原预算直接退出。改变代码、数据或预算后创建新实验，不能在新 main 上直接恢复旧运行。

每次启动或续训创建一个独立 W&B run，同一实验通过固定 group 关联；云端不会自动拼成一条曲线。各段的恢复步数和目录记录在 `wandb_sessions/`，离线段需逐个 sync。

历史训练参数、checkpoint 与指标见 [历史实验记录](docs/records/历史实验记录.md)。本仓库不包含这些历史运行产物。

GitLab 自动验证目前暂停。本地代码检查命令为 `bash scripts/check_training.sh`，协作与验证规则见 [多人开发 README](多人开发README.md)。本项目遵循 [LICENSE](LICENSE) 和 [Gemma 许可](LICENSE_GEMMA.txt)。

### FLASH 实验（paper-flash-test）

当前唯一工作目录为 `/home/user/tomato-openpi`。按用户要求，本机已清理旧 P1/P2/P3 Checkpoint、Step100/250 的优化器状态及中断保存文件，释放约57.75GiB；旧目录软链接已移除。以下 P1/P2/P3 数字与恢复测试均为历史记录，相关模型目前不能直接恢复。代码、已提交报告/图表、normal 数据清单与缓存、冻结 Split/Normalization、原始 `pi05_base` 权重保留。后续 FullFT 从基础权重、新优化器与 Step 0 开始，不依赖旧诊断步数。

FLASH 已新增显式 **FullFT** 模式：`Pi0FlashConfig(freeze_vlm=False)` 训练视觉编码器、语言骨干、Action Expert、时间 MLP 和动作投影；默认 `freeze_vlm=True` 保留 P1/P2/P3 冻结实验。FullFT 的 prefix/KV 在每步求梯度内部重新编码。两种模式的更新、非有限梯度拦截与模型/Adam 恢复回归测试已通过；正式尺寸训练参数覆盖为 3,353,487,146。梯度回归使用缩小视觉编码器与 dummy Gemma，尚未验证正式尺寸 FullFT 的 GPU 容量或学习效果。

新增 `scripts/flash/train_fullft.py` 为真实数据 **1–20 步显式冒烟入口**：从 `pi05_base` 与全新 Adam/Step 0 开始，复用冻结 normal 清单、Split、Normalization，采用 baseline AdamW/cosine warmup 配置，Batch=1。正式全量训练仍需完成 28 服务器真实 Batch 容量验证、多 GPU/有效 Batch 配置及公平的 baseline 对照；本轮没有启动该冒烟入口或全量训练。详见 [FullFT 训练接口与验证范围](docs/flash/04_action_expert_design.md#fullft-可选训练模式)。

从 `origin/main` 独立建立；已完成真实数据 P0/P0.5 诊断，并实现固定 K=6 的标准 FLASH Expert。完整预训练 VLM 冻结复用；P2 已接通 normal 数据加载、原始录制级 Split 与训练集归一化，完成固定真实 Batch 20 步和独立初始化的 100 步 AdamW 离线训练。固定验证集 MAE 从 0.1682 降至 0.0739 rad，完整模型与优化器恢复通过。手部急变和跨 Chunk 连续性仍有明显误差；当前为 K=6、stride=1 的受控学习验证，尚无完整对照训练或实机验证。

- [Baseline 审计](docs/flash/01_baseline_audit.md) · [论文与官方源码](docs/flash/02_paper_analysis.md)
- [真实重建结果与图表](docs/flash/03_polynomial_tests.md) · [Expert 设计](docs/flash/04_action_expert_design.md) · [验证命令与训练状态](docs/flash/05_training_results.md) · [P0.5 局部误差诊断](docs/flash/06_local_diagnosis.md)

- [P2 受控训练与验证报告](docs/flash/07_p2_training.md) · [P2 曲线与逐关节结果](docs/flash/results/p2/)

- [P2.5 扩大离线验证与 P3 候选方案](docs/flash/08_p25_extended_validation.md)：全部101验证源、813窗；Step100 MAE 0.15935→0.05676 rad，101源平均误差均改善。新增10/15/50帧重规划、初始模型/Oracle对照及恢复审计；零训练更新，P3仅规划，手指局部误差与跨进程数值漂移仍需跟踪。

- [P3 Step100→250 受控续训](docs/flash/09_p3_step250.md)：固定813窗MAE改善12.87%，预先冻结505均匀窗改善14.38%；增量Expert+Adam引用冻结VLM的实际恢复通过。关键手指尾误差及重规划速度Gap仍有退化；保留中断与获准恢复计算记录，未训练Step500或执行实机部署。

### FLASH 正式全参训练入口（paper-flash-test）

28 服务器沿用 `/home/mengxiang/workspace/code/tomato-openpi-sharpa`，在本分支运行 `bash scripts/python.sh -m scripts.training_ui --port 8765`。UI 显示实际分支和版本，提供独立的 FLASH 全参及使用同一数据的 π₀.₅ 对照，当前独立选项见下方 FLASH 动作表示与 T3 说明。

UI 与命令行共用 `training_configs.common.CUDA_MEMORY_SETTINGS`；GPU 训练子进程显式设置 `XLA_PYTHON_CLIENT_PREALLOCATE=true`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.90`，并将生效值写入任务状态和控制台日志；容量验收与正式入口均启用 state buffer donation。此前 Batch512 单步验收不能替代修正后正式入口的容量复验：2026-11-04 首次正式启动在首步 OOM，未生成有效训练步或模型 Checkpoint。环境配置补齐不代表 OOM 已解决，重新长训前需受控复验。

- FLASH：`training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v1`；对照：同目录 `tomato_fr3_sharpa_reference_fullft_v1`。VLM 与 Action Expert 均训练，从 `pi05_base`、新 AdamW、Step 0 开始。
- 数据为 `normal/no-block-one` 七个实际 LeRobot 根目录，共 480 集、451270 帧；按最新要求全部 480 个原始录制源参与训练，窗口等权 epoch_shuffle，不设置 A/B 权重，不留独立验证源。归一化使用全部训练来源；统计、Manifest、64 个固定训练内监测窗口及各自 SHA256 保存在 `assets/normal480_flash_absolute_k6_s1_all_sources_v2`。旧 384/96 划分资产保留，不覆盖。首次准备：`bash scripts/python.sh -m scripts.compute_experiment_norm training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v1`；已存在时只核验，不覆盖。
- Absolute `(50,58)`，K=6（7 个系数 token）、stride=1；当前测量历史 `(8,58)`，监督扩展目标 `(54,58)`，未来目标不进入条件输入。不是论文 stride=4 长时实验。
- 按 2026-11-03 实际 T3 运行对齐：global batch 512、8 卡 FSDP、8000 个优化器步骤、每 2000 步保存并保留这些节点；peak LR=2.5e-5、warmup=1000、decay_steps=30000、末尾 LR=2.5e-6、weight_decay=1e-10、梯度裁剪=1。注意 decay_steps=30000 是昨天实际使用的学习率调度长度，并非本次训练步数；UI 可调整预算和优化器。64 个窗口仅用于训练内监测，指标不能称为独立验证或泛化表现。FLASH 与对照沿用相同来源、统计、窗口和预算。FLASH 的 Delta 在模型内部选择；禁止 RTC 或有放回分组采样。
- 启动经过 `scripts.run_training` 的预检和运行记录，调用 `scripts.train_flash`；保存完整模型/优化器、global step、数据资产及恢复契约。恢复核对代码、配置、数据 Hash，重建优化器布局并从完成步数确定下一窗口；PRNG 由 seed 和 global step 派生。保存后才做周期评估，避免评估错误导致该次权重丢失。
- 真实全尺寸验收：8 卡、3353487146 参数、视觉/语言/Expert 梯度均非零、输出 `(8,50,58)`；模型与 Adam 恢复最大差为 0，恢复后的下一更新最大差 `1.74623e-10`，不声称 bitwise 一致。稳定更新约 0.73 秒/步（不含首次编译），JAX 活跃峰值约 23.8 GiB/卡，池预留约 32 GiB/卡；正式长训耗时仍需实际测量。
- 本次离线验收累计 5 次更新计算（其中有恢复重算），独立于正式预算，正式训练尚未开始。临时完整验收 Checkpoint 已删除，保留小型结果和 W&B offline 日志；后续需 `wandb sync`，未声称已上传 W&B。验收命令入口 `python -m scripts.verify_flash_backend --help`；其小样本 MAE 不是正式训练收敛结论。

与昨天 T3 的采样原则一致，但 FLASH 需要 8 帧历史及 54 帧监督，合法窗口为 423430 个；昨天 T3 的 50 帧完整窗口为 427750 个。模型、动作表示与窗口条件不同，不能称为所有配置完全相同。

正式训练、完整公平对照和实机部署是后续独立阶段；启动 UI 不会自动启动训练。FLASH 始终关闭 Train RTC。

训练 UI 的个人配置使用中文方法、数据范围和已记录 Batch 展示；补充归一化与噪声说明，原文件名在悬停提示中保留。其他分支依赖缺失的 Delta/T3 配置折叠到“其他分支的历史配置”，禁止误选；只调整展示，不重命名配置文件、实验路径或 Checkpoint，也不执行历史配置来生成目录。

2026-11-04 已完成 28 服务器 FLASH Batch512 / FSDP8 的一次真实更新容量验收（3353487146 参数）：FM、Consistency、Total Loss 和全部分组梯度有限且非零，无 OOM；JAX 活跃峰值约 39.53 GiB/卡。仅 1 次独立诊断更新，未启动 8000 步正式训练、未写完整 Checkpoint；结果见 `training_configs/experiments/tomato_sharpa/flash/validation/b512_capacity_20261104.json`。π05 对照的 Batch512 未单独做本次 GPU 容量验收。

normal 数据快捷按钮会识别并直接应用真实 LeRobot 成员目录；成员与当前来源相同则保持封存顺序并复用现有统计。父目录不能作为单个 LeRobot 根：已配置集合的父目录会展开为原成员，其他父目录要求先识别并应用，未应用的发现结果不能启动任务。

### FLASH 统一多进程预读

使用 `openpi.training.flash_loader.PrefetchedBatches`：常驻 spawn CPU 进程数由 `num_workers` 控制（正式配方为 8），每 worker 预取 2 个小批任务，按原始 sample cursor 保序拼回全局 Batch。每 worker 最多保留 16 个视频解码器和 128 张缩放后图像；FFmpeg 单线程，加载进程不接触 GPU。窗口索引、视频时间对齐、图像缩放、Token、Normalization、历史和标签沿用原实现。FLASH（含所有独立选项组合与同数据 π05 对照）训练只使用多进程预读，要求 `num_workers>=1`；UI 和命令行都无需额外 export。已移除 legacy 训练分支、零 worker 回退和环境变量链路选择；即使启动环境残留 `FLASH_INPUT_PIPELINE=legacy`，也不会启用旧链路。UI 会记录固定的 multiprocess；零 worker 配置明确报错。评估和只读对比中的直接取批仅用于评估/数据一致性验证，不是训练回退。不会热切换已经运行的训练。

只读基准入口：`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= bash scripts/python.sh -m scripts.benchmark_flash_loader --output .cache/new_loader_benchmark.json --batch-size 256 --workers 8 --batches 3 --start-step 2800`。先比较相同窗口的新旧整批字节 Hash，再报告启动与后续批次耗时；并发训练会影响基准数值，不能直接当作端到端训练加速比。

更新代码后，新启动或恢复的 FLASH 任务统一使用预读，无需增加命令行参数。启动日志输出实际链路及 worker 数，UI 将实际 `FLASH_INPUT_PIPELINE` 记录在任务的 `training_environment` 中；每步日志与 W&B 继续记录 `input_pipeline`、`data_wait_seconds` 和 `seconds`。已有 UI 服务需在不影响其后台训练的前提下重启后才使用新代码；当前运行的训练不会改变。恢复时忽略历史 `training_code_sha256`，不再需要 `FLASH_ALLOW_INPUT_MIGRATION` 白名单；仍严格比较模型、算法资产、数据、随机种子、batch、优化器与调度合同。预读位置不替代已完成训练步数。CPU 一致性不代表多卡吞吐或真实训练验收完成。

2026-11-05 真实 normal480 / Batch256、8 worker 连续 8 批只读对比：旧链路平均取批 20.30 秒；新链路启动首批 50.55 秒，后 7 批平均等待 2.41 秒。含启动的 8 批等待合计 162.38 → 67.42 秒。全部图像/Token/历史/目标叶子的字节 Hash 相同，两轮共 11 批通过；结果 `training_configs/experiments/tomato_sharpa/flash/validation/prefetch_benchmark_20261105.json`。基准与原训练并发、固定旧链路先跑，不能把取批等待比当作 GPU 训练提速比。当前训练进程未切换；完整 GPU 续训还需在新保存点做实际验收，保留 Batch256 和 8000 步，不从 Step2000 回退重算当前未保存进度。

2026-11-05 经用户明确授权停止旧任务于已记录 Step2791，从只读 Step2000 恢复新版输入链路。791 次已执行但未保存的更新单独登记为重算，目标仍为 Step8000；原完整日志归档，活动曲线保留到 Step2000 后接续。UI 新任务 `ea7b2cecabbf48a69404cc02640c5a02` 已实际恢复模型与 Adam 并运行到 Step2023；取样起点为 2000×256，下一更新为2001。稳态更新约 4.42 秒、取批等待 0.43 秒，短区间实测端到端 4.88 秒/步；与原任务相同 Step2001～2023 的 Loss、FM、Consistency、Gradient Norm 日志最大差0，不等于逐参数bitwise复现。结果见 `training_configs/experiments/tomato_sharpa/flash/validation/prefetch_resume_step2000_20261105.json`。

## FLASH 独立动作表示与 T3 选项（不含 Train RTC）

### H6_12 新实验与消融

训练页默认打开 `tomato_fr3_sharpa_flash_fullft_v2`。在「02 数据与个人配置」选择数据集并应用，在「03 算法设置」选择专家和输出。新建 FLASH 采用 H6_12 和臂手分组平衡，初始各 0.5。论文组合再选 Mamba-3，勾选逐时间步归一化和相关高斯噪声。选择 π0.5 直接输出时隐藏这些多项式和损失设置。点击启动后仍由原队列准备统计、校验、等待 GPU。

| 表示 | 双臂 / 双手次数 | 专家张量（省略 batch） | 有效系数和相关矩阵维度 |
| --- | --- | --- | --- |
| U6 | 6 / 6 | 7 × 58 | 406 |
| H6_12 | 6 / 12 | 13 × 58 | 670 |
| U12 | 12 / 12 | 13 × 58 | 754 |

双臂取 `0:7` 和 `29:36`。H6_12 的 98 个臂部系数和 572 个手部系数按阶数优先、关节原顺序打包。84 个臂部高阶填充在专家输入、噪声、速度和每次 Euler 更新中保持为零。两组分别用 Legendre 基底拟合和重建。历史只有 8 帧，K12 欠定，沿用正则化最小二乘（λ=0.1）。边界投影只用于监督目标。推理调用 `model.sample_actions(rng, observation, history=history)`，输入实测历史 [B,8,58]，默认一步确定性重建 [B,50,58] 绝对动作。高阶拟合的历史外推和真实训练稳定性仍需关注。

选 `valid_mean` 对有效系数等权，配 U6 可复现旧损失。选 `group_balanced` 分别计算两组有效系数的 MSE 后加权，修改一项权重会自动补齐另一项。FM 和一致性均用所选聚合，日志输出两项损失、各自的臂手分量及 `total_loss`。总损失保持 FM 加 `consistency_weight` 倍一致性。比较 U6、H6_12、U12 时固定其他选项即可。

只改聚合或权重可沿用统计，另取实验名。切换表示时新建统计，禁止跨表示或跨损失恢复。FLASH manifest v4 绑定分组次数、布局、有效维数和掩码摘要。保留 v1 模板和个人配置的 U6 默认值。旧 v3 统计仅在 K=6、原数据及校验信息一致时按 U6 接受，缺少损失字段的旧训练按原均值恢复。旧目录或来源发生变化时另建实验，不覆盖原统计。

#### 命令行示例

GUI 无需额外命令。手动运行时，在仓库根目录设置 `FLASH_DATASET_ROOT` 为一个实际的 30 Hz LeRobot 数据目录。以下示例生成两份独立配置，采用三路、阶段指令、双臂 Delta、两项 T3 和 H6_12。也可以在 `values.update` 中指定 `flash_representation="U12"` 或 `flash_representation="U6", flash_loss_reduction="valid_mean"`，并更换实验及统计名。

```bash
export MODULE=training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v2
JAX_PLATFORMS=cpu bash scripts/python.sh - <<'PY'
import json, os
from scripts import training_ui_config as ui

module = os.environ["MODULE"]
root = os.environ["FLASH_DATASET_ROOT"]
for expert in ("transformer", "mamba"):
    name = f"flash_{expert}_h6_12_delta_t3"
    values = ui.defaults(module)["values"]
    values.update(dataset_root=root, sources=[root], network_architecture=expert,
                  action_semantics="delta", flash_timestamp=True, flash_correlation_beta=0.5,
                  asset_id=name, exp_name=name)
    ui.apply_overrides(ui.source_config(module), values)
    with open(expert + ".json", "x") as out:
        json.dump(dict(module=module, values=values), out)
PY
```

仅对新统计执行一次准备。下面的检查不启动训练。

```bash
for run in transformer.json mamba.json; do
  JAX_PLATFORMS=cpu bash scripts/python.sh -m scripts.compute_experiment_norm "$MODULE" --ui-run "$run"
  JAX_PLATFORMS=cpu bash scripts/python.sh -m scripts.run_training "$MODULE" --ui-run "$run" --check
done
```

手动启动绕过 GUI 排队。确认设备空闲后按需选一条，配方默认 FSDP8，实际 batch 需先验证显存。

```bash
bash scripts/python.sh -m scripts.run_training "$MODULE" --ui-run transformer.json --wandb-mode offline
bash scripts/python.sh -m scripts.run_training "$MODULE" --ui-run mamba.json --wandb-mode offline
```

### 组合选项

- **Absolute**：双臂和双手均为绝对关节目标；**Delta**：双臂目标减去当前实测关节状态，双手保持 Absolute。
- **逐时间步归一化**：按 54 点时域对双臂做 z-score；双手保持全局 quantile。Absolute 与 Delta 均可开启或关闭。
- **相关高斯噪声**：训练 source 系数的扰动采用相关高斯，GUI 开启默认 β=0.5；关闭采用原独立高斯。Absolute 与 Delta 均可开启或关闭，推理仍为确定性 NFE=1。
- **三路 / 四路当前帧图像**和**单一 / 阶段 Prompt**与上述三项独立。

动作表示 × 时域归一化 × 相关噪声共 8 种组合，均支持三路 / 四路和单一 / 阶段 Prompt。模型内部只在 Delta 模式减去当前 state，并在输出时加回；原始数据始终读取物理 Absolute，不在数据适配器重复做 Delta。关闭两个 T3 开关不会自动改变动作表示。54 点为目标 ticks -2..51，8 帧实测历史 -7..0 使用原 FLASH history fit 的虚拟 ticks -1..6，stride=1、RTC=0 不变。相关矩阵从所选动作表示和归一化后的训练历史系数估计，维度由有效系数数目确定。

未启用两项 T3 的 Absolute 使用原 FLASH 模型；其他组合使用带显式 `delta`、`timestamp`、`correlation_beta` 的扩展模型。Absolute 模式按当前 Prompt 的取样规则计算 quantile，确保只打开相关噪声时不同时改变归一化；Delta 的 quantile 使用种子固定、最多 20000 个均匀无放回训练窗口。时域均值和方差覆盖全部训练合法窗口，分组独立验证时不拟合留出源。算法资产版本 `flash-action-t3-time-v2` 显式绑定动作表示、归一化和噪声，无法跨组合复用统计或恢复优化器；GUI 修改后自动生成新的实验名和独立统计目录。不能复用 main 的 50×58 T3 统计。

新配置由用户选择来源，默认全部所选源参加训练，batch512、8000步、每2000步保存，评估属于训练内监测。GUI 选择并保存后无需额外命令行参数；CLI 可在配置中设置扩展模型的三个字段。新组合的软件检查不代表完整模型多卡显存、吞吐或实机验证完成。


### FLASH 的 Prompt 与三路 / 四路输入

多阶段 Prompt 自动启用阶段末帧保持，无需新增开关。按当前标注段的右开边界截断未来目标，缺少标注时按连续相同的 `task_index` 分段。若本阶段含当前帧还剩 20 帧，50 步目标取这 20 帧，再重复最后一个绝对动作 30 次，之后才计算双臂 Delta。FLASH 额外的末尾两个边界点同样保持，前两个上下文点和 8 帧实测历史不变。单一整体 Prompt 保留连续动作。

两种专家共享这套取样。多阶段 Absolute 分位数按合法训练窗口中各帧出现的次数计算，FLASH 用 54 点，π0.5 用 50 点。T3 时域统计及 π0.5 动作相关噪声使用保持后的目标。FLASH 相关噪声仍由归一化后的真实历史系数估计。多阶段输入契约新增 `hold_last_absolute_action_v1`，请使用新统计目录和新实验名。旧多阶段任务应使用原版本续训。

在训练页「03 算法设置」选择「单一整体 Prompt」或「多个阶段 Prompt」，以及三路 RGB 或增加 interaction 局部图的四路 RGB。适用于 FLASH 所有选项组合和同数据 π0.5 对照；单一模式使用填写的完整英文指令，切换到阶段模式后保留该文本。阶段模式按当前帧从每个源目录的 `annotations/subtasks/coarse/episode_*.json`（旧目录为 `annotations/episode_*.json`）读取指令，缺少该 episode 的标注时读取其 `task_index` 对应的 `meta/tasks.jsonl`。标注在初始化时解析并校验连续覆盖，不在每步重复读盘；不是按未来目标帧选择 Prompt。

三路为 cam0 主视角、cam2 左腕、cam1 右腕，四路增加 `observation.images.interaction`。FLASH 供数、进程缓存、模型输入规格、训练增强和推理均使用显式的 `image_keys`，局部图仅做颜色增强。存在 `observation.interaction_available` 时使用该可用性遮罩，否则按完整逐帧视频可用处理，不把定位质量 `interaction_valid` 误当作图像缺失。离线局部图可能使用未来标注，其结果仍为离线测试，不证明在线 ROI 或实机效果。

可以直接选择一个或多个普通 Sharpa 数据目录，无须额外命令行参数。GUI 切换输入会生成新的实验名和统计目录；`FlashInputView` 将 Prompt 模式与整体指令写入配置，FLASH manifest 将视图、Prompt、阶段标注内容摘要一起绑定到统计和恢复校验。使用旧版未记录这些输入的统计时须建立独立资产，不覆盖历史统计或跨输入恢复。54 点时域归一化、有效系数相关噪声和固定 RTC=0 保持不变，不复用 main 的训练权重或 T3 统计。

显存默认与 main 一致：`PREALLOCATE=true`、`MEM_FRACTION=0.90`，GUI 训练明确选择 CUDA，数据检查与加载 worker 使用 CPU。普通命令行初始化保留用户显式设置的显存环境值；GUI 启动使用统一固定值。预分配改变不代表四路大 batch 已完成显存容量或吞吐验收。

2026-12-02 从指定 13 个目录各取一条完整 episode，共 27139 帧；104 份原始输入文件通过 SHA256 核对。单一 / 阶段 Prompt × 三路 / 四路共四种组合的直接读取、worker 缓存、多进程取批与恢复位置均逐项一致；真实阶段四路样本通过 CPU 缩小模型更新、保存 / 恢复和 50×58 动作输出检查。具体来源、统计摘要与测试边界见 [抽样验证记录](training_configs/experiments/tomato_sharpa/flash/validation/inputs_20261202.json)。没有启动正式训练，没有加载 main 训练权重，也未进行完整模型 GPU 或实机验收。

2026-12-02 独立选项复核：在前述 13 条完整真实样本上完成全部 8 种动作表示 / T3 组合的统计与物理动作往返检查，最大往返误差约 1.2e-7 rad。Absolute / Delta 分别开启两项 T3、四路与阶段 Prompt 的真实样本通过 CPU 缩小模型更新及保存恢复；浏览器逐项核对 8 种最终配置，包含 Absolute + 两项 T3。结果见 [独立选项验证记录](training_configs/experiments/tomato_sharpa/flash/validation/independent_options_20261202.json)。该检查不等于完整模型 GPU 或正式训练完成。

Train RTC 支持边界：普通 π0.5 全参训练可设置 `rtc_max_delay=10`，表示训练时均匀采样 0–10 步干净动作前缀（含端点），30 Hz 下最大约 333 ms；不是每次固定 10 步。已用 horizon=50 / delay=10 的 CPU 缩小模型覆盖前后向、RTC 开关前后参数形状一致性及前 10 步精确锁定，并纳入统一检查。当前 FLASH（含所有动作表示与 T3 组合）及同数据对照入口仍限制 RTC=0；FLASH 系数空间的训练期 RTC 尚未实现，不能直接启用普通动作时间步的前缀掩码。

本轮明确采用 FLASH 训练期 RTC=0；后续如需实时动作接续，在部署端单独适配部署 RTC，本轮不修改部署代码，也不表示部署 RTC 已实现或验证。


## Transformer / Mamba 与 FLASH / π0.5 独立组合

`pi05-flash-mamba3` 在现有 Sharpa 全参入口增加「动作专家网络」和「模型预测格式」。网络、输出、Prompt、图像、动作表示及 T3 开关集中在独立的「03 算法设置」，「04 训练参数」仅放 batch、步数、学习率等。两个下拉框独立选择，支持 Transformer＋FLASH、Mamba-3＋FLASH、Transformer＋π0.5、Mamba-3＋π0.5。网络选项只替换动作专家；SigLIP/Gemma 视觉语言骨干仍为 Transformer。每种核心组合都支持三路 / 四路 RGB、单一 / 阶段 Prompt、双臂 Delta＋双手 Absolute / 全 Absolute，加上两项独立 T3 开关，共 128 种配置。默认仍为 Transformer＋FLASH；原同数据 π0.5 对照入口保留，其资产独立封存为 π0.5 格式，统计数值仍按同一批数据计算。

- FLASH 格式使用 7×58 或 13×58 系数、8 帧实测历史、54 点训练上下文、FM＋一致性损失、默认 NFE=1，重建输出 50×58 物理动作。两种网络均支持独立的时域归一化和有效系数相关噪声。Mamba 的条件压缩只计算一次，FM 和一致性共用条件，每次专家前向重新开始 SSM 状态。
- π0.5 格式直接预测 50×58 动作，采用原 π0.5 的高斯起点、Beta 时间采样及动作空间 Flow Matching，默认 10 次 Euler 去噪，无多项式拟合 / 一致性损失。Absolute / Delta 均支持全局 quantile 或双臂逐时间步 Z-score；双手始终保持全局 quantile。输出恢复到物理 Absolute，历史仅为 Delta 提供当前实测锚点。相关高斯噪声用于训练和推理的动作起点，采用 50×58 time-major 展平的 2900×2900 相关矩阵，β=0 时逐值保持原独立高斯。
- 四种组合使用同一原生 8/54 完整窗口采样和多进程缓存，统一取 ticks 0..49 的动作作为比较目标。π0.5 格式也沿用该窗口筛选，与普通训练入口的边界填充或窗口成员可能不同；这是共享数据的结构对照，不宣称复现其他实验的全部供数语义。

π0.5 的两项 T3 参照 `main@d662f01` 的 `delta_paper_stats.py` / `PaperNoise` 实现，并适配全 Absolute 和双臂 Delta；不继承 main 原入口固定 Delta 的限制。统计仅使用当前原生供数器的训练来源和合法窗口：50 个位置的总体均值/标准差用 float64 Welford 合并，相关性在归一化动作上中心化、单位对角并向单位阵收缩，最多均匀抽取 20000 个窗口，种子沿用 data_seed。Delta 的全局 quantile 覆盖全部合法动作窗口，Absolute 保持已有全局动作帧 quantile。两种格式的统计各自版本化并绑定归一化/划分摘要，切换格式或 T3 后需要新统计，不能复用此前 54 点 π0.5 兼容资产。统计在准备阶段写盘，模型初始化时加载为非训练设备缓冲，每步不重读文件；关闭相关噪声时不创建空设备矩阵，保证完整 checkpoint 可保存。Train RTC 在四种组合中保持 0，部署 RTC 仍留到部署端。此入口为 JAX 专用，不提供 PyTorch 模型加载。

Mamba 组件从 `pi05-mamba3@0117bb5bdc26874082cb462764131cfad037df7a` 定向移植，保留 4 层、512 宽、64 状态和上下文预算 44/16/4；不迁入该分支的供数器、RTC 或动作空间 T3。代码及许可证见 `third_party/mamba3`，wheel 包含许可证。新 Mamba 模型只严格加载 `pi05_base` 的 VLM 权重，压缩器和专家新初始化；统计缓冲不训练。模型更换后使用新实验、新资产及新优化器，不能直接恢复其他网络或输出格式的 checkpoint。

Manifest v3 及 v4 同时绑定网络 / 输出类型和既有数据、Prompt、图像及统计身份；完整训练恢复仍严格比较模型、随机种子、batch、优化器和调度。GUI 自动生成含网络和输出格式的新实验名 / 统计目录，无须额外 export。默认 8000 步、batch512、FSDP8 仍为配方设置，不代表新组合已完成该容量的 GPU 验收。本轮仅进行软件与 CPU 缩小模型验证，不自动开训或修改部署。

2026-12-02 初次组合实现验证（T3 扩展前）：分组回归及补测共覆盖 534 项非手工检查；32 种核心配置保存 / 重载及浏览器最终配置均通过。独立 SSD 递推覆盖 7 / 50 等长度和梯度，动作专家 FP32 / BF16 通过；VLM 单流加载布局与原 Transformer 前缀一致，四路图像及遮罩有效。对既有 13 源 / 27139 帧真实抽样，在四种架构输出组合 × Absolute / Delta 共 8 个场景完成 CPU 缩小模型更新、完整保存恢复及 50×58 输出；相同输入设置的首批摘要跨模型一致。具体数据与边界见 [组合验证记录](training_configs/experiments/tomato_sharpa/flash/validation/hybrid_20261202.json)。

2026-12-02 π0.5 T3 扩展验证：分组回归与补测覆盖 655 项唯一非手工检查（另排除 1 项手工检查）；128 种组合保存重载、π0.5 的 16 种网络 / 动作 / T3 组合更新与完整恢复均通过。数值检查覆盖双臂 std 下限、双手归一化、2900 维相关性、训练/推理共用先验、统计不使用留出来源以及资产混用拒绝。浏览器验证四种网络输出 × 两种动作共 8 个双 T3 场景、π0.5 两开关独立及格式切换保留状态；算法控件与 batch 等训练参数分区。13 源真实抽样在 Transformer / Mamba × Absolute / Delta 共 4 场景开启双 T3，完成 CPU 缩小模型更新、完整保存恢复后下一步逐项一致与 50×58 物理输出。配置、英文 Prompt 和统计摘要见 [π0.5 T3 样本记录](training_configs/experiments/tomato_sharpa/flash/validation/pi05_t3_20261202.json)。本轮未验证完整预训练模型的 GPU 容量 / 吞吐、正式训练收敛或实机。
