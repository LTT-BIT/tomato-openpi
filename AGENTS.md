# 本仓库开发约定

- 2026-12-12当前默认RECAP为v3：gamma=1−1/300折扣MC、v2训练折标准化/正则化/因果输入、episode五折OOF、一个整体标量Value结构；conditions-v3帧SHA cc70887248a02979773d4e09ac21c17c84503183e03eae320bcc2305e8507364。正式入口v3.json、policy_config.py、b32_s20000.json、scripts.recap_v3。v1/v2只供历史；v3原独立预警检验失败应保留，发布依据是后续增量检验通过。本轮只整理归档、CPU重发布到新目录核对帧SHA、提交并无强推地推送github与origin的franka-sharpa-recap，不合并。禁止打断正在运行的训练、同步覆盖运行快照、修改原始数据或既有产物；SHA复现不一致不得推送。

- 2026-12-10 d1bc748审阅后的最新修正：DAgger只能按每帧recorded_stage映射到示范阶段指令，禁止task_prompt回退；空阶段开头取首个有效阶段、中尾取前一阶段，标记stage_filled并始终无条件、排除百分位，动作及Value监督保留。集中缺失或跨不同阶段的空段暂停复核。Value改为episode级5折交叉拟合，每帧只能使用未训练过该episode的Head；外折不参与早停，折内另划验证episode，按验证Huber早停。训练batch约25%为human或human_start前5秒的策略帧，其他75%，不改变MC目标。评估按自然分布报告每折/合并的全局和接管附近MAE/RMSE、50帧成对残差std及0.0052/0.0155比值。五个Head均为同一个标量结构，不是身体部位模型或部署融合模型。策略保持全帧均匀采样；只做CPU验证，29单卡提取实测待之后另行安排。

- 2026-12-10 RECAP v2 最新要求覆盖下述旧 BCE/TD/known 门控规则：349 条、30Hz、原始数据只读；单个冻结 VLA 特征+state 的整体标量 Value Head，直接回归 gamma=1 的 episode MC 回报，无 BCE、无 bootstrap 刷新。N=50 仅用于 Advantage。策略监督只由 source_recap.action_mask 与 max_horizon 决定；示范/人工强制正，Retry/Roll 已有负窗口强制负；百分位只在 is_policy & action_valid 的剩余帧内排序，其余始终无条件。Early 默认 advantage，可选 unconditioned。checkpoint/data/crop/delta_v3/norm 复用 in_hand204_b_crop 的全量微调 15000；新 LoRA 适配器显式确定性初始化且初始增量为零，任何基础参数缺失或形状不符直接失败。仅 CPU smoke，不正式训练；GPU 验证只允许先报告后在29空闲单卡执行。所有派生结果写新版本目录。验证后中文提交推送 franka-sharpa-recap，不合并。

- 2026-12-09用户授权修复Return覆盖并提交推送，不启动正式训练。当前使用只读派生n-step TD：连续有效段内最多50步，在最后已观测有效状态bootstrap，真实终点才归零；同一整体标量Head的冻结预测向量每100步刷新，分类输出层进入Value阶段归零，保留质量隐藏特征。TD覆盖607752帧、负反馈19939/19962、正反馈129986/130210；旧MC列仅审计。正式Value训练效果、Advantage和策略容量仍需验收，原始数据/既有缓存只读。本地输入包仍未准备，不自动开训。

- 2026-12-09用户授权统一新版2秒标准LeRobot入口 `RECAP/local/2.0s/v1-20261209`，直接消费已存整体quality字段；经核验的独立缓存视图复用626481帧真实VLA特征，原缓存及数据只读。正式策略使用LocalRecapDataConfig和模型Advantage条件；单一标量Value Head，Unknown不作负样本。完成离线验证后中文提交推送franka-sharpa-recap，不启动正式训练；诊断Advantage禁止用于正式发布。

- 2026-12-08用户授权在`franka-sharpa-recap`开始RECAP训练开发。直接读取冻结`local01/v1-20261208`现有接管前0/人工纠偏1反馈，按UID/帧归并成整体行为质量目标，只使用一个标量Value Head，不扩展为四部位评价模型。Unknown不作负样本。V1/full/RECAP与原始数据均只读；Reward、Return及Advantage另存训练侧产物，方案见`training_configs/experiments/tomato_sharpa/recap/README.md`。当前不自动启动正式训练、不更新运行中的服务器共享checkout；验证后中文提交并推送对应GitHub分支。
- 同日用户继续授权实际VLA特征缓存、整体策略条件接入及离线链路仿真；本轮不启动正式训练、不修改原始数据。诊断样本缓存须明确标记范围，不能冒充全量缓存；原生策略正式入口使用模型Advantage，接管0/1直接条件只用于显式离线诊断。始终保持一个整体标量Value Head。

- 2026-11-20最新授权：本机将此分支整理为Sharpa番茄专用工程，统一按任务流程命名的入口和数据版本清单，移除Wuji/杯子/柠檬实验配置；验证后中文提交并推送GitHub。仅本机开发，禁止同步27/28共享checkout、冻结队列或部署；待训练结束后另行同步。旧数量命名模块只用于历史实验兼容，不再列入日常菜单。

- 2026-11-20本轮用户授权：将误放Memory分支的6项通用训练改动迁到204条subtask分支，去除历史视觉依赖，完成本机验证与中文提交推送；Memory恢复5b5c350后验证。禁止更新27/28正在训练的共享checkout或三路冻结队列，不重启服务、不启动新训练；main/Fovea/FLASH/Mamba分支不改。

- 本分支 `tomato-subtask-policy` 用于无 Agent 的整串番茄 A/B 训练；用户明确要求分支不使用 codex 前缀。在现有 `/home/user/tomato-openpi` 开发，27/28 共用 `/home/mengxiang/workspace/code/tomato-openpi-sharpa`，不另建 clone/worktree。本轮只准备、校验和同步，不启动正式训练，不改部署端。
- 用户已授权验证通过后自动中文提交并推送 GitHub 对应分支；本分支推送 `github/tomato-subtask-policy`，不强推。数据和权重不纳入 Git。
- 历史normal93实验固定 `records/normal93_20261109_selection.json`，已有配置、统计、数据和权重保留，不按目录扫描悄悄改变成员。
- 2026-11-11用户新规定：后续π₀.₅训练使用Agent冻结清单中的100条完整七阶段录制，全部100条参加动作训练，不留val/test，归一化重新覆盖全部100条。新增独立complete100 RGB+crop版本，不覆盖旧normal93，不复用93条统计；Agent的84/8/8划分不改。当前只做准备，不启动正式训练，不改部署。
- 本轮默认B主方案、A对照；使用scripts.tomato_ab_run显式check/start，默认只检查，不自动排队或开训。28 GPU被占用时继续完成CPU准备，不停止他人进程，不把CPU权重/图检查声称GPU显存验收。W&B默认offline并保留本地日志。
- 用户要求：每轮开发完成并验证后提交一次 Git，使用中文提交说明。
- 不新增开发日志或过程性文档；改动及验证结果写入 Git 提交说明，保留可核对的实验配置和真实结果记录。
- 训练版本必须记录数据来源、配置名称、实验名称、归一化统计和英文 prompt。
- 更新训练行为时同步维护根 README、多人开发文档或对应任务训练说明；区分准备完成、训练完成和实机验证。
- 只提交本轮及本任务相关内容，保留用户其他未提交修改；不把数据集、权重、密钥提交 Git。
- 训练日志同时保存到本地并启用 W&B；无法联网时明确采用 offline 模式，之后执行 sync。

- 番茄粗阶段当前采用四类动作与四种无标点 prompt 一一对应；两个 return 共用 `Right hand returns the held object to the right plate`。七阶段 PHASES 仅表达进度，不意味着七种不同指令。修改时需同时核对标注端 vocabulary、训练 ACTION_PROMPTS、token预算和阶段 Agent 输出，不能恢复第七段裸杆 prompt 特判。不要自动覆盖旧 checkpoint 或训练副本；新四类 Agent＋状态机属于另一个待实现实验。

- 用户已选27服务器承载本次训练；连接47.116.73.163端口27、mengxiang。27与28共用/mnt/data，修改工程会同步可见。UI和CLI通过training_environment统一固定JAX=cuda、PREALLOCATE=false、MEM_FRACTION=0.90，并经公共run-python预加载NCCL；UI本身与数据检查仍用CPU。本轮只配置并打开27训练UI，不启动训练。

- normal93 A/B现采用手臂14维Delta、手部44维Absolute，原始数据仍为绝对目标；使用独立_delta_30hz统计和_delta配置/实验名，不复用历史Absolute统计/checkpoint。训练数据及其余参数不变。

- 用户已要求部分对齐既有训练：normal93 A/B均为batch512、8000总步数、FSDP8；保留原学习率计划（warmup1000/decay_steps30000）、普通Delta与其统计，不迁移T3额外归一化或噪声。本轮只同步配置和UI，不开训。

- 2026-11-10用户授权阶段指令可控性与局部图充分离线测试，并明确GPU用28、不用27。B训练已完成，checkpoint7999只读。当前仅诊断，不改默认模型/部署、不连接机器人；93条全为训练数据，不能把本次探针结果称为独立泛化或闭环成功率。

- 2026-11-12：100条r11离线四视图通过全量传输哈希核验，使用独立 `scripts.tomato100_run` 配置28服务器；默认check、B主方案。保留不可变candidate数据manifest，通过哈希绑定的训练准备记录显式接纳已复核离线输入，不宣称独立语义100%或在线ROI验证。GPU目标batch容量仍待实测；不自动开训，不覆盖normal93。

- 2026-11-13用户要求：complete100四视图改为batch256、16000步、每4000完成步保存并保留checkpoint（4000/8000/12000/16000）；FSDP8及原学习率不变，实验名新增_b256_s16000_c4000。用户在28空闲后要求开训，执行默认B方案；旧“只准备不启动”是历史限制，本轮授权覆盖该限制。不启动A或修改normal93/部署。

- 2026-11-13用户授权：现在准备逐帧精确RGB缓存并验证吞吐；待本次4000步checkpoint完整落盘后，自动切换同一实验从4000步续训，恢复完整optimizer/step和既有采样位置。只允许哈希绑定且像素/向量/token等价的输入执行迁移，不修改原视频/数据/统计/训练超参数，不绕过其他复现检查；停止前核对原训练PID及独占GPU身份。允许本次专用checkpoint后自动接续，不能重复启动或自动启动A。

- 2026-11-16用户授权准备normal/full-block-more/subtask-roi的119条五阶段v3手中调整数据：在独立目录生成四视图B训练副本、完整来源校验、独立归一化和精确PIL缓存，配置沿用batch256/16000步/每4000保存。保留旧七阶段100条配置、统计及checkpoint，不修改原始数据。当前“开始操作”承接训练准备和同步，不等于另行授权自动启动新正式训练。

- 2026-11-16用户最新规定：本次in_hand119在27服务器通过训练UI手动启动，batch256/FSDP8保留，总30000步，每5000完成步保存且保留5000/10000/15000/20000/25000/30000，默认W&B offline。允许配置/同步/CPU检查和打开27 UI，不代用户点击启动。27/28共享工程与数据，复用119条已验证的统计和精确缓存，新实验名_s30000_c5000；旧100条实验不修改。

- 2026-11-20用户授权切回最新 `tomato-subtask-policy`，直接更新既有手中调整五阶段训练入口为normal全204条/588734帧（原119条加85条），不保留并行119源码配置，历史由Git与已完成checkpoint留存。27服务器、batch256/FSDP8、20000步、沿用每5000完成步保存、W&B offline；重新冻结全量来源并计算204条归一化与精确缓存，原始发布数据只读。仅完成准备、验证、中文提交推送同步及打开UI，由用户手动启动。已归档119权重不修改；共享工程未跟踪的data软链接保留。

- 2026-11-20用户授权在27当前204条四路训练正常完成后，自动排队启动204条原三路RGB＋相同subtask对照；其余batch256/FSDP8/20000步/每5000保存/offline沿用。原始数据及局部图均不得删除或改动。不得改变正在运行实验的代码指纹；新版本以Git归档生成的无.git冻结执行快照准备和运行（不是另建clone/worktree），共享checkout保持1826aeb。队列须绑定当前job/PID启动身份/GPU UUID及20000完整checkpoint；前序失败或停止时不启动，等待GPU释放。新的三路输入、统计、缓存和checkpoint独立命名，不从四路权重接续。

- 2026-11-21用户授权将27尚未启动的204条三路RGB＋subtask等待任务迁到空闲29直接训练。保留f4d9f16冻结执行快照及全部输入/统计/超参数，不同步本机新训练功能到共享checkout；确认29八卡与输入验收通过后取消27队列，独立启动29，禁止两边重复运行，27四路训练不中断，原始数据与局部图均只读保留。

- 2026-12-02用户确认209条示范＋DAgger BC首轮默认demo:bc=7:3，5:5作为对照，分组Loss权重默认均为1；比例允许在训练UI自由调整，改比例使用独立实验名。等数据处理与验收完成后再正式开训，本次不自动启动或排队，也不修改26/27/28/29运行中的共享代码。

- 2026-12-04用户确认本轮先接入convert_data_job-worker/main的新BC训练派生成品，固定30Hz；RECAP暂缓。默认209条示范:BC=7:3，5:5对照及UI自定义比例保留。原生母本只溯源，不直接作为本轮训练输入；数据到位并验收后再由用户启动，不自动训练或排队，不更新26/27/28/29运行中的共享checkout。

- 2026-12-10用户明确要求：训练工程放在本人home的workspace/code，确需冻结代码时放本人home的workspace/training_runtimes；禁止再把代码或权重放到/mnt/data/train_platform/runs临时任务目录。Sharpa权重统一保存/home/mengxiang/workspace/code/tomato-openpi-sharpa/checkpoints/<配置族>/<实验名>，与代码快照位置解耦；后续按既有OSS挂载归档流程校验归档，不能把另一个平台worker状态当作该流程的归档凭据。正在运行的代码和复现记录不得覆写；本轮1:1已完成与7:3运行中权重已同盘改名归位，旧运行路径通过兼容链接指向home，不能反向改回临时路径。
