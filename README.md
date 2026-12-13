# CollegeMsg 社交网络链接预测与好友推荐

《社会计算》期末题目 5。任务是在截止时点已出现的用户中，推荐此前未联系的用户。以任意方向的第一条私信代表无向首次联系。项目包含五项结构特征、负采样与 LR/GBDT 融合、时间切分评估、逐列删除重拟合，以及进阶 B 和 C。

## 查看已有结果

CSV、JSON 和 PNG 可直接查看。表内比例多为 0–1 小数，以下百分数用于核对展示。长窗与七天窗有各自的预测期限。滚动、B 时序侧与 C 基线共享 W1–W4 的 LR-M5 结果。

| 实验 | 结果与来源 | 验收数字 |
| --- | --- | --- |
| 基础必做 | [数据](results/tables/table1_data.csv)、[快照与窗口](results/tables/table2_snapshots.csv)、[指标](results/tables/table3_metrics.csv)、[消融](results/tables/table4_ablations.csv)、[Katz](results/tables/table5_katz.csv)、[错例](results/tables/table6_errors.csv)、[结论](results/basic_findings.md) | 59,798 条清洗后事件、13,838 对首次联系。长窗测试 1,418,823 对候选、1,274 对正例，`lr_A` 宏 R@10 为 6.1327%。 |
| 七天滚动 | [四周指标](results/rolling_basic/confirmation/four_week_metrics.csv)、[配对比较](results/rolling_basic/confirmation/four_week_comparisons.csv)、[结论](results/rolling_basic/confirmation/rolling_findings.md) | W4 的 LR-M5 有 457 对池内正例、386 名召回用户、16,260 个名额、44 次方向性命中。 |
| 进阶 B 静态与时序 | [原始指标](results/advanced_b/metrics.csv)、[按折配对差](results/advanced_b/paired_deltas.csv)、[候选与共同用户诊断](results/advanced_b/diagnostics.csv)、[结论](results/advanced_b/findings.md) | 静态 20 行、时序 4 行，均为 `ready`。每折静态五种子取均值，减当折时序值，四折等权差为 +7.793925 个百分点。 |
| 进阶 C 冷启动与低度 | [覆盖](results/advanced_c/confirmation/table1_coverage.csv)、[分组基线](results/advanced_c/confirmation/table2_baseline.csv)、[时间特征对照](results/advanced_c/confirmation/table5_metrics.csv)、[锁定决策](results/advanced_c/confirmation/decision.json)、[结论](results/advanced_c/confirmation/advanced_c_findings.md) | W4 全部 664 对首次联系分为双端已知 457、单端已知 199、双端未知 8。保留 LR-M5，时间特征增量对照为 NA。 |
| C 补充排序 | [指标](results/advanced_c/ranking/metrics.csv)、[结论](results/advanced_c/ranking/findings.md) | W5–W7 为探索开发，W8 只结算 LR-M5。 |

AP 和 ROC-AUC 按无向候选对评估。宏 P@10 对有候选的用户平均，宏 R@10 对有池内正例的用户平均。同一正确无向对可产生两个方向性命中。

## 从原始数据重建

### 环境与数据

将提交包解压到独立目录。若需保留已有表图供比较，另建重建目录，仅带入 `src/`、`config*.json`、`requirements.txt` 和原始压缩包。后续命令从含 `config.json` 的目录运行。重建开始时 `data/processed/` 和 `results/` 尚未生成。已有产物时，部分入口会复用审计或拒绝覆盖。

冻结实验使用 **Python 3.12.16**，建议以相同版本重建。直接依赖版本见 [requirements.txt](requirements.txt)。基础切分使用 PCG64 种子 42，滚动与 C 模型和排序参数见各自配置，B 静态种子为 42–46。Windows PowerShell 示例支持中文与空格路径，将目录替换为实际解压位置。

```powershell
Set-Location -LiteralPath 'D:\实验复现\CollegeMsg 项目'
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

若本机 PowerShell 禁用激活脚本，跳过激活，将下列各处的 `python` 换成 `& '.\.venv\Scripts\python.exe'`。装依赖需能访问包索引，或使用已备好的对应平台 wheel。

输入是 `data/raw/CollegeMsg.txt.gz`，每行依次为发送者、接收者与 UTC Unix 秒。提交包若附原始压缩包，可直接核对 SHA-256。若未附，运行以下下载命令并记录实际下载日期。项目原始包的获取日期未记录。[Stanford SNAP 数据说明](https://snap.stanford.edu/data/CollegeMsg.html)

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest 'https://snap.stanford.edu/data/CollegeMsg.txt.gz' -OutFile 'data/raw/CollegeMsg.txt.gz'
Get-FileHash -Algorithm SHA256 -LiteralPath 'data/raw/CollegeMsg.txt.gz'
```

压缩包的预期 SHA-256 为 `50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa`。`prepare` 会按 [config.json](config.json) 同时校验压缩包和解压内容。解压出的文件无需手动放入项目。

### 1．长窗基础

```powershell
python -B -m src.prepare --config config.json
python -B -m src.split --config config.json
python -B -m src.features --config config.json
python -B -m src.train --config config.json
python -B -m src.validate --config config.json
python -B -m src.evaluate --config config.json
python -B -m src.analyze --config config.json
```

生成 `data/processed/`、`results/models/`、`results/evaluation/`、`results/tables/` 和 `results/figures/`。验证按未舍入 AP 选型，测试入口要求新的 `results/evaluation/`。分析入口读取冻结分数与名次。表 4 的消融差方向为完整模型减删列模型。

### 2．七天滚动

```powershell
python -B -m src.rolling_basic
python -B -m src.rolling_split
python -B -m src.rolling_features
python -B -m src.rolling_train
python -B -m src.rolling_evaluate
python -B -m src.rolling_diagnose
python -B -m src.rolling_confirm
```

读取基础的预处理表、模型冻结清单和指标表，生成 `results/rolling_basic/`。前三窗开发指标在 `development/`，CN=0 诊断在 `diagnostics/`，四周正式指标在 `confirmation/`。

### 3．进阶 C 主实验

```powershell
python -B -m src.advanced_c
python -B -m src.advanced_c_cohorts
python -B -m src.advanced_c_analysis
python -B -m src.advanced_c_temporal
python -B -m src.advanced_c_compare
python -B -m src.advanced_c_confirm
```

读取滚动候选、分数和名单，产出 `results/advanced_c/confirmation/`。表 5 包含 W4 冻结基线，表 6 与图 4 记录 W1–W3 的配对对照。用本节生成的末窗产物继续下一阶段。

### 4．进阶 B 静态与时序

```powershell
python -B -m src.advanced_b_protocol
python -B -m src.advanced_b_split
python -B -m src.advanced_b_static
python -B -m src.advanced_b_evaluate
python -B -m src.advanced_b_report
```

协议入口读取滚动清单以及 C 的 `confirmation_audit.json`、`decision.json` 和 `table1_coverage.csv`。静态阶段依次计算四折、每折五种子。评估与报告生成 `results/advanced_b/` 下的主指标、配对差、诊断与图。完整重建使用上面的默认命令。`advanced_b_static --pilot` 可作单个折和种子的试跑。

### 进阶 B 标签隔离验证

在项目根目录执行 `python -B -m src.advanced_b_verify_label_isolation`。这是基于合成小图的后补验证，只需已安装依赖和项目配置。它在两个临时目录独立训练和评分，仅交换一对正负结算标签，检查采样、模型参数、分数与 Top-10 顺序一致，再按名单手算方向性命中。另一个反例将留出区候选混入训练池，检查分区断言。通过时输出 JSON，`status` 为 `passed`，临时目录自动清理。

### 可选．进阶 C 召回损失分解

完成进阶 C 主实验后，从项目根目录运行：

```powershell
python -B -m src.advanced_c_decompose
```

入口复用 W1–W4 冻结 LR-M5 名单，分解池外、容量和排序损失。表、图和审计写入 `results/advanced_c/recall_decomposition/`。可用 `--output` 指定新的输出目录。W4 应复现 914 个池内端点、1,113 个已知用户真实联系端点和 44 次命中，覆盖调整宏 R@10 约为 4.25%。

### 可选．C 补充排序

完成滚动阶段后可单独运行 `python -B -m src.advanced_c_ranking`。配置为 `config.advanced_c_ranking.json`，输出位于 `results/advanced_c/ranking/`。W5–W8 位于长窗测试期内。

### 可选．长窗 Top-10 同分敏感性

完成长窗基础实验后，运行 `python -B -m src.tie_sensitivity`。入口用冻结分数、全候选和标签计算均匀随机打破第十名同分时的期望命中，并与正式哈希排序对照。表和审计写入 `results/tie_sensitivity/`。可用 `--output` 指定新的结果目录。

## 提交包与核验

- 代码包保留 `src/`、全部 `config*.json`、`requirements.txt` 和本 README。原始压缩包可以随包附上，也可用上面的 SNAP 地址重取。
- 保持相对目录结构。随包保留首页链接的最终表、结论、相关图表和审计。大体积特征、分数、名次、逐种子中间产物，以及经过处理的数据，都可按重建次序生成。精简包以源表核验为主，依赖未随包缓存的全链路指纹核验需用重建目录。
- 文件字节完整性使用 SHA-256。独立重建按窗口、模型和种子匹配，候选数、正例、用户分母、名额、命中与选型应精确一致。核心浮点指标比较使用绝对误差 `1e-8`，运行时间和登记时间单独记录。
- 随包的历史审计记录保留了生成当时的源码指纹。后续为 `src/features.py` 添加注释改变了文件的 SHA-256，旧滚动特征缓存会在进阶 B 的源码校验中被拒绝。运行完整验证时，请按第 1–4 节在新目录重建，生成与当前源码配套的中间产物。
- 报告与代码包分别整理，保留课程要求的学号、姓名、题目编号与文件名。

## 本机重建实测

在 Windows 11 的独立中文路径副本中，使用 Python 3.12.16、Intel Core Ultra 7 251HX（18 个逻辑处理器）和约 23.4 GiB 内存，从 SNAP 原始压缩包执行四个主阶段。数据下载副本通过压缩包 SHA-256 校验。依赖环境创建及安装用时约 51 秒，25 条主实验命令全部退出为 0，命令用时合计 **375.67 秒**。

| 阶段 | 命令数 | 阶段用时 | 阶段结束累计产物 |
| --- | --- | --- | --- |
| 长窗基础 | 7 | 39.12 秒 | 0.29 GiB |
| 七天滚动 | 7 | 64.51 秒 | 0.87 GiB |
| 进阶 C 主实验 | 6 | 52.93 秒 | 1.13 GiB |
| 进阶 B | 5 | 219.11 秒 | 2.16 GiB |

产物大小为 `data/processed/` 和 `results/` 的文件字节数之和，在各命令结束后测量。实际磁盘峰值还包含运行时临时文件、虚拟环境和日志。

两张预处理表与原数据统计表的 SHA-256 完全一致。按窗口、模型和种子核对的计数与决策字段全部一致，所核对核心浮点值的最大绝对差为 `1.11e-9`。长窗宏 R@10 为 **6.1327%**，进阶 B 四周等权差为 **+7.793925 个百分点**，W4 仍为 **457 对池内正例、386 名召回用户、44 次命中**。C 的 W5–W8 补充排序入口只做了文档与已有产物链接核对。此记录用于估算本机重建成本，教学平台上传限额以实际提交要求为准。

## 基础实现与产物说明

### 数据准备

数据准备仅使用标准库。

输入为 `data/raw/CollegeMsg.txt.gz`。每行依次为发送用户 ID、接收用户 ID 和 UTC Unix 秒。数据来自 Stanford SNAP 的 CollegeMsg（Tore Opsahl，UC Irvine）。[数据说明](https://snap.stanford.edu/data/CollegeMsg.html)

#### 数据准备输出

| 文件（均在 `data/processed/`） | 口径 |
|---|---|
| events.csv | sender、receiver、timestamp。按有向三元组去重，按时间稳定排序，同秒保留原输入顺序。 |
| first_contacts.csv | u、v、first_timestamp。每个无序对只占一行，u < v，时间取任一方向最早私信，按首次时间排列。 |
| excluded_rows.csv | 原始行号（从 1 起）和排除原因。记录空行、列数错误、整数或时间戳解析失败、自环与重复三元组。 |
| prepare_audit.json | 数据指纹、清洗计数、图规模、时间范围、输入顺序、Python 版本及与方案基准的差异。 |

官方文件预期有 59,835 条消息，去掉 37 条同秒同向重复记录后得到 59,798 条事件，涉及 1,899 个用户、20,296 个有向对、13,838 个无向对。UTC 时间跨度为 2004-04-15 14:56:01 至 2004-10-26 07:52:22。后续切分使用整数秒。若验收失败，命令返回非零状态；请查看审计文件中的 `baseline_differences` 以及排除行日志，先核对输入。

### 时间切分与样本

切点按无向用户对首次联系时间的 55%、70%、85% 分位秩确定。同秒首次联系归左段，新窗口从下一秒开始。以 [起点, 终点) 定义标签窗，快照仅含起点前已出现的用户和边。输出按无向键 `(u, v)` 升序排列。训练使用全部 1,093 个正例，并对本窗负例按规范键排序后用 PCG64（种子 42）均匀无放回抽取 5,465 对。验证和测试覆盖各自的全部候选。

切分输出位于 `data/processed/split/`，分为 `train/`、`validation/`、`test/`。NumPy 数组使用 `np.load(path, allow_pickle=False)` 打开。

| 文件 | 内容 |
|---|---|
| nodes.npy | 一维 int64 数组，升序用户 ID。节点的数组位置为固定图索引。 |
| edges.npy | 两列 int64 数组，快照的无向历史边，列值是原始用户 ID，u < v。 |
| candidates.npy | 两列 int64 数组，待提取特征的用户对。训练为抽样后清单，验证和测试为全量。 |
| labels.npy | 一维 uint8 数组，按候选行对齐，首次联系为 1，其余为 0。特征提取阶段只读取节点、边与候选文件。 |
| train/pool_indices.npy | 当前训练清单各行在训练完整候选池中的零基位置。 |
| split_audit.json | UTC 边界、快照规模、样本统计、版本、输入和输出的 SHA-256。 |

验证与测试分别保留 1,064,158 和 1,418,823 个候选。评估阶段在固定分数后按行关联标签。

### 结构特征

读取切分阶段导出的节点、历史边和候选对。每窗在对应的无向无权快照上计算五列，顺序为 `CN, Jaccard, AA, Katz, PPR`。候选行序继承 `split/<窗口>/candidates.npy`。特征阶段只读取图、候选和切分审计。

Katz 先用训练快照谱半径确定 β，再检查三张图的 βλ。PPR 使用 α=0.85，只向源点重启，沿无序对的两个方向取均值。Katz 和 PPR 的系数矩阵在各快照上分别做一次稀疏 LU 分解，按 64 个源点分块求解。跨连通分量的候选五列均为零。

`data/processed/features/` 内的 `train.npy`、`validation.npy`、`test.npy` 是 float64 特征矩阵。`features_audit.json` 保存列顺序、形状、谱半径、收敛检查、小图误差、概率质量误差及输入输出 SHA-256。后续用相同候选行序读取相应标签。

### 训练与消融准备

所有模型共用训练窗的 6,558 行（1,093 个正例、5,465 个负例）。训练入口核对候选、特征和标签指纹，只加载训练窗数据。LR A 使用原始特征，LR B 按方案做 log1p 变换，Katz 和 PPR 的尺度由各列训练正值的中位数决定。两套 LR 均按列标准化，每个消融版本用保留的四列重新拟合。GBDT 使用五项原始值。

`results/models/` 保存 13 个模型，包括 `lr_A.joblib`、`lr_B.joblib`、`gbdt.joblib` 和两族各五个 `lr_<族>_without_<列>.joblib`。`train_audit.json` 记录训练列的零值率、Katz/PPR 的正值分布、各模型变换规则、标准化参数、LR 收敛情况及 SHA-256。

后续对完整模型和消融使用相同的五列原始特征顺序。加载对应 joblib 模型，调用 `predict_proba(features)[:, 1]` 获得正类排序分数。LR 管线内部按模型定义选择列并应用训练时拟合的变换。验证选型使用两个完整 LR。

### 验证选型与冻结

程序核对模型、验证候选、特征和标签的指纹，仅给两个完整 LR 打分，按全候选未舍入 AP 选型。绝对差不超过 1e-12 时选 A。

`results/models/freeze_manifest.json` 同时保存验证日志和测试清单，包括 A/B 的 AP、样本计数、所选主模型、模型与训练审计的哈希、测试对照和消融组，以及前十排序与诊断规则。全量测试按清单核对模型指纹后评分。重跑验证沿用训练好的模型。

### 一次全量测试

入口核验冻结清单引用的配置、管线代码和上游审计指纹，沿用已冻结的完整模型和消融模型。先保存全量分数，再读取测试标签。完成结果写入 `results/evaluation/`，重现时在没有该目录的项目副本中运行。分析入口直接读取已保存的结果。

| 文件 | 内容 |
|---|---|
| `test_scores.npy` | float64 得分矩阵。行与 `split/test/candidates.npy` 对齐，列顺序见 `test_metrics.json` 的 `score_columns`。 |
| `top10.csv` | 每种方法按用户输出的前十名单，包含候选行（从零起）、名次（从一开始）、分数和标签。 |
| `primary_ranks.npy` | 主模型对所有候选的名次（从一开始），形状为候选数 × 2。两列分别是小 ID 用户和大 ID 用户视角。 |
| `test_metrics.json` | 完整精度的四项指标、命中数和分母、零分与截止名次并列统计，以及输出指纹。 |

AP 和 ROC-AUC 使用无序对的原始分数。两个方向的推荐按分数降序、规范对 SHA-256 升序、对方用户 ID 升序排序。Precision@10 在有候选的用户上宏平均，Recall@10 在有可预测正例的用户上宏平均。
