# Plan 7（统一五节旗舰版）：双层低空空域三维航路网格流量预测、大模型冲突诊断与动态走廊管控研究 —— 基于 FAA LAANC / TrajAir 实测基准与远程 RTX PRO 6000 (96GB) `Qwen/Qwen4-35B-A3B` QLoRA 微调及琴澳跨境迁移

> **主题来源：** 低空经济与城市空中交通（UTM / UAM）三维空域精细化治理（符合 CS482 自主选题条款：紧扣琴澳跨境低空经济现实痛点、100% 锚定公开可复核实测航空数据、学期内可完整交付）
> **建议文件名：** `CS482_GroupX_LowAltitudeAirspaceGrid.pdf`（正文严格控制在 **3.0–5.0 页 A4**，目标 **4.55–4.75 页**，单栏、11pt 字号、1.5 倍行距；封面、参考文献、独立贡献声明与 AI 使用声明不计入页数上限）
> **结构规范（统一五节架构，无 Phase A / Phase B 割裂）：** 严格遵循 CS482 [主项目要求](../../../../plans/00_project_requirements.md) 的标准 5 大章节（`1. Research Question`、`2. Data Collection and Preparation`、`3. Data Analysis`、`4. Method Evaluation`、`5. Results and Discussion`），**不设阶段 A / 阶段 B 拆分**；空间/面板计量推断、可解释梯度提升树（LightGBM + TreeSHAP）、三维时空图注意力网络（`3D ST-GATv2`）、时序基础模型（`Chronos-2`）、`DeBERTa-v3` / **`Qwen/Qwen4-35B-A3B`（35B MoE / 3B 激活）4-bit NF4 QLoRA 微调** 以及动态三维重路由优化直接有机融合于第 2–5 节同一证据链中。
> **算力与远程连接架构：** 本地环境（2 vCPU / CPU PyTorch）在 5 分钟内完成全套数据审计、三维体素化、空间/面板计量、LightGBM + TreeSHAP、最小代价动态重路由与单元测试；重度深度学习与 35B MoE 大模型微调运行于通过 **SSH 隧道 / Colab Local Runtime / Direct SSH `tmux` 连接的远程租用单张 NVIDIA RTX PRO 6000 Blackwell（96 GB GDDR7，`sm_120`，CUDA 12.8+）**。

---

### 📊 难度、数据完备度与成功率评估（距 `2026-12-15 23:59 UTC+8` 截止 5 天冲刺评估）

| 评估维度 | 评级 | 说明与关键工程保障 |
| --- | --- | --- |
| **数据获取与可核验性** | ★★☆☆☆ 中低（2/5） | 四层数据 100% 来自公开权威接口且附 `SHA-256` 冻结清单：① **FAA UAS Facility Maps (LAANC)** 官方 `30"×30"` 限高网格；② **FAA UAS Sightings** 全部 22 个公开季度无人机冲突/目击报告；③ **CMU AirLab `TrajAir`**（`KBTP` 111 天、`2,731,256` 条 1 Hz 三维航迹点 + 原始带时间戳 ADS-B + 5 分钟 ASOS 气象）；④ **琴澳（Hengqin–Macao）** 真实 OSM 建筑高度、`VMMC` 跑道保护面与 Open-Meteo 2024–2025 逐小时 `10m/100m` 风场 |
| **统一五节建模难度** | ★★★★☆ 中高（3.8/5） | 同时跨越空间统计（Moran's I / NB-GLM）、三维网格面板计量（Driscoll–Kraay 标准误）、三维图时空深度学习（`3D ST-GATv2` 5 种子 + 容量消融）、`Qwen/Qwen4-35B-A3B` 双任务 QLoRA 微调与三维网络流动态重路由；通过统一冻结切分与模块化契约消除跨范式口径不一致 |
| **远程 GPU 连接稳健性** | ★★☆☆☆ 低风险（2/5） | 针对 Colab 自带 GPU 连接受限场景，原生支持 **三种远程 RTX PRO 6000 (96GB) 接入模式**：① Colab *Connect to a local runtime* over SSH 端口转发（`start_colab_ssh_runtime.sh`）；② Colab CPU 页面通过 OpenSSH/Paramiko 远程派发；③ 终端直连 SSH `tmux` 防断线一键运行（`run_remote_gpu.sh --resume`） |
| **高质量按期交付把握** | **88%–94%** | 96 GB 显存运行 `Qwen/Qwen4-35B-A3B`（35B MoE / 3B 激活）4-bit NF4 QLoRA 配合 `max_memory={0: "81GiB", "cpu": "140GiB"}` 保护 `113.65 GB` 原始权重（含 41 GB 稀疏 PLE n-gram 表）及 `sm_120` `bf16` LoRA 自动回退，零 OOM 风险；报告构建器内置 `--require-gpu-results` 反伪造门禁与 Poppler 页数/排版自动审计 |

---

## 0. 选题合规性与科研技能把关要点（对应 [主项目要求](../../../../plans/00_project_requirements.md) 与 [评审报告](../../../../plans/00_review_report.md)）

| 科研技能把关项 | 避开的常见低空数据科学陷阱 | 本计划的硬性工程与统计规范 |
| --- | --- | --- |
| `scientific-critical-thinking` & 反数据伪造 | 因国内/澳门商业无人机机队轨迹闭源而编造仿真轨迹充当“实测真值”；或在未跑完 GPU 实验前硬编码虚假指标 | **零伪造铁律**：全部统计推断、机器学习与 DL/LLM 评估 100% 建立在 **美国 FAA 与 CMU `TrajAir` 真实公开航空/无人机基准** 之上；琴澳层严格定位为 **基于真实地理障碍物与真实 2024–2025 实测/再分析风场的双层治理规则迁移（Policy & Physical Transfer）**；`06_build_report.py --require-gpu-results` 强制校验远程 GPU 产物摘要 |
| `scikit-learn` & 时空防未来泄漏 | 随机打乱 1 Hz 轨迹点或 15 分钟窗口导致同一架次跨越训练/测试集；气象插值使用未来观测；文本分类把事后处置词留在输入造成同义反复泄漏 | `TrajAir` 严格按 **飞行自然日时序切分（`77 / 17 / 17` 天）** 并清除跨日边界滞后窗口；5 分钟 ASOS 气象采用向后 `merge_asof(..., direction="backward")`（严格 `<= t`）；FAA 季度报告按 **财年时序切分（`Train <= FY24_Q4`, `Val = FY25`, `Test = FY26`）**，风险预测任务严格遮蔽结果触发短语 |
| `statistical-analysis` & `statsmodels` | 忽略邻接网格空间自相关与多网格同期风场冲击；过度离散计数响应误用普通 OLS；不同样本子集间直接比较损失 | Layer 1 计算 **Global & Local Moran's I** 并采用 **负二项 / 二项 GLM（HC3 / 机场聚类稳健标准误）**；Layer 2 三维网格面板采用 **Poisson QMLE / 负二项面板回归 + Driscoll–Kraay / 时间聚类标准误**；模型对比在完全相同的 `Test` 窗口上执行 **HLN 修正 Diebold–Mariano 检验 + Holm 多重比较校正** 与按日分块自助法（Day-Block Bootstrap）95% CI |
| `shap` & 非因果表述 | 将观测数据的回归系数或 SHAP 值表述为“因果弹性”；SHAP 背景集混入测试集 | 统一采用 **条件关联与预测贡献** 措辞；TreeSHAP 背景集 **100% 抽自训练集**，显式声明对数/概率输出空间并校验可加性 |
| `transformers` & `Qwen4` / `Qwen3` 思考模式防坑 | `Qwen/Qwen4-35B-A3B`（`encoding_qwen4.py`，`tiktoken`）默认 `reasoning_effort="high"` 输出首 token `248068` `<think>`，使 `logit("YES") - logit("NO")` 退化失效；将原始 softmax 当作校准概率 | 统一在 `format_non_thinking_prompt` 中强制设置 **`reasoning_effort="off"`、`enable_thinking=False`、`preserve_thinking=False`**（并以单元测试断言首步无 `<think>` 劫持）；分类分数统一在 `Val` 集做 **Temperature Scaling** 校准并报告 10-bin **ECE** 与 Brier Score；分位数区间统一标注为 **名义 80% 区间（Nominal 80% PI）** 并报告经验覆盖率 |

---

## 1. 研究问题与意义（Section 1: Research Question）

### 1.1 问题背景与核心矛盾
随着物流配送、跨境巡检与城市空中交通（UAM / eVTOL）快速扩张，低空空域协调面临结构性瓶颈：以美国联邦航空局（FAA）低空授权与通知能力系统（**LAANC**，`0–400 ft AGL` 网格化限高图）为代表的 **第一层静态地理网格（Tier-1 Static Ceiling Grids）** 能在受控机场周边划定清晰的准入边界，但无法响应 **15 分钟尺度的阵风/侧风切变、走廊突发汇流与三维航迹交叉冲突**；反之，若缺乏机场净空静态网格约束而仅做自由航路重规划，又会在终端进近走廊引发严重侵入风险。

这一“静态净空保护 + 动态风敏三维航路网格”的双层治理需求在 **横琴粤澳深度合作区—澳门（琴澳，Hengqin–Macao）** 尤为突出：在仅约 `11 km × 9 km` 的紧凑滨海空域内，**澳门国际机场（`VMMC`，16/34 跑道）与外港直升机场** 的受控进离场扇区直接毗邻 **横琴口岸—莲花大桥—路氹城—澳科大/澳大横琴校区** 高密度跨境低空走廊，且受冬半年东北季风与夏半年台风阵风强烈调制。

### 1.2 主研究问题与可证伪假设（H1–H3）

**主研究问题（Main RQ）：** 在真实低空终端空域中，静态网格限高悬崖（Ceiling Cliffs）与三维走廊风场/滞后交通流如何关联低空冲突与拥堵风险？融合深度三维时空图注意力网络（`3D ST-GATv2`）、时序基础模型（`Chronos-2`）与经 4-bit QLoRA 微调的 35B MoE 大语言模型（`Qwen/Qwen4-35B-A3B`）能否比传统统计面板模型与树模型更准确且校准良好地预警下一 15 分钟三维航路网格流量与冲突风险，并支撑风险触发式动态三维重路由策略（进而迁移构建琴澳跨境低空双层网格治理蓝图）？

| 假设编号 | 可证伪科学假设（均接受零结果或反向结果） | 对应检验方法与评估准则 |
| --- | --- | --- |
| **H1（空间与面板关联假设）** | **H1a（静态网格层）：** 受控机场 LAANC 网格的限高阶跃梯度（`0 ft` 与 `200–400 ft` 邻接边界悬崖指数）及跑道进近走廊对齐度与严重无人机冲突上报率呈显著正相关；<br>**H1b（动态三维网格层）：** 在控制高度层与时段效应后，侧风/逆风切变、自身滞后占用量及邻格流入量与下一 15 分钟三维网格交通密度及近距冲突事件呈显著正相关 | Layer 1：Global/Local Moran's I + 负二项/二项 GLM（HC3 / 机场聚类稳健标准误）；<br>Layer 2：`351` 候选三维网格 × `15 min` 面板 Poisson QMLE / 负二项回归（Driscoll–Kraay 标准误） |
| **H2（跨范式预测与 35B MoE 大模型增益假设）** | 在严格按日/按财年无泄漏切分下，全局 `LightGBM` 与 `3D ST-GATv2`（5 随机种子，`1M` vs `10M` 容量消融）/ `Chronos-2` 在下一 15 分钟三维网格流量（Poisson Deviance / RMSE）与冲突风险（PR-AUC / ECE）预测上显著优于历史持续性与面板 GLM 基线；进一步融合经远程 RTX PRO 6000 4-bit QLoRA 微调的 **`Qwen/Qwen4-35B-A3B`** 战术空域简报风险表示与 `DeBERTa-v3` 文本特征，可在高密度活跃走廊窗口提供统计显著的冲突预警或校准增益 | `TrajAir` 独立测试集（最后 `17` 个活跃飞行日）与 `FAA` 独立测试集（`FY26 Q1–Q4`）：配对 HLN-DM 检验（Holm 校正）、Day-Block Bootstrap 95% CI、10-bin ECE 与名义 80% 区间经验覆盖率 |
| **H3（动态三维网格管控策略假设）** | 基于验证集调优阈值 $\tau^*$ 触发的 **预测式动态三维网格容量与最小代价横向/垂直分层重路由策略（Policy `P2`）**，相比无管控直飞（`P0`）与纯静态限高上限（`P1`），能在仅增加有限绕飞距离/延迟代价的前提下显著削减测试期预测冲突暴露，形成占优的冲突削减—运行效率 Pareto 前沿 | 独立测试集（`17` 天）三维走廊网络流回测：对比 `P0` vs `P1` vs `P2` 的近距冲突削减率（%）、平均附加航程（%）、垂直换层率与热点拥堵峰值降幅 |

- **核心受益者：** 民航与低空交通管理机构（如澳门民航局 AACM、横琴低空空域协同管理部门）、跨境无人机物流/巡检与 eVTOL 运营商、UTM 动态地理围栏与冲突解脱算法研发团队。
- **结论边界声明：** 本研究属于 **观测性空间计量、预测性时空建模与反事实策略仿真研究**，不宣称随机对照因果效应；明确披露有人轻型通航终端轨迹（`TrajAir`）向小型旋翼无人机/eVTOL 迁移的速度与机动尺度差异，所有结果仅供学术研究，不直接替代适航与空管运行规章。

---

## 2. 数据收集与准备（Section 2: Data Collection and Preparation）

### 2.1 四层公开权威数据源与 Day-1 完整性核查清单

| 数据层 | 数据集与公开权威来源 | 样本规模与空间/时间覆盖 | Day-1 自动化审计动作（`01_download_and_audit.py`） |
| --- | --- | --- | --- |
| **Layer 1A：官方无人机静态监管网格** | **US FAA UAS Facility Maps (`FAA_UAS_FacilityMap_Data`)** ArcGIS FeatureServer | 大匹兹堡受控终端网格（`KPIT` `872` 格 + `KAGC` `317` 格 = **`1,189` 个 `30"×30"` 网格**）+ 核心枢纽机场池 `FAA_HUB_AIRPORTS = ("PIT", "AGC", "MIA", "SAN", "JFK", "SFO", "BOS")` 及全美代表性多机场终端区（`~25,000+` 格，`0–400 ft AGL` 准入上限、`ARPT_COUNT` 多机场重叠度、空域等级） | 校验多边形闭合性、WGS84 坐标范围、`CEILING` 取值域（`0–400 ft`，步长 `50/100 ft`）及邻接边限高阶跃梯度 |
| **Layer 1B：官方无人机冲突与目击叙述** | **US FAA UAS Sightings Quarterly Reports**（FAA 官方公开的 **22 个季度 Excel 报告**） | 覆盖 `FY2020_Q1–FY2022_Q1`（9 季）与连续的 `FY23_Q4–FY26_Q4`（13 季），累计 **`~10,000+` 条真实空管/飞行员无人机目击与近距冲突报告** | 自动统一跨年度表头差异（`Day of Sighting` vs `Date`、`Summary` 编码清洗）；**在 `data_provenance.json` 中显式记录 FAA 官网未发布 `FY22_Q2–FY23_Q3`（6 个季度）的官方公开记录缺口**，绝不插补伪造 |
| **Layer 2：动态三维共享低空航迹与实测风场** | **CMU AirLab `TrajAir`**（Figshare `14866251`：`111_days.zip` + `weather_data.zip`） | 位于同一大匹兹堡区域的非塔台机场 **`KBTP`**（`40.7766°N, 79.9508°W`，海拔 `380.4 m`，跑道 `08/26` 真航向 `79.0°`），`2020-09-12` 至 `2021-04-27` 共 **`111` 个活跃飞行日**、**`2,731,256` 条 1 Hz 三维航迹点**，配对原始带精确日历时间戳 ADS-B CSV 与 5 分钟 ASOS 实测气象 | 核验原始 ADS-B `(Lat, Lon, Alt_ft)` 向跑道对齐局部笛卡尔坐标 `(x_km, y_km, z_agl_m)` 转换精度（与 `processed_data` 重叠场景误差 `< 50 m`），确认 100% 具备精确 UTC 日历时间戳 |
| **Layer 3：琴澳跨境真实空间与气象迁移层** | **OpenStreetMap + `VMMC`/直升机场净空保护区 + Open-Meteo Archive API** | 琴澳跨境研究框 `HENGQIN_MACAO_BBOX = (113.49°E, 22.09°N, 113.60°E, 22.22°N)`（投影至 `EPSG:32649` 米制坐标），H3 Resolution `8` 六边形网格（单格约 `0.74 km²`）× `3` 个超低空高度层（`0–60 m`, `60–120 m`, `120–300 m`），配对 **`2024-01-01` 至 `2025-12-31` 共 24 个月逐小时 `10m/100m` 风速、风向、阵风与降水** | 校验 `VMMC` 跑道 `16/34` 与外港直升机场净空扇区几何拓扑、跨境节点（横琴口岸、莲花大桥、路氹、澳科大、澳大横琴校区）坐标及 17,544 小时气象无缺失 |

### 2.2 集成于数据准备阶段的自然语言结构化抽取与大模型审计（NLP + `Qwen/Qwen4-35B-A3B` QLoRA in Section 2）
FAA 目击报告原始文本为非结构化空管简报（例如 `"PRELIM INFO FROM FAA OPS: PITTSBURGH, PA/UAS INCIDENT/1425E/PIT ATCT ADVISED PIPER PA28 REPORTED A WHITE QUAD-COPTER AT 1,200 FEET ON 3 MILE FINAL RUNWAY 28R. NO EVASIVE ACTION REPORTED."`），且公开版隐去了无人机精确经纬度。为在不伪造微观坐标的前提下实现严谨空间关联：
1. **确定性航空正则与机场锚定（`faa_text_parser.py`）：** 提取显式 3/4 字 FAA/ICAO 机场/塔台代码（如 `PIT ATCT` -> `KPIT`），若未提及则通过 `City + State` 在 `30 km` 半径内匹配 `FAA_UAS_FacilityMap_Data` 机场质心，将事件聚合关联至 **机场×季度（Airport-Quarter）** 与 **单起事件（Incident）** 层面的真实 LAANC 网格形态指标（零限高格占比 `zero_ceiling_share`、邻接格限高阶跃均值 `ceiling_cliff_index`、多机场交叠率）。
2. **多模型结构化冲突要素抽取基准（Deterministic Regex vs `DeBERTa-v3-base` 184M vs `Qwen/Qwen4-35B-A3B` QLoRA）：**
   - 从非结构化遮蔽事后结果文本 `masked_pre_outcome_text` 中抽取核心战术属性：① 报告高度与 `400 ft` 法定上限超限标识 `exceeds_400ft`；② 终端进近/五边走廊阶段标识 `is_approach_departure`；③ 近距威胁/规避机动严重冲突标识 `is_close_or_evasive`。
   - 在 **240 条分层独立核验金标准集（`faa_gold_audit_240.csv`：80 train / 80 val / 80 test）** 与 `FY26` 独立测试集上，定量对比确定性正则、`microsoft/deberta-v3-base`（`184M`）监督微调与远程 RTX PRO 6000 上 **`Qwen/Qwen4-35B-A3B`（35B MoE / 3B 激活，零样本与 QLoRA）** 的字段抽取宏平均 F1 与校准误差，将大模型直接服务于第 2 节高质量结构化特征构建。

### 2.3 `KBTP` 三维航路网格体素离散化与防地面杂波过滤（`Grid3DSpec` 硬契约）
针对 `TrajAir` 终端空域，对齐 FAA LAANC 网格面积尺度（`0.8 km × 0.8 km = 0.64 km²`），严格执行以下预注册三维体素规范（对应 `airspace_grid.config.GRID_3D_SPEC`）：
- **坐标原点与旋转轴：** 以 `KBTP_ORIGIN = (40.7766°N, -79.9508°W, 380.4 m)` 为原点，`X` 轴对齐 `08/26` 跑道真航向 `KBTP_RUNWAY_HEADING_DEG = 79.0°`，`Y` 轴垂直跑道指向左三边，`Z` 轴为相对机场标高的离地高度（AGL）。
- **三维网格边界与体素总数：**
  - 顺跑道向 `x_bounds_km = (-4.8, +5.6)`，`dx_km = 0.8 km` $\Rightarrow n_x = 13$ 列；
  - 垂直跑道向 `y_bounds_km = (-3.2, +4.0)`，`dy_km = 0.8 km` $\Rightarrow n_y = 9$ 行；
  - 垂直高度分层 `z_bands_m = ((50.0, 350.0), (350.0, 650.0), (650.0, 1200.0))` m AGL $\Rightarrow n_z = 3$ 层（分别对应超低空无人机/进近底层 `L1`、起落航线过渡层 `L2`、终端高空穿越层 `L3`）；
  - **候选三维网格总数：** $13 \times 9 \times 3 = \mathbf{351}$ 个三维体素（`total_candidate_cells == 351`）。
- **起飞离地与滑行杂波过滤：** 严格过滤 `z_agl < min_airborne_agl_m (50.0 m)` 或地速 `< min_airborne_speed_ms (15.0 m/s)` 的地面滑行/停机坪噪点；按间隔 `<= 15 s` 切分连续航迹段并重采样至均匀 `1 Hz`，防止停机坪静止点虚增冲突计数。
- **时间窗口与目标变量构造：** 在每日活跃运行窗口 `active_hours = (7, 21)`（当地时间 `07:00–21:00`）内按 `window_minutes = 15` 聚合为 $(g, t)$ 面板：
  - *连续流量目标* $Y_{\text{flow}}(g, t+1)$：下一 15 分钟进入体素 $g$ 的唯一航空器架次数与航空器-秒占用密度；
  - *二分类冲突/高密风险目标* $Y_{\text{risk}}(g, t+1) \in \{0, 1\}$：下一 15 分钟体素 $g$ 内是否发生多机同时占用或 1 Hz 最小三维间隔触发近距冲突代理事件（水平间距 $< 500\text{ m}$ 且垂直间距 $< 100\text{ m}$，或活跃走廊高密度突发拥堵）。

### 2.4 严格无泄漏时序切分与 `SHA-256` 数据冻结（`freeze.py`）
1. **Layer 2 (`TrajAir` 111 天按日严格时序切分，`TRAJAIR_SPLIT_COUNTS = (77, 17, 17)`)：**
   - **训练集（Train）：** 前 `77` 个活跃飞行日（70%）；
   - **验证与校准集（Val）：** 中间 `17` 个活跃飞行日（15%，用于超参数选择、早停、Temperature Scaling 概率校准、OOF 跨模态堆叠权重及动态管控阈值 $\tau^*$ 寻优）；
   - **独立测试集（Holdout Test）：** 最后 `17` 个活跃飞行日（15%，**仅在最终评估一次**）；
   - **跨日边界清洗（Boundary Purge）：** 任何跨越自然日分界线的航迹与 `2 小时（8 个窗口）` 历史回看滞后特征严格在日内截断，实现零跨集泄漏。
2. **Layer 1 (`FAA Sightings` 按财年严格时序切分，`FAA_SPLIT_QUARTERS`)：**
   - **训练集（Train）：** `<= FY24_Q4`；**验证集（Val）：** `FY25`（`FY25_Q1–Q4`）；**独立测试集（Test）：** `FY26`（`FY26_Q1–Q4`）。
3. **仅训练集拟合与加密冻结：** 所有连续特征标准化器、分位数分箱阈值与 SHAP 背景样本均仅在 `Train` 上拟合；全部冻结 Parquet 表与切分元数据写入 `data/frozen/FREEZE_MANIFEST.json` 并校验 `SHA-256` 摘要。

---

## 3. 数据分析与多范式建模（Section 3: Data Analysis — 无阶段拆分的四层递进架构）

### 3.1 Layer 1：静态监管网格空间自相关与冲突风险回归（检验 H1a，`layer1_faa_static.py`）
1. **LAANC 限高阶跃空间统计：** 在 `KPIT` + `KAGC`（`1,189` 格）及全美核心枢纽网格上构建 Queen 邻接空间权重矩阵 $W$，计算限高值与限高边界梯度（Ceiling-Cliff Index，$\max_{v \in \mathcal{N}(u)} |C_u - C_v|$）的 **Global Moran's I**（置换检验 999 次）与 **Local Moran's I (LISA)**，识别受控跑道延长线上的“零限高悬崖带”。
2. **冲突严重度与频次广义线性模型：**
   - 在机场×季度面板上拟合 **负二项回归（Negative Binomial GLM，带对数起降架次/网格规模暴露偏移项与机场聚类稳健标准误）**，检验 `ceiling_cliff_index`、`zero_ceiling_share` 与多机场重叠度对无人机冲突上报频次的条件关联；
   - 在单起事件层面上拟合 **Logit / 二项 GLM（HC3 稳健标准误）** 与校准 `LightGBM`，结合 `DeBERTa-v3-base` / `Qwen/Qwen4-35B-A3B` 抽取的走廊特征，量化进近五边走廊与限高悬崖区对严重近距冲突（规避机动 / `< 500 ft` 近距交会）的风险倍率（Odds Ratio 及 95% CI）。

### 3.2 Layer 2：三维航路网格时空计量、树模型、深度图网络与 `Qwen/Qwen4-35B-A3B` QLoRA 融合（检验 H1b、H2）
在同一冻结 `TrajAir` 三维网格面板（`Train 77d / Val 17d / Test 17d`）上，统一对比并融合五类建模范式：

| 模型层级 | 具体模型与参数配置 | 核心职责与科学设计要点 |
| --- | --- | --- |
| **1. 统计与面板计量基线** | 历史持续性（Persistence / 同钟点均值）+ **三维网格面板 Poisson QMLE / 负二项回归**（`layer2_econometrics.py`） | 纳入滞后占用、6-邻接水平/垂直邻格流入、跑道顺风/侧风分量（`|wind_cross|`, `wind_head`）、阵风切变、高度层与时段固定效应，采用 **Driscoll–Kraay / 时间聚类稳健标准误** 严谨检验 **H1b** |
| **2. 经典非线性表格 ML + 可解释性** | **全局 `LightGBM`**（`layer2_lgbm_shap.py`：Poisson 目标回归预测三维流量 + Isotonic/Platt 校准二分类器预测冲突/拥堵风险） | 捕捉风向转换、跑道方向切换与多高度层滞后流的非线性交互；使用 **100% 训练集背景样本的 TreeSHAP** 解析特征对预测风险的边际贡献 |
| **3. 三维时空图注意力网络（从零训练 DL）** | **`3D ST-GATv2`**（`dl/st_gat.py`：输入过去 `8` 个窗口 = `2 小时` 的三维邻接图序列，跑 **5 个随机种子 `42..46`**，配 **`~1.0M` vs `~10M` 参数容量消融**） | 在 `351` 候选（`344` 活跃）节点三维空间图（水平邻接 + `L1/L2/L3` 垂直换层边）上联合学习局部空域传播与时间注意力；同时输出点预测、冲突 logit 及 **Pinball Loss `q10 / q50 / q90` 名义 80% 预测区间** |
| **4. 预训练时序基础模型** | **`amazon/chronos-2`（`120M`）** / `chronos-bolt-base`（`dl/chronos_runner.py`） | 对高活跃核心走廊三维体素的流量时间序列执行零样本多步概率预测，检验通用时序基础模型在稀疏脉冲型低空航迹流量上的适用边界 |
| **5. 远程 RTX PRO 6000 旗舰 35B MoE 大模型微调与跨模态融合** | **`Qwen/Qwen4-35B-A3B`（`35B` MoE / `3B` 激活，`Qwen4MoeForConditionalGeneration`，零样本 vs 4-bit NF4 双重量化 QLoRA，`r=16, lora_alpha=32`）** + 验证集 **4-block OOF Stacking & Temperature Scaling**（`dl/qlora_llm.py`, `dl/fusion.py`） | 在活跃走廊窗口上，将严格 `<= t` 的三维局部网格态势、3 步流入趋势与 ASOS 风速/侧风跳变序列化为紧凑 **UTM 战术空域简报（`<= 320` tokens，强制 `reasoning_effort="off"`, `enable_thinking=False`）**；仅对主干文本投影层挂载 LoRA（排除 `visual`、`mtp`、3D `mlp.experts`、`indexer` 与 `hyper_connection`）；提取校准后的 `YES/NO` 对数几率风险评分，与 `LightGBM` 及 `3D ST-GATv2` 做样本外元融合以检验 **H2** |

### 3.3 Layer 3：风险触发式动态三维航路网格管控模型（检验 H3，`management.py`）
在独立测试集（`17` 天）的全部活跃三维航迹需求上，将三维网格抽象为有向时空走廊网络 $G = (\mathcal{V}_{3D}, \mathcal{E}_{3D})$，其中边代价由物理航程代价与预测冲突风险惩罚共同构成：
$$c_{u \to v}(t) = d_{u \to v} + \eta_{\text{vert}} \cdot \mathbb{I}(z_u \neq z_v) + \lambda \cdot \max\!\big(0,\; \hat{p}_{\text{risk}}(v, t+1) - \tau^*\big)$$
严格对比三种空域治理策略（其中触发阈值 $\tau^*$ 与风险权重 $\lambda$ **仅在 `Val` 17 天验证集上网格搜索确定**，杜绝测试集调参）：
1. **Baseline `P0`（Unmanaged Direct Routing）：** 航空器沿原始最短走廊进入目标网格，无动态限流或分层重路由；
2. **Policy `P1`（Static LAANC-Style Ceiling Cap）：** 仅施加固定高度上限与静态走廊容量截断，不随实时风切变与短期预测流量动态调整；
3. **Policy `P2`（Predictive Dynamic 3D Grid Management）：** 当融合模型校准预测冲突概率 $\hat{p}_{\text{risk}}(g, t+1) > \tau^*$ 或名义上分位负载 $\hat{q}_{90}(g, t+1) > C_g$ 时，自动将新进入需求沿最小代价路径横向分流至相邻低风险网格或垂直调度至相邻高度层（`L1 <-> L2 <-> L3`），绘制 **冲突暴露削减率（%）vs 平均附加航程/延迟（%）Pareto 前沿**。

### 3.4 Layer 4：琴澳（Hengqin–Macao）跨境低空走廊双层网格治理迁移（`hengqin_transfer.py`）
在 `HENGQIN_MACAO_BBOX`（`EPSG:32649`）上构建 **H3 Res-8（`~0.74 km²`）× 3 高度层（`0–60 m`, `60–120 m`, `120–300 m`）** 跨境三维网格，把经美国实测基准校准验证的双层治理规则迁移至琴澳真实地理与气象场：
- **Tier-1 静态净空与障碍物保护层：** 依据 `VMMC` 16/34 跑道进离场保护面、外港直升机场航道及 OSM 高层建筑包络线，生成琴澳版 LAANC 静态准入限高网格（识别路氹东侧与北安进近扇区的限高悬崖敏感带）；
- **Tier-2 季风自适应动态三维跨境走廊层：** 针对 **横琴口岸—莲花大桥—路氹医疗/文旅节点—澳科大/澳大横琴校区** 核心跨境走廊，输入 Open-Meteo `2024–2025` 真实冬季强东北季风与夏季阵风/台风外围风场，量化侧风切变触发的高度层单向分流（东行/西行分层隔离）与动态容量折减方案。

---

## 4. 方法评估、假设与不确定性（Section 4: Method Evaluation）

1. **多维样本外评估指标体系（`evaluation.py`）：**
   - **三维网格流量预测（回归）：** 原尺度 **Poisson Deviance**、**RMSE**、**MAE**（分别汇总全量候选窗口与高活跃走廊子集，防止大量空闲网格稀释峰值误差）；
   - **三维冲突/拥堵风险预警（分类与概率校准）：** **PR-AUC**（稀疏正样本首选核心指标）、**ROC-AUC**、**Brier Score** 以及 **10-bin 期望校准误差（ECE）**；
   - **不确定性量化：** `3D ST-GATv2` 与 `Chronos-2` 的 `q10–q90` 区间统一报告在 `Test` 集上的 **经验覆盖率（Empirical Coverage vs 80% Nominal）** 与平均区间宽度（Mean Interval Width）；
   - **NLP 结构化抽取与 FAA 风险分类：** `240` 条分层核验金标准集与 `FY26` 独立测试集上的字段级 **Macro-F1**、严重冲突 **PR-AUC** 与校准后 **ECE**。
2. **配对统计显著性与多重比较控制：**
   - 所有样本外指标均通过 **按飞行日分块自助法（Day-Block Bootstrap，1,000 次重抽样）** 报告 95% 置信区间，保留日内跨网格与跨时段相关结构；
   - 模型间逐窗口损失差异采用 **Harvey–Leybourne–Newbold (HLN) 修正 Diebold–Mariano 检验**，对多模型比较族统一执行 **Holm 逐步校正**，同时报告效应量（$\Delta\text{PR-AUC}$、$\Delta\text{Deviance}$）而不止于 $p$ 值。
3. **关键方法假设与诚实局限剖析：**
   - **有人通航向无人机/eVTOL 的物理尺度迁移边界：** `TrajAir` 记录的是 `KBTP` 终端区轻型有人飞机（巡航速度 `30–70 m/s`）的共享空域交互，其跑道走廊汇流、侧风漂移与三维间隔冲突物理机制与固定翼/复合翼 eVTOL 高度同构，但多旋翼小型物流无人机（`10–20 m/s`，`< 120 m AGL`）具有更小的转弯半径与更强的阵风敏感性——琴澳迁移章节通过速度/风速无量纲比（Wind-to-Airspeed Ratio）显式校准该尺度差异；
   - **FAA 目击报告观测选择偏差：** 空管与飞行员目击报告天然偏向能见度良好白昼及跑道进近航道，且 `FY22_Q2–FY23_Q3` 存在官方未发布缺口，因此仅作条件风险关联解读，不外推为全空域绝对无人机密度；
   - **零结果透明披露原则：** 若 `Qwen/Qwen4-35B-A3B` QLoRA 在结构化数值特征充足的窗口上相比 `LightGBM + 3D ST-GATv2` 边际增益有限或仅在风向突变子集有效，必须如实报告并分析原因。

---

## 5. 结果与讨论、远程 RTX PRO 6000 工程架构及报告规划（Section 5: Results and Discussion）

### 5.1 核心图表与正文 4.6 页篇幅预算（严格满足 CS482 3–5 页要求）

| 图表编号 | 呈现内容与信息密度设计（全部 300 DPI，字体清晰无重叠） | 对应研究问题 |
| --- | --- | --- |
| **Figure 1**（三联综合图） | **(a)** 大匹兹堡 `KPIT/KAGC` LAANC 静态限高悬崖（LISA 聚类）与进近走廊严重冲突风险分布；**(b)** `KBTP` `13×9×3` 三维航路网格航迹占用热力与侧风切变冲突热点；**(c)** 测试集动态三维网格管控 `P0 / P1 / P2` 的 **冲突削减率 vs 附加航程延迟 Pareto 前沿** | 直观回应 H1a、H1b 与 H3 |
| **Table 1**（统计推断与 NLP 结构化基准表） | Panel A：FAA `240` 条分层核验金标准集与 `FY26` 测试集上 Regex vs `DeBERTa-v3-base (184M)` vs `Qwen/Qwen4-35B-A3B (Zero-Shot & QLoRA)` 结构化抽取 F1 与风险预警对比；Panel B：Layer 1 限高悬崖 GLM 与 Layer 2 三维面板计量关键系数、稳健标准误及 95% CI（H1a/H1b） | 核心统计推断与 NLP 证据表（Sec. 2 & H1） |
| **Table 2**（跨范式预测与动态管控主基准表） | Panel A：`TrajAir` 17 天独立测试集上 Persistence、Panel GLM、`LightGBM`、`Chronos-2 (120M)`、`3D ST-GATv2 (1M vs 10M, 5 seeds)`、`Qwen/Qwen4-35B-A3B (Zero-Shot vs QLoRA)` 及 4-block `Val` OOF 跨模态融合的 Poisson Deviance、RMSE、PR-AUC、ECE、80% 区间覆盖率与 Holm 校正 HLN-DM $p$ 值（H2）；Panel B：`P0`、`P1` 与 `P2`（`P2-LGBM` / `P2-GPU`）动态三维分层重路由管控收益（H3） | 定量验证 H2 预测增益与 H3 管控收益 |
| **Figure 2**（可解释性、区间追踪与琴澳迁移三联图） | **(a)** `LightGBM` 训练集背景 TreeSHAP 重要性 + 可靠性校准曲线；**(b)** `3D ST-GATv2` / `Qwen/Qwen4-35B-A3B` 融合模型在高峰交通脉冲窗口的名义 80% 区间追踪；**(c)** **琴澳（Hengqin–Macao）H3 Res-8 三层低空网格治理蓝图**（`VMMC`/直升机场 Tier-1 静态限高保护面 + 横琴口岸—莲花大桥—路氹—大学园区在东北季风 vs 夏季阵风体制下的 Tier-2 动态分层走廊容量图） | 模型机制解释 + 琴澳落地政策建议 |

| CS482 标准正文章节（Arabic Pages `1–5`） | 目标页数 | 关键内容（无 Phase A/B 拆分，一气呵成） |
| --- | ---: | --- |
| **Cover Page**（Roman `i`，不计入页数上限） | *不计入* | 论文标题、全体组员姓名与学号（Names & Student IDs）、提交日期、学术研究非运行建议声明 |
| **1. Research Question** | `0.55` 页 | 低空静态限高与动态三维冲突协调矛盾、琴澳跨境应用动机、H1–H3 可证伪假设、受益者与非因果边界 |
| **2. Data Collection and Preparation** | `0.85` 页 | 四层公开权威数据审计（含 FAA 缺口透明说明）、`DeBERTa-v3` / `Qwen/Qwen4-35B-A3B` 文本结构化抽取（240 条核验金标准集）、`13×9×3=351` 三维体素化与离地过滤、按日/按财年防泄漏切分与 `SHA-256` 冻结 |
| **3. Data Analysis** | `1.20` 页 | Layer 1 限高悬崖 Moran's I & GLM；Layer 2 面板计量、`LightGBM`+SHAP、`3D ST-GATv2`（5 种子+容量消融）、`Chronos-2` 与 RTX PRO 6000 `Qwen/Qwen4-35B-A3B` QLoRA 跨模态融合；Layer 3 动态三维最小代价重路由；Layer 4 琴澳双层网格迁移 |
| **4. Method Evaluation** | `0.80` 页 | Poisson Deviance / PR-AUC / ECE / 名义 80% 覆盖率、Day-Block Bootstrap CI、HLN-DM + Holm 校正、Pareto 权衡、有人机向无人机尺度迁移假设与局限 |
| **5. Results and Discussion**（含 2 图 + 2 表） | `1.25` 页 | 图 1–2 与表 1–2 综合解读、逐条回答 H1–H3、琴澳双层三维低空走廊治理具体建议、未来 Remote-ID 实测扩展方向 |
| **正文合计（严格落在 `[3.0, 5.0]` 页硬区间内）** | **`4.65` 页** | 由 `06_build_report.py` 调用 `pdfinfo` / `pdftotext` 自动核验正文起止页码、无悬挂标题、无 LaTeX Overfull 警告 |
| **References, Contribution Statement & AI Declaration**（`R-1..R-2`） | *不计入* | 完整学术与数据源引用、每位组员具体职责贡献声明、AI 辅助工具与 RTX PRO 6000 `Qwen/Qwen4-35B-A3B` 验证核查声明 |

---

### 5.2 远程租用 NVIDIA RTX PRO 6000（96 GB GDDR7）+ Colab-SSH 工程架构规范

针对 Colab 免费/托管 GPU 连接不稳定、需通过 SSH 连接远程租用 **NVIDIA RTX PRO 6000 Blackwell（96 GB GDDR7，`sm_120`）** 的实际工作流，`plan_7_airspace_grid/` 采用零环境耦合设计：

1. **Blackwell `sm_120` 与显存自适应分档（`select_default_llm_for_vram`）：**
   - 启动脚本自动检测 GPU 架构与显存：检测到 Blackwell `sm_120` 时自动核验/安装 CUDA 12.8+ PyTorch（`cu128`）、`tiktoken`、`transformers>=5.26.0`（缺失 `qwen4_moe` 时自动升级 Hugging Face Git 主干）、`bitsandbytes>=0.45.5`、`peft`、`accelerate` 与 `chronos-forecasting`；
   - 显存 `>= 42 GB`（如 **RTX PRO 6000 96GB** / A100 80GB）默认锁定旗舰 **`Qwen/Qwen4-35B-A3B`（`35B` MoE / `3B` 激活，`Qwen4MoeForConditionalGeneration`，非门控 Apache-2.0 权重，配 `max_memory={0: "81GiB", "cpu": "140GiB"}` 保护 `113.65 GB` 原始权重与 `sm_120` `bf16` LoRA 无缝回退）**；`20–41 GB` 自动回退 `Qwen/Qwen3-14B`；`< 20 GB` 回退 `Qwen/Qwen3-8B`。
2. **三通道远程执行支持（彻底摆脱浏览器断线风险）：**
   - **通道 A（Colab Local Runtime over SSH Tunnel）：** 在远程 RTX PRO 6000 执行 `bash scripts/start_colab_ssh_runtime.sh`，一键启动允许 `https://colab.research.google.com` 跨域连接的 Jupyter WebSocket 服务并输出本地 SSH 隧道命令（`ssh -N -L 8888:127.0.0.1:8888 -p <PORT> <USER>@<HOST>`）与带 token URL，粘贴至 Colab *Connect to a local runtime* 即可交互运行 `notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb`；
   - **通道 B（Direct SSH `tmux` 防断线批处理）：** 在远程服务器直接运行 `bash scripts/run_remote_gpu.sh`，后台 `tmux` 执行 `scripts/05_dl_and_llm_gpu.py --allow-weight-download --resume`（每完成一个子模型/种子即时落盘 JSON checkpoint，支持断点续跑）并自动打包 `plan7_rtx_pro6000_outputs.tar.gz` 供 `scp` 回传；
   - **通道 C（Colab CPU -> Remote SSH 桥接）：** Notebook 内置可选 SSH 派发单元，即使仅打开普通 CPU Colab 页面也能通过 SSH 远程触发 RTX PRO 6000 训练并同步 `outputs/`。

### 5.3 代码仓库模块化契约（`plan_7_airspace_grid/`）

```text
plan_7_airspace_grid/
├── .gitignore                                      # 忽略原始大体积压缩包/模型权重，保留 data_provenance.json、frozen(<50MB)、outputs 与 PDF
├── pyproject.toml                                  # 独立 uv 环境（airspace_grid），本地轻量 pytorch-cpu 源 + 完整空间/计量/ML 栈
├── README.md                                       # 统一五节复现指南
├── REMOTE_GPU_SSH_GUIDE.md                         # RTX PRO 6000 Colab-SSH Local Runtime 与 Direct SSH tmux 操作手册
├── notebooks/
│   └── dl_llm_rtx_pro6000_colab_ssh.ipynb          # 零 google.colab 硬依赖的远程 RTX PRO 6000 实验 Notebook
├── src/airspace_grid/
│   ├── __init__.py                                 # 单线程 BLAS/OMP (OMP/OPENBLAS/MKL=1) 与 MPLBACKEND=Agg 确定性守卫
│   ├── config.py                                   # ProjectPaths, Grid3DSpec (13x9x3=351), KBTP/琴澳坐标常量, 时序切分与 SHA-256
│   ├── ingest/                                     # [Sec. 2] FAA UASFM, FAA Sightings (22季), TrajAir (111天), 琴澳 GIS/风场拉取与审计
│   ├── grid/                                       # [Sec. 2] 航空文本解析, KBTP 3D 体素化, 琴澳 H3 Res-8 三层网格与 SHA-256 冻结
│   ├── analysis/                                   # [Sec. 3] Layer 1 Moran's I/GLM, Layer 2 面板计量/LightGBM+SHAP, 动态重路由与琴澳迁移
│   │   └── dl/                                     # [Sec. 2 & 3] 3D ST-GATv2, Chronos-2, DeBERTa-v3 与 Qwen/Qwen4-35B-A3B QLoRA 及 OOF 融合
│   ├── evaluation.py                               # [Sec. 4] Deviance/RMSE, PR-AUC/ECE, 名义区间覆盖率, Day-Block Bootstrap, HLN-DM+Holm
│   ├── figures.py                                  # [Sec. 5] 300-DPI Figure 1 & Figure 2 生成器
│   └── report.py                                   # [Sec. 5] Table 1 & Table 2、统一五节 LaTeX 编译与页数/数值一致性自动门禁
├── scripts/
│   ├── 01_download_and_audit.py .. 06_build_report.py
│   ├── run_cpu_pipeline.py
│   ├── start_colab_ssh_runtime.sh
│   └── run_remote_gpu.sh
└── tests/
    ├── conftest.py                                 # 默认阻断非回环外网 socket.create_connection 的离线测试守卫与固定随机种子
    └── test_smoke.py .. test_figures_and_report.py
```

---

## 6. 团队角色分工与冲刺里程碑（至 `2026-12-15` 提交前）

| 角色 | 具体职责 | 可核查交付物 |
| --- | --- | --- |
| **成员 A（空域数据与三维网格工程）** | 拉取并审计 FAA LAANC、22 季 FAA Sightings、`TrajAir` 111 天航迹/ASOS 气象与琴澳 GIS/Open-Meteo 风场；完成 `13×9×3=351` 体素化与 `SHA-256` 冻结 | `data_provenance.json`、`FREEZE_MANIFEST.json`、Day-1 审计表 |
| **成员 B（空间统计与三维面板计量）** | Layer 1 LAANC 限高悬崖 Moran's I 与 NB/Logit GLM；Layer 2 三维面板 Poisson QMLE / NB（Driscoll–Kraay 标准误）与 HLN-DM + Holm 统计检验 | H1a/H1b 回归表、统计诊断与置信区间 |
| **成员 C（机器学习、动态重路由与琴澳迁移）** | 全局校准 `LightGBM` + 训练集 TreeSHAP；`P0/P1/P2` 动态三维重路由 Pareto 回测；琴澳 H3 Res-8 双层走廊季风敏感性映射 | Figure 1、Figure 2、Table 2 管控结果 |
| **成员 D（深度时空图网络与 RTX PRO 6000 `Qwen/Qwen4-35B-A3B` QLoRA）** | 通过 SSH 连接远程 RTX PRO 6000 (96GB) 完成 `DeBERTa-v3-base`、`3D ST-GATv2`（5 种子、`1M/10M`）、`Chronos-2` 与 `Qwen/Qwen4-35B-A3B` QLoRA 训练、校准及 OOF 融合 | GPU 预测/指标 JSON、显存与耗时审计日志、Table 1 & Table 2 |
| **全体成员（报告整合与独立复核）** | 撰写统一五节正文（严格 3–5 页）、逐项核对 PDF 数字与 `outputs/metrics/*.json` 完全一致、签署独立贡献声明与 AI 使用声明 | 最终提交包 `CS482_GroupX_LowAltitudeAirspaceGrid.pdf` |

## 7. 学术诚信、开源许可与 AI 使用声明规范
1. **数据与模型开源合规：** 严格遵循美国 FAA 公共领域数据条款、CMU AirLab `TrajAir`（Figshare CC-BY 4.0）、OpenStreetMap（ODbL）、Open-Meteo（CC-BY 4.0）以及 `Qwen/Qwen4-35B-A3B`（Apache-2.0）、`amazon/chronos-2`（Apache-2.0）、`microsoft/deberta-v3-base`（MIT）许可协议，在报告参考文献与 `data_provenance.json` 中完整标注检索日期、版本号与 `SHA-256` 校验值。
2. **AI 工具声明与独立核验（符合 CS482 第 5 条要求）：** 在报告末页独立 *AI Usage Declaration* 中明确区分：① **研究对象模型**（作为实验被评估方法的 `Qwen/Qwen4-35B-A3B`、`DeBERTa-v3-base` 与 `Chronos-2`）；② **研究辅助工具**（用于方案构思、代码脚手架调试与英文学术表达润色的 AI 编程助手），并说明所有数据清洗计数、统计检验 $p$ 值、模型指标与图表均由确定性脚本端到端复现并通过自动化单元测试独立核验。
