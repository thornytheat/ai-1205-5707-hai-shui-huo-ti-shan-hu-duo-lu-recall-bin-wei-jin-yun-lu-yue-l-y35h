# 系统设计文档 · 海水活体珊瑚多路召回与濒危禁运履约联动（`aquarium_coral_recall`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向海水珊瑚缸生物检索场景，串联双语物种词法解析、BM25+ 拉丁学名/俗名召回、11 维缸体水化/光照稠密向量分桶 ANN、CITES 附录 II 保育证与极端气温（`< 2.0C` / `> 36.0C`）半开区间禁发门控、尺度不变 RRF + IPS 曝光纠偏与数值稳定 Softmax 概率校准、SQLite WAL 乐观锁政策发布与跨模块缓存哈希失效。
- 使用者与场景：珊瑚繁育农场、海水活体物流调度与水族玩家按缸体 PAR/KH/盐度检索适配活体珊瑚，同时确保无证、超配额或途经寒潮/高温走廊的 SKU 被自动拦截并落账。
- **业务对象与输出**：对象：水族玩家珊瑚缸生物检索与物种保育证及极端气温禁发台账；结果：校准多路融合可活运珊瑚池与超温/无证禁售拦截单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 双语意图与缸体参数解析 | 解析中英俗名与拉丁学名并校验海水缸水化存活包络 | `POST /api/v1/reef/recall` | `src/aquarium_coral_recall/reef_intent_parser/species_lexer.py` `src/aquarium_coral_recall/reef_intent_parser/contracts.py` | `tests/test_reef_intent_parser.py` |
| 珊瑚物种 BM25+ 召回 | 按学名加权、别名扩展与政策哈希缓存检索候选珊瑚 | `POST /api/v1/reef/recall` | `src/aquarium_coral_recall/species_bm25_lane/coral_bm25.py` `src/aquarium_coral_recall/species_bm25_lane/contracts.py` | `tests/test_species_bm25_lane.py` |
| 缸体水化稠密 ANN 召回 | 在 11 维光照/水流/KH/盐度空间做多桶探测与 Softmax 亲和度打分 | `POST /api/v1/reef/recall` | `src/aquarium_coral_recall/tank_compat_dense/parameter_ann.py` `src/aquarium_coral_recall/tank_compat_dense/contracts.py` | `tests/test_tank_compat_dense.py` |
| CITES 与极端气温禁运门控 | 校验附录 II 保育证半开有效期、配额及路径温窗并做规则优先级裁决 | `POST /api/v1/reef/recall` | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py` `src/aquarium_coral_recall/cites_embargo_gate/contracts.py` | `tests/test_cites_embargo_gate.py` |
| 尺度不变 RRF 与校准评估 | 对可活运珊瑚池执行 RRF + IPS 纠偏、稳定 LogSumExp 校准与安全 IR 评估 | `POST /api/v1/reef/recall` | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py` `src/aquarium_coral_recall/coral_rrf_calibrator/contracts.py` | `tests/test_coral_rrf_calibrator.py` |
| 活运政策 WAL 与失效传播 | 通过乐观锁提交温度/证照/权重版本并向 BM25、门控、校准器广播失效 | `POST /api/v1/reef/policy/rollout` | `src/aquarium_coral_recall/live_freight_policy/freight_wal.py` `src/aquarium_coral_recall/live_freight_policy/service.py` | `tests/test_live_freight_policy.py` |
| 禁运拦截台账与对账审计 | 核验放行+拦截守恒不变量并写入 SQLite WAL 与原子 JSON 拦截单 | `GET /api/v1/reef/journal` | `src/aquarium_coral_recall/reef_recall_journal/embargo_journal.py` `src/aquarium_coral_recall/reef_recall_journal/contracts.py` | `tests/test_reef_recall_journal.py` |
| 两阶段发运预占配额 | 系统决定可承诺名额：幂等预留 SKU 采捕与共享 CITES 许可两层配额，确认转消耗、释放/逾期归还 | `POST /api/v1/reef/holds` | `src/aquarium_coral_recall/shipping_quota_hold/service.py` `src/aquarium_coral_recall/shipping_quota_hold/hold_ledger.py` | `tests/test_shipping_quota_hold.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 同一珊瑚同时命中证照吊销、寒潮禁运、配额耗尽、产地隔离等多条规则；直觉处理易导致：按循环书写顺序覆盖主原因码，打乱规则顺序导致拦截原因漂移 | 为每条规则分配显式数字优先级（`P10..P60`）并确定性排序，生成冲突裁决报告 | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py:176` | `tests/test_cites_embargo_gate.py::TestCitesEmbargoGate::test_rule_priority_order_invariant` |
| 半开时间与数值区间边界 | CITES 证照到期边界与相邻寒潮/解冻班次交接时刻 `12:00:00Z`；直觉处理易导致：使用闭区间 `<= end` 导致到期时刻仍误放行或相邻班次重复命中 | 统一采用左闭右开半开区间 `start <= ts < end` 判定证照与气象走廊窗口 | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py:24` | `tests/test_cites_embargo_gate.py::TestCitesEmbargoGate::test_half_open_window_boundaries` |
| 版本生效时间窗重叠控制 | 同走廊或同证号发布两个时间重叠的温控/证照窗口版本；直觉处理易导致：静默双写并在查询时随机命中一条 | 发布前按主键分组排序并检测 `max(s1, s2) < min(e1, e2)`，重叠即抛 `PolicyWindowOverlapError` | `src/aquarium_coral_recall/live_freight_policy/freight_wal.py:21` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_overlapping_policy_windows_detected` |
| 并发更新乐观锁冲突拦截 | 多操作员并发提交活运温度阈值或证照修订；直觉处理易导致：后提交请求无条件覆盖先提交的更新造成配置回退 | 在 SQLite `BEGIN IMMEDIATE` 事务中校验 `expected_version == max(version)`，陈旧版本拒收返回 409 | `src/aquarium_coral_recall/core/reef_sqlite.py:214` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_optimistic_lock_rejects_stale_rollout` |
| 极端得分数值溢出稳定性 | 校准 Logits 达 `±500` 或存在全 `-inf` 掩码行；直觉处理易导致：直接 `exp(x)` 触发 `OverflowError` 或产出 `inf`/`NaN` 概率 | `stabilized_logsumexp` 与 `stabilized_softmax` 减去有限最大值并安全兜底全 `-inf` 输入 | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:18` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_extreme_logits_logsumexp_softmax_stability` |
| 空集与零正样本安全评测 | 淡水误查或全池被寒潮/CITES 拦截后相关集或候选池为空；直觉处理易导致：`DCG / IDCG` 或 `hits / len(rel)` 发生除零崩溃，或误报 100% 召回 | 显式区分 `EMPTY_RELEVANT_SET`、`ALL_EMBARGOED_EMPTY_POOL` 与 `OK` 三态，安全返回 `0.0` | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:179` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_empty_relevant_and_embargoed_metrics_safe` |
| 多路异构分数融合与位置纠偏 | BM25 分数（0..30）与稠密余弦（-1..1）直接相加，高曝光低点击 SKU 霸占前排；直觉处理易导致：单路放大系数支配融合排序，头部曝光位偏置压制尾部高质珊瑚 | 基于严格秩次 RRF 融合 + IPS 逆倾向加权纠偏，单路常数倍缩放不改变融合排名与分数 | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:70` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_scale_invariant_fusion_and_ips_debiasing` |
| 版本与参数变更缓存自动失效 | 热更新低温阈值或 BM25 词项权重后下游仍复用旧缓存结果；直觉处理易导致：政策已切换但网关/BM25/校准器返回陈旧命中或过期放行决策 | 每次政策提交生成新 `policy_hash`，`rollout_policy` 同步驱逐并核验下游缓存键，不匹配即重算 | `src/aquarium_coral_recall/live_freight_policy/service.py:105` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_policy_hash_cache_invalidation_propagation` |
| 纯查询与预占占额混淆 | 召回接口若查到即扣额度，浏览型纯查询会挤掉真实发货单；若等发运才占额，提前承诺的名额又可能落空 | 召回只读不触碰配额台账；独立两阶段预占接口在 `HOLD` 阶段预留、`CONFIRMED` 阶段转消耗，由系统统一决定可承诺时机 | `src/aquarium_coral_recall/shipping_quota_hold/service.py:96` | `tests/test_e2e_pipeline.py::TestE2EPipeline::test_pure_recall_query_never_consumes_hold_quota` |
| 多单并发抢同款珊瑚超卖 | 并发请求各自先查后扣，检查与扣减非原子会导致累计预留突破采捕配额或许可总额 | 单条 `BEGIN IMMEDIATE` 事务内完成 SKU 池与共享许可池余量校验、预占行插入与 `held` 扣减，任一池不足整体回滚 | `src/aquarium_coral_recall/core/reef_sqlite.py:603` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_sku_harvest_quota_cannot_be_oversold_under_concurrency` |
| 重试重复扣减与凭证伪造 | 网络超时后客户端重试同一预占，朴素实现会二次扣额；明文凭证可被篡改冒用他人名额 | `idempotency_key` 唯一约束加请求指纹回放原回执；HMAC-SHA256 凭证常量时间校验，失败返回 `HOLD_VOUCHER_INVALID` | `src/aquarium_coral_recall/shipping_quota_hold/hold_ledger.py:55` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_idempotent_retry_never_double_debits` |
| 预占逾期不还造成名额挂死 | 买家下单预占后失联，名额长期冻结使后续真实订单无配额可用 | 半开到期判定 `expires_at <= now`，`sweep_expired` 与确认路径自动把逾期 `HOLD` 转 `EXPIRED` 并向两层池归还 `held` | `src/aquarium_coral_recall/shipping_quota_hold/service.py:213` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_overdue_holds_are_expired_and_quota_returned` |

## 4. 核心不变式与一致性约束

- **放行与拦截守恒**：任意一次召回与门控流水线中，`total_evaluated == pass_count + embargo_count`，且 `passable_sku_ids ∩ embargoed_sku_ids == ∅`。
- **概率校准守恒**：非空可活运珊瑚池的 `calibrated_prob` 全部有限非负，且求和等于 `1.0`（误差 `< 1e-6`）。
- **只读容器回退**：当工作目录不可写时，`resolve_state_dir` 自动回退至系统临时目录初始化 SQLite WAL 与原子 JSON 拦截单。
- **两层配额非负守恒**：每个 SKU 池与共享 CITES 许可池恒满足 `available = baseline_cap - held - confirmed >= 0`；多种珊瑚共用一张许可时，两池的 `held + confirmed` 累计放行量不得超过各自 `baseline_cap`。
- **预占状态机单向**：`HOLD` 仅能流向 `CONFIRMED` / `RELEASED` / `EXPIRED` 三态之一，且每笔预占最多扣减一次、最多归还一次；确认后的消耗不可逆。
- **纯查询零占额**：`/api/v1/reef/recall` 及 demo/degraded 路径不写入 `quota_pools` 与 `shipping_holds`，前后配额池快照完全一致。

## 5. 运行边界与非目标范围

- 当前版本基于本地离线标准库与预置 16 种代表性 SPS/LPS/Soft 珊瑚台账执行确定性推理与合规验证，不连接外部实时气象预报或海关 CITES 在线审批网关。
