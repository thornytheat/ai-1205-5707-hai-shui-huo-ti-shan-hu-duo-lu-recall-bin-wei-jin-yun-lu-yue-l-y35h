# 架构与核心设计 · Aquarium Coral Recall (`aquarium_coral_recall`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：面向海水珊瑚缸生物检索场景，串联双语物种词法解析、BM25+ 拉丁学名/俗名召回、11 维缸体水化/光照稠密向量分桶 ANN、CITES 附录 II 保育证与极端气温（`< 2.0C` / `> 36.0C`）半开区间禁发门控、尺度不变 RRF + IPS 曝光纠偏与数值稳定 Softmax 概率校准、SQLite WAL 乐观锁政策发布与跨模块缓存哈希失效。
- **业务场景**：珊瑚繁育农场、海水活体物流调度与水族玩家按缸体 PAR/KH/盐度检索适配活体珊瑚，同时确保无证、超配额或途经寒潮/高温走廊的 SKU 被自动拦截并落账。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `双语意图与缸体参数解析` | 解析中英俗名与拉丁学名并校验海水缸水化存活包络 | `src/aquarium_coral_recall/reef_intent_parser/species_lexer.py` `src/aquarium_coral_recall/reef_intent_parser/contracts.py` | `tests/test_reef_intent_parser.py` |
| `珊瑚物种 BM25+ 召回` | 按学名加权、别名扩展与政策哈希缓存检索候选珊瑚 | `src/aquarium_coral_recall/species_bm25_lane/coral_bm25.py` `src/aquarium_coral_recall/species_bm25_lane/contracts.py` | `tests/test_species_bm25_lane.py` |
| `缸体水化稠密 ANN 召回` | 在 11 维光照/水流/KH/盐度空间做多桶探测与 Softmax 亲和度打分 | `src/aquarium_coral_recall/tank_compat_dense/parameter_ann.py` `src/aquarium_coral_recall/tank_compat_dense/contracts.py` | `tests/test_tank_compat_dense.py` |
| `CITES 与极端气温禁运门控` | 校验附录 II 保育证半开有效期、配额及路径温窗并做规则优先级裁决 | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py` `src/aquarium_coral_recall/cites_embargo_gate/contracts.py` | `tests/test_cites_embargo_gate.py` |
| `尺度不变 RRF 与校准评估` | 对可活运珊瑚池执行 RRF + IPS 纠偏、稳定 LogSumExp 校准与安全 IR 评估 | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py` `src/aquarium_coral_recall/coral_rrf_calibrator/contracts.py` | `tests/test_coral_rrf_calibrator.py` |
| `活运政策 WAL 与失效传播` | 通过乐观锁提交温度/证照/权重版本并向 BM25、门控、校准器广播失效 | `src/aquarium_coral_recall/live_freight_policy/freight_wal.py` `src/aquarium_coral_recall/live_freight_policy/service.py` | `tests/test_live_freight_policy.py` |
| `禁运拦截台账与对账审计` | 核验放行+拦截守恒不变量并写入 SQLite WAL 与原子 JSON 拦截单 | `src/aquarium_coral_recall/reef_recall_journal/embargo_journal.py` `src/aquarium_coral_recall/reef_recall_journal/contracts.py` | `tests/test_reef_recall_journal.py` |
| `两阶段发运预占配额 (M8)` | 幂等预留 SKU 采捕与共享 CITES 许可两层配额，凭证化确认/释放，逾期自动归还 | `src/aquarium_coral_recall/shipping_quota_hold/service.py` `src/aquarium_coral_recall/shipping_quota_hold/hold_ledger.py` | `tests/test_shipping_quota_hold.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 同一珊瑚同时命中证照吊销、寒潮禁运、配额耗尽、产地隔离等多条规则：为每条规则分配显式数字优先级（`P10..P60`）并确定性排序，生成冲突裁决报告 | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py:176` | `tests/test_cites_embargo_gate.py::TestCitesEmbargoGate::test_rule_priority_order_invariant` |
| INV-02 | CITES 证照到期边界与相邻寒潮/解冻班次交接时刻 `12:00:00Z`：统一采用左闭右开半开区间 `start <= ts < end` 判定证照与气象走廊窗口 | `src/aquarium_coral_recall/cites_embargo_gate/embargo_filter.py:24` | `tests/test_cites_embargo_gate.py::TestCitesEmbargoGate::test_half_open_window_boundaries` |
| INV-03 | 同走廊或同证号发布两个时间重叠的温控/证照窗口版本：发布前按主键分组排序并检测 `max(s1, s2) < min(e1, e2)`，重叠即抛 `PolicyWindowOverlapError` | `src/aquarium_coral_recall/live_freight_policy/freight_wal.py:21` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_overlapping_policy_windows_detected` |
| INV-04 | 多操作员并发提交活运温度阈值或证照修订：在 SQLite `BEGIN IMMEDIATE` 事务中校验 `expected_version == max(version)`，陈旧版本拒收返回 409 | `src/aquarium_coral_recall/core/reef_sqlite.py:214` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_optimistic_lock_rejects_stale_rollout` |
| INV-05 | 校准 Logits 达 `±500` 或存在全 `-inf` 掩码行：`stabilized_logsumexp` 与 `stabilized_softmax` 减去有限最大值并安全兜底全 `-inf` 输入 | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:18` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_extreme_logits_logsumexp_softmax_stability` |
| INV-06 | 淡水误查或全池被寒潮/CITES 拦截后相关集或候选池为空：显式区分 `EMPTY_RELEVANT_SET`、`ALL_EMBARGOED_EMPTY_POOL` 与 `OK` 三态，安全返回 `0.0` | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:179` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_empty_relevant_and_embargoed_metrics_safe` |
| INV-07 | BM25 分数（0..30）与稠密余弦（-1..1）直接相加，高曝光低点击 SKU 霸占前排：基于严格秩次 RRF 融合 + IPS 逆倾向加权纠偏，单路常数倍缩放不改变融合排名与分数 | `src/aquarium_coral_recall/coral_rrf_calibrator/rrf_calibrator.py:70` | `tests/test_coral_rrf_calibrator.py::TestCoralRrfCalibrator::test_scale_invariant_fusion_and_ips_debiasing` |
| INV-08 | 热更新低温阈值或 BM25 词项权重后下游仍复用旧缓存结果：每次政策提交生成新 `policy_hash`，`rollout_policy` 同步驱逐并核验下游缓存键，不匹配即重算 | `src/aquarium_coral_recall/live_freight_policy/service.py:105` | `tests/test_live_freight_policy.py::TestLiveFreightPolicy::test_policy_hash_cache_invalidation_propagation` |
| INV-09 | 纯查询占额挤掉真实发货单 vs 发运才占额导致承诺落空：召回路径只读不碰配额台账，独立两阶段预占接口在 `HOLD` 预留、`CONFIRMED` 转消耗 | `src/aquarium_coral_recall/shipping_quota_hold/service.py:96` | `tests/test_e2e_pipeline.py::TestE2EPipeline::test_pure_recall_query_never_consumes_hold_quota` |
| INV-10 | 多单并发抢同款珊瑚超卖：单条 `BEGIN IMMEDIATE` 事务内原子完成 SKU 池与共享许可池余量校验和 `held` 扣减，不足即回滚 | `src/aquarium_coral_recall/core/reef_sqlite.py:603` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_sku_harvest_quota_cannot_be_oversold_under_concurrency` |
| INV-11 | 多种珊瑚共用一张 CITES 许可：许可池独立登记 `quota_cap`，跨 SKU 的预留/确认累计量永不超总额，释放与逾期按层归还 | `src/aquarium_coral_recall/shipping_quota_hold/service.py:67` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_shared_permit_pool_cumulative_release_cannot_exceed_cap` |
| INV-12 | 重试重复扣减、凭证伪造、预占逾期挂死：幂等键加请求指纹回放、HMAC-SHA256 凭证常量时间校验、半开 TTL 自动扫还 | `src/aquarium_coral_recall/shipping_quota_hold/hold_ledger.py:55` | `tests/test_shipping_quota_hold.py::TestShippingQuotaHoldService::test_overdue_holds_are_expired_and_quota_returned` |
