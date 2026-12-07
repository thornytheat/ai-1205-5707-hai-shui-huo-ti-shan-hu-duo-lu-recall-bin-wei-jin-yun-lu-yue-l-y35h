# 技术规格契约 · 海水活体珊瑚多路召回与濒危禁运履约联动引擎

## 1. 模块依赖有向无环图（DAG）

本系统采用严格无环的独立领域子包隔离架构，兄弟子包之间仅允许导入公开门面（`__init__.py`、`contracts.py`、`service.py`）：

```text
core.reef_sqlite  <-----------------------------------+
       ^                                              |
       |                                              v
reef_intent_parser.contracts                  cites_embargo_gate
   ^                    ^                             ^
   |                    |                             |
species_bm25_lane   tank_compat_dense                 |
   ^                                                  |
   +----------------> coral_rrf_calibrator <----------+
                             ^
                             |
                     reef_recall_journal
                             ^
                             |
                     live_freight_policy (驱动跨模块政策传播与缓存失效)
                             ^
                             |
                     shipping_quota_hold (M8: 两阶段预占，复用门控与 WAL 配额池)
                             ^
                             |
                   pipeline / cli / server
```

## 2. 核心数据契约与数学定义

### 2.1 双语词法与缸体水化契约 (`reef_intent_parser`)

- `TokenSpan(surface, normalized, start, end, kind)`：满足精确切片不变量 `raw_query[start:end] == surface`。
- `TankTelemetry`：包含 `par_umol`、`flow_index`、`alk_dkh`、`salinity_ppt`、`calcium_ppm`、`magnesium_ppm`、`nitrate_ppm`、`temp_c`、`experience_tier`、`route_corridor`、`ship_ts`。
- 存活包络校验：当 `salinity_ppt < 25.0` 或 `salinity_ppt > 40.0` 标记 `NON_MARINE_SALINITY`；当 `temp_c < 18.0` 或 `temp_c > 31.0` 标记 `TANK_TEMP_HAZARD`，并置 `is_marine_viable = False`。

### 2.2 BM25+ 物种检索 (`species_bm25_lane`)

- 平滑逆文档频率：
  $$\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
- BM25+ 词频项（下界偏移 $\delta = 1.0$）：
  $$S_{\text{BM25+}}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \left(\frac{\text{tf}(t,d)\,(k_1 + 1)}{\text{tf}(t,d) + k_1 (1 - b + b \cdot |d|/\text{avgdl})} + \delta\right) \cdot \text{boost}(t)$$
- 缓存键为 `(query_key, top_k, policy_hash, catalog_digest)`；`policy_hash` 变化时自动失效旧缓存。

### 2.3 11 维缸体稠密向量 ANN (`tank_compat_dense`)

- 特征向量 $v \in \mathbb{R}^{11}$ 覆盖 PAR、水流、KH 碱度、盐度、钙、镁、硝酸盐、水温、养护难度与珊瑚大类（SPS/LPS/SOFT）指示分量，经零范数保护后做 $L_2$ 单位化。
- 通过 3 组确定性超平面哈希将珊瑚分桶，查询时探测最近 `probe_buckets` 个桶并计算：
  $$\ell_i = 3.0 \cdot \langle \hat{q}, \hat{d}_i \rangle - \text{penalty}(d_i, \text{tank})$$
  再经温度缩放与最大值平移 Softmax 输出亲和度分布。

### 2.4 CITES 与路径温窗门控 (`cites_embargo_gate`)

- **半开区间语义**：所有 CITES 许可 `[valid_from, valid_until)` 与航路温窗 `[start_ts, end_ts)` 均遵循 `start_epoch <= ship_epoch < end_epoch`。
- **阻断条件**：
  - 附录 II 物种缺失许可或状态非 `ACTIVE`；
  - 发货时刻落于半开有效期之外；
  - 航路最低温 `< max(cold_floor_c, thermal_tolerance_min_c)` 或最高温 `> min(heat_ceiling_c, thermal_tolerance_max_c)`（默认全局寒潮红线 `< 2.0C`、高温红线 `> 36.0C`）；
  - `harvest_quota_remaining < min_quota_remaining` 或产地位于 `quarantined_origins`。
- **优先级裁决**：按 `(priority_rank, rule_code, detail)` 升序排序，`CITES_PERMIT_REVOKED(10) < CITES_PERMIT_MISSING(12) < CITES_WINDOW_INACTIVE(20) < THERMAL_COLD_SNAP(30) < THERMAL_HEAT_WAVE(32) < HARVEST_QUOTA_EXHAUSTED(40) < ORIGIN_QUARANTINE_HOLD(50)`，保证与规则评估顺序无关。

### 2.5 尺度不变 RRF + IPS 校准与安全评估 (`coral_rrf_calibrator`)

- **IPS 逆倾向加权**：
  $$p(\text{pos}) = \max(\text{clip\_min}, \text{pos}^{-\alpha}), \quad \widehat{\text{CTR}}_i = \min\left(2.0, \frac{\text{CTR}_i}{p(\text{pos}_i)}\right)$$
- **RRF 融合分数**：仅保留门控放行 SKU，按 BM25 秩次 $r_b$、稠密秩次 $r_d$、IPS 纠偏秩次 $r_p$ 融合：
  $$F_i = w_b \frac{1}{k + r_{b,i}} + w_d \frac{1}{k + r_{d,i}} + w_p \frac{1}{k + r_{p,i}}$$
- **稳定校准**：对 Logits 做 `m = max(finite)` 平移求 `LogSumExp` 与 `Softmax`，相对高精 `Decimal` 误差 `< 1e-6`；全 `-inf` 掩码安全返回 `0.0`。
- **安全 IR 指标**：`relevant_skus` 为空返回 `EMPTY_RELEVANT_SET`；有相关集但全被禁运拦截返回 `ALL_EMBARGOED_EMPTY_POOL`，零除零异常。

### 2.6 WAL 乐观锁政策与跨模块失效 (`live_freight_policy` & `reef_recall_journal`)

- `commit_policy_edition` 在 SQLite `BEGIN IMMEDIATE` 中核验 `expected_version == max(version)`，冲突抛 `StalePolicyVersionError`（HTTP `409`）。
- 窗口合并校验按分组键检测半开重叠 `max(s1, s2) < min(e1, e2)`，重叠抛 `PolicyWindowOverlapError`（HTTP `409`）。
- 每次提交生成新 `policy_hash`（16 位 SHA-256 摘要），同步驱逐 `species_bm25_lane`、`cites_embargo_gate`、`coral_rrf_calibrator` 缓存并将失效事件写入 `reef_recall_journal`。

## 3. HTTP 接口与错误码契约

| 路由 | 方法 | 说明 | 成功码 / 错误码 |
|---|---|---|---|
| `/healthz` | `GET` | 存活探针与当前 `policy_hash` | `200` |
| `/routes` | `GET` | 接口目录 | `200` |
| `/api/v1/reef/policy` | `GET` | 当前激活政策版本与参数 | `200` |
| `/api/v1/reef/journal` | `GET` | 近期拦截单与失效审计记录 | `200` |
| `/api/v1/reef/recall` | `POST` | 执行多路召回、门控与校准 | `200` / `400` / `422` |
| `/api/v1/reef/policy/rollout` | `POST` | 提交乐观锁政策更新并广播缓存失效 | `200` / `409` / `422` |
| `/api/v1/reef/demo` | `POST` | 执行标准样本组验收 | `200` |
| `/api/v1/reef/degraded` | `POST` | 执行退化空相关集与失效联动检查 | `200` |
| `/api/v1/reef/holds` | `POST` | 两阶段预占第一阶段：带幂等键预留 SKU 采捕配额与共享 CITES 许可配额 | `200` / `409` / `422` |
| `/api/v1/reef/holds/confirm` | `POST` | 发运确认：预占量转为确认消耗量 | `200` / `403` / `404` / `409` |
| `/api/v1/reef/holds/release` | `POST` | 主动释放预占并向两层配额池归还名额 | `200` / `403` / `404` / `409` |
| `/api/v1/reef/holds/sweep` | `POST` | 扫描逾期未确认预占并自动归还名额 | `200` |
| `/api/v1/reef/holds` | `GET` | 按生命周期状态列出预占台账 | `200` |
| `/api/v1/reef/holds/{hold_id}` | `GET` | 查询单笔预占凭证与当前剩余配额 | `200` / `404` |
| `/api/v1/reef/quota-pools` | `GET` | 列出全部 SKU 采捕池与共享 CITES 许可池余额 | `200` |

## 4. 两阶段发运预占配额契约 (`shipping_quota_hold`)

### 4.1 设计目标：让系统决定何时可对外承诺名额

- 纯多路召回（`/recall`）只读，不写入任何配额台账，避免"查到就占额度、纯查询挤掉真实发货单"。
- 只有显式调用预占接口才在 SQLite WAL 事务内预留名额；预留不等于发货，确认前额度可归还。
- 发运确认（`CONFIRMED`）才把预留量转为不可逆的确认消耗，保证"承诺的名额不会落空"。

### 4.2 两层配额池与守恒不变量

系统为每个 SKU 维护采捕配额池、为每张 CITES 许可维护共享许可池：

- SKU 池：`baseline_cap = harvest_quota_remaining`（目录台账）。
- 许可池：`baseline_cap = CitesPermitRecord.quota_cap`；多个 SKU 共用同一 `permit_id` 时累计放行量共享同一池，绝不超过许可总额。
- 任意时刻每个池满足：
  $$\text{available} = \text{baseline\_cap} - \text{held} - \text{confirmed} \ge 0$$
- 非 CITES 软体珊瑚（`cites_appendix == "NONE"`）只登记 SKU 池，不挂许可池。

### 4.3 预占生命周期状态机

```text
                 reserve (idempotency_key)
   (不存在) ───────────────────────────────▶ HOLD ──confirm──▶ CONFIRMED
                                              │                   (不可逆)
                                              ├──release──▶ RELEASED (归还 held)
                                              └──TTL 到期──▶ EXPIRED  (归还 held)
```

- 半开到期语义与许可/气象窗口一致：`expires_at <= now` 即逾期，`sweep` 或下次 `confirm` 时自动转 `EXPIRED` 并归还两层池的 `held`。
- 仅 `HOLD` 状态可 `confirm`/`release`；对 `CONFIRMED`/`RELEASED`/`EXPIRED` 重复操作抛 `HOLD_STATE_CONFLICT`（HTTP `409`）。

### 4.4 并发原子扣减

- `reserve_hold_atomically` 在单条 `BEGIN IMMEDIATE` 事务内依次校验 SKU 池与许可池的 `available >= quantity`，再插入预占行并对两个池执行 `held += quantity`，提交前任何一个池不足则整体回滚：
  - SKU 不足 → `HOLD_QUOTA_EXHAUSTED`；
  - 许可池不足 → `HOLD_PERMIT_POOL_EXHAUSTED`（含共享许可先于 SKU 耗尽的情形）。
- 多线程并发抢同一款珊瑚时，WAL 写锁串行化扣减，保证零超卖。

### 4.5 幂等重试与预占凭证

- 预占请求必须携带 `idempotency_key`，库内唯一约束 + 请求指纹（SKU、数量、走廊、发货时刻、TTL 的 SHA-256）双重判定：
  - 同键同指纹：直接回放原始回执（`idempotent_replay=true`），不重复扣减；
  - 同键异指纹：抛 `HOLD_IDEMPOTENCY_CONFLICT`（HTTP `409`）。
- 凭证 `voucher = "RHV1." + hold_id + "." + HMAC-SHA256(secret, hold_id|key|sku|permit|qty|expires_at)[:24]`，确认/释放时常量时间比对，伪造凭证返回 `HOLD_VOUCHER_INVALID`（HTTP `403`）。
- 合规前置：预占前复用 `cites_embargo_gate` 门控，被禁运（无证、超温、零配额、产地隔离）的 SKU 抛 `HOLD_SKU_EMBARGOED`，不产生任何台账变动。

### 4.6 错误码与 HTTP 映射

| 原因码 | 触发场景 | HTTP |
| --- | --- | --- |
| `HOLD_QUOTA_EXHAUSTED` | SKU 采捕配额不足以满足预占量 | `409` |
| `HOLD_PERMIT_POOL_EXHAUSTED` | 共享 CITES 许可池累计量将超过 `quota_cap` | `409` |
| `HOLD_SKU_EMBARGOED` | 目标 SKU 未通过 CITES/温窗门控 | `409` |
| `HOLD_IDEMPOTENCY_CONFLICT` | 幂等键复用但请求指纹不同 | `409` |
| `HOLD_STATE_CONFLICT` | 对非 `HOLD` 状态执行确认/释放 | `409` |
| `HOLD_VOUCHER_INVALID` | 凭证 HMAC 校验失败 | `403` |
| `HOLD_NOT_FOUND` | 预占 ID 或 SKU 不存在 | `404` |
| `HOLD_QUANTITY_INVALID` | 数量或 TTL 非正整数 | `422` |
