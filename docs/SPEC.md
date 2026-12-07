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
