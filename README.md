> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Aquarium Coral Recall (`aquarium_coral_recall`)

海水活体珊瑚多路召回与濒危禁运履约联动引擎（纯 Python 3.11 标准库实现，零第三方依赖，纯后端 CLI + HTTP API）。

- **处理对象**：水族玩家珊瑚缸生物检索与物种保育证（CITES 附录 II）及极端气温禁发台账
- **输出产物**：校准多路融合可活运珊瑚池（Shippable Pool）与超温/无证禁售拦截单（Embargo Docket）

## 目录结构

```text
.
├── configs/reef_policy.json              # 默认温控、CITES、BM25+、稠密 ANN 与 RRF/IPS 参数
├── sample_data/
│   ├── coral_catalog.json                # 16 种 SPS/LPS/Soft 珊瑚物种、配额、水化需求与曝光位置
│   ├── cites_and_weather_windows.json    # CITES 附录 II 许可与半开气象走廊温窗
│   └── reef_queries_and_tanks.json       # 正常、寒潮/高温禁运、边界到期与淡水退化测试场景
├── src/aquarium_coral_recall/
│   ├── core/reef_sqlite.py               # SQLite WAL 状态库、原子 JSON 快照、只读目录回退
│   ├── reef_intent_parser/               # M1: 中英拉丁俗名词法解析与海水缸存活包络校验
│   ├── species_bm25_lane/                # M2: BM25+ 物种检索与政策哈希作用域缓存
│   ├── tank_compat_dense/                # M3: 11 维缸体水化稠密向量分桶 ANN 与稳定 Softmax
│   ├── cites_embargo_gate/               # M4: CITES 许可、半开温窗（<2C/>36C）与优先级裁决
│   ├── coral_rrf_calibrator/             # M5: 尺度不变 RRF + IPS 纠偏、LogSumExp 校准与安全指标
│   ├── live_freight_policy/              # M6: WAL 乐观锁政策发布与跨模块缓存失效联动
│   ├── reef_recall_journal/              # M7: 放行/拦截守恒审计台账与原子拦截单导出
│   ├── shipping_quota_hold/              # M8: 两阶段发运预占、共享许可配额池与逾期归还
│   ├── pipeline.py                       # 顶层流水线编排
│   ├── cli.py                            # CLI 入口（demo / degraded / query / policy-rollout / journal / hold）
│   └── server.py                         # 标准库 ThreadingHTTPServer 与纯函数路由器
├── docs/
│   └── SPEC.md                           # 数学公式、DAG 边界与接口契约
└── tests/                                # 9 个独立 unittest 测试文件（74 个测试用例）
```

## 快速运行

### 1. 运行全量单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. 运行 CLI 演示与退化校验

```bash
# 标准多路召回 + CITES/寒潮/高温拦截演示
PYTHONPATH=src python3 -m aquarium_coral_recall.cli demo

# 退化空相关集 + 乐观锁政策更新 + 跨模块缓存失效验证
PYTHONPATH=src python3 -m aquarium_coral_recall.cli degraded

# 单条活体珊瑚检索与路线门控
PYTHONPATH=src python3 -m aquarium_coral_recall.cli query \
  --q "Acropora tenuis 长枝 草莓蛋糕" \
  --corridor SZ-SH \
  --ship-ts 2026-12-05T14:00:00Z \
  --par 350 --salinity 35.0

# M8 两阶段发运预占：预留 3 只 Montipora（纯查询不占额，仅 hold 子命令写配额台账）
PYTHONPATH=src python3 -m aquarium_coral_recall.cli hold \
  --sku CORAL-MONTI-004 --qty 3 \
  --idempotency-key order-7788-1 --ttl 900
# 回执携带 voucher 预占凭证与 SKU/共享 CITES 许可两层剩余配额；确认发货：
PYTHONPATH=src python3 -m aquarium_coral_recall.cli confirm-hold \
  --hold-id HOLD-XXXX --voucher RHV1.HOLD-XXXX.xxxxxxxx
# 主动取消或扫描逾期未确认预占（名额自动归还两层配额池）
PYTHONPATH=src python3 -m aquarium_coral_recall.cli release-hold --hold-id HOLD-XXXX --voucher RHV1.xxxx
PYTHONPATH=src python3 -m aquarium_coral_recall.cli sweep-holds
PYTHONPATH=src python3 -m aquarium_coral_recall.cli quota-pools
```

### 3. 启动标准库 HTTP API 服务（宿主机端口 `18607`）

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18607/healthz
curl -s http://127.0.0.1:18607/routes
curl -s -X POST http://127.0.0.1:18607/api/v1/reef/demo | head -n 40

# M8 发运预占（同一 idempotency_key 重试不重复扣减，回执含 voucher 与剩余配额）
curl -s -X POST http://127.0.0.1:18607/api/v1/reef/holds \
  -H 'Content-Type: application/json' \
  -d '{"idempotency_key":"order-7788-1","sku_id":"CORAL-MONTI-004","quantity":3,"ttl_seconds":900}'
curl -s http://127.0.0.1:18607/api/v1/reef/quota-pools
curl -s -X POST http://127.0.0.1:18607/api/v1/reef/holds/sweep -d '{}'
```
