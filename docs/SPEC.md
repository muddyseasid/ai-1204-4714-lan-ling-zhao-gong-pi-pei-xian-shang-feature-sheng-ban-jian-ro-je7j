# 蓝领招工匹配线上特征升版兼容与冷启兜底引擎 — 架构与接口规范

## 1. 系统定位与依赖约束

- 运行时：Python 3.11 纯标准库（零第三方依赖），使用 SQLite WAL (`src/job_feat_compat/core/compat_ledger.py`) 持久化跨模块共享状态。
- 业务主对象：岗位候选人实时特征帧 → 双版特征对齐快照与冷启保底推荐单。
- 模块依赖关系为严格有向无环图（DAG），跨模块仅通过公开契约（`contracts.py`）、服务门面（`service.py`）或包导出（`__init__.py`）衔接：

```
worker_profile (M1)
  ├── version_bridge (M2) ──┐
  ├── leakage_shield (M3) ──┼──> missing_imputer (M4) ──> match_predictor (M5)
  │                         │                                    │
  └─────────────────────────┴────────────────────────────────────┴──> degrade_switch (M6) ──> parity_report (M7)
```

## 2. 持久化状态与跨模块版本传播（SQLite WAL）

`CompatLedger` 维护 5 张持久化表：
1. `schema_bridges`：保存 v1/v2 字段映射、换算规则、生效时间窗 `[effective_start, effective_end)`、配置摘要 `config_digest`、冲突状态（`ACTIVE` / `CONFLICT` / `RETIRED`）及乐观锁版本号 `lock_version`。
2. `historical_hire_events`：按 `(worker_id, applied_at)` 建索引的历史投递与录用流水，支撑 Point-in-Time 因果回溯。
3. `feature_frame_cache`：按 `(worker_id, job_id)` 缓存插补标准化后的特征向量，并携带 `bridge_version` 与 `config_digest`。
4. `degrade_switch_state`：按作用域保存当前降级模式（`FULL_MODEL` / `SKILL_RULE_FALLBACK` / `REGIONAL_URGENT_FLOOR`）、人工覆盖标记、缺失率与乐观锁版本号 `lock_version`。
5. `parity_audit_receipts`：持久化双版特征对齐快照、分数漂移、排序逆序数与空正样本安全统计审计单。

版本传播链路：
- `version_bridge` 升版映射或换算规则后，更新 `lock_version` 与 `config_digest` 并清理不匹配的缓存条目；
- `missing_imputer` 计算联合摘要 `SHA256(bridge_digest:imputer_digest)`，对版本或摘要不一致的缓存显式拒收并重算；
- `match_predictor` 在预测结果中透传 `bridge_version` 与 `config_digest`；
- `degrade_switch` 根据缺失率、OOD 拒识比例、特征源可用性或人工覆盖状态决策并落库；
- `parity_report` 汇总双版对齐快照与安全指标并落盘审计单。

## 3. CLI 子命令规范

入口：`PYTHONPATH=src python3 -m job_feat_compat.cli [--db PATH] [--policy PATH] <subcommand>`

| 子命令 | 用途 | 关键参数 |
|---|---|---|
| `demo` | 运行基线 v1/v2 双版对齐与全链路推荐演示 | 无 |
| `degraded` | 运行冷启缺失、异常值、OOD 拒识与空正样本降级演练 | 无 |
| `upgrade-bridge` | 升级或注册特征桥接规则（含重叠校验与乐观锁） | `--bridge-id`, `--wage-factor`, `--expected-lock`, `--effective-start`, `--effective-end` |
| `match` | 执行候选人-岗位匹配打分并输出保底推荐单 | `--input`, `--source-offline` |
| `toggle-degrade` | 使用乐观锁切换持久化降级开关状态 | `--mode`, `--expected-lock`, `--reason`, `--scope` |
| `parity` | 生成双版对齐审计单或列出已持久化审计单 | `--input`, `--list` |

## 4. HTTP API 规范

入口：`PYTHONPATH=src python3 -m job_feat_compat.server`（容器映射 `18214:8000`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 服务存活检查、当前降级态与桥接注册数量 |
| `GET` | `/routes` | 返回全部公开路由清单 |
| `GET` | `/api/bridges` | 查询所有特征版本桥接定义与冲突标记 |
| `POST` | `/api/bridges/upgrade` | 注册或乐观锁升级特征桥接（冲突或锁版本过期返回 HTTP 409） |
| `GET` | `/api/degrade` | 查询指定作用域当前降级开关态与锁版本号 |
| `POST` | `/api/degrade/toggle` | 乐观锁切换降级模式（陈旧版本返回 HTTP 409） |
| `POST` | `/api/match` | 执行双版特征对齐、校准打分与降级路由 |
| `POST` | `/api/parity` | 生成并持久化双版特征对齐审计单 |
| `GET` | `/api/parity/receipts` | 查询最近持久化的对齐审计单列表 |
