# 蓝领招工匹配线上特征升版兼容与冷启兜底引擎 — 工程深度与陷阱登记

- 项目标识：`job_feat_compat`
- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 交付形态：CLI/API（纯 Python 3.11 标准库 + SQLite WAL 持久化）
- 主业务对象：岗位候选人实时特征帧 → 双版特征对齐快照与冷启保底推荐单

## 功能模块

| 编号 | 模块 | 职责 | 核心文件 | 测试 |
|---|---|---|---|---|
| M1 | 候选人与岗位特征帧解析 (`worker_profile`) | 蓝领工种/持证/薪资/班次实时特征帧解析、异常值隔离与工种属性向量化 | `src/job_feat_compat/worker_profile/contracts.py`, `src/job_feat_compat/worker_profile/frame_encoder.py`, `src/job_feat_compat/worker_profile/service.py` | `tests/test_worker_profile.py` |
| M2 | 特征升版映射注册表 (`version_bridge`) | v1 旧版与 v2 新版字段双向桥接、生效时间窗重叠检测与乐观锁版本更新 | `src/job_feat_compat/version_bridge/contracts.py`, `src/job_feat_compat/version_bridge/schema_registry.py`, `src/job_feat_compat/version_bridge/service.py` | `tests/test_version_bridge.py` |
| M3 | 历史特征防穿越守卫 (`leakage_shield`) | 候选人投递/录用历史按请求时刻严格 Point-in-Time 回溯并拦截未来录用泄漏 | `src/job_feat_compat/leakage_shield/contracts.py`, `src/job_feat_compat/leakage_shield/pit_guard.py`, `src/job_feat_compat/leakage_shield/service.py` | `tests/test_leakage_shield.py` |
| M4 | 冷启插补与稳健标准化 (`missing_imputer`) | 新注册蓝领与冷启岗位分层分组中位数插补、Welford 标准化、零方差保护及摘要缓存失效 | `src/job_feat_compat/missing_imputer/contracts.py`, `src/job_feat_compat/missing_imputer/welford_imputer.py`, `src/job_feat_compat/missing_imputer/service.py` | `tests/test_missing_imputer.py` |
| M5 | 校准匹配打分器 (`match_predictor`) | 人岗双向匹配度打分、温度缩放降低 ECE、OOD 异常岗位拒识与单/批推理不变性 | `src/job_feat_compat/match_predictor/contracts.py`, `src/job_feat_compat/match_predictor/calibrated_scorer.py`, `src/job_feat_compat/match_predictor/service.py` | `tests/test_match_predictor.py` |
| M6 | 自动降级开关与兜底路由 (`degrade_switch`) | 缺失率/OOD 超限或特征源离线时三级自动降级、乐观锁人工切换与区域急招保底 | `src/job_feat_compat/degrade_switch/contracts.py`, `src/job_feat_compat/degrade_switch/fallback_router.py`, `src/job_feat_compat/degrade_switch/service.py` | `tests/test_degrade_switch.py` |
| M7 | 双版对齐审计与安全统计 (`parity_report`) | 线上双版对齐快照漂移核验、空正样本安全指标防 0/0 与冷启兜底推荐审计单持久化 | `src/job_feat_compat/parity_report/contracts.py`, `src/job_feat_compat/parity_report/snapshot_auditor.py`, `src/job_feat_compat/parity_report/service.py` | `tests/test_parity_report.py` |

## 陷阱登记

| 编号 | 陷阱说明 | 工程防护措施 | 处理位置 | 测试 |
|---|---|---|---|---|
| TRAP-25 | 特征版本桥接生效时间窗重叠导致线上路由歧义 | `SchemaBridgeEngine.find_overlaps` 对同版本对活跃规则执行区间交集检查，重叠时自动标记 `CONFLICT` 并输出重叠区间明细 | `src/job_feat_compat/version_bridge/schema_registry.py`, `src/job_feat_compat/version_bridge/service.py` | `tests/test_version_bridge.py::TestVersionBridge::test_trap_25_effective_window_overlap_marked_conflict` |
| TRAP-26 | 并发更新特征桥接规则或降级开关发生脏写覆盖 | SQLite WAL 中校验 `WHERE lock_version = ?` 原子递增，过期提交直接抛出 `OptimisticLockError` 并在 HTTP 层返回 409 | `src/job_feat_compat/core/compat_ledger.py`, `src/job_feat_compat/version_bridge/service.py`, `src/job_feat_compat/degrade_switch/service.py` | `tests/test_version_bridge.py::TestVersionBridge::test_trap_26_bridge_optimistic_lock_rejects_stale_update`, `tests/test_degrade_switch.py::TestDegradeSwitch::test_trap_26_switch_optimistic_lock_rejects_stale_toggle` |
| TRAP-32 | 大偏移量薪资序列方差灾难性相消与常数特征零方差除零 | 采用单遍 Welford 在线算法避免 `E[X^2]-E[X]^2` 数值漂移，标准差低于 `zero_variance_floor` 时显式归零并记录保护字段 | `src/job_feat_compat/missing_imputer/welford_imputer.py` | `tests/test_missing_imputer.py::TestMissingImputer::test_trap_32_welford_large_offset_and_zero_variance_guard` |
| TRAP-42 | 历史投递录用率误用未来事件或延迟录用时间戳造成标签穿越 | `PitLeakageGuard.aggregate_as_of` 严格校验 `applied_at <= request_time` 且 `hired_at <= request_time`，修改未来日志绝不改变当前快照 | `src/job_feat_compat/leakage_shield/pit_guard.py`, `src/job_feat_compat/leakage_shield/service.py` | `tests/test_leakage_shield.py::TestLeakageShield::test_trap_42_pit_blocks_future_events_and_late_hires` |
| TRAP-43 | 零匹配岗位或空正样本评测桶计算 Recall/F1/MRR 发生 0/0 崩溃 | `ParitySnapshotAuditor.evaluate_safe_metrics` 显式区分 `EMPTY_COHORT` 与 `EMPTY_POSITIVE_COHORT`，空正样本时安全返回 `None` 而不抛错 | `src/job_feat_compat/parity_report/snapshot_auditor.py` | `tests/test_parity_report.py::TestParityReport::test_trap_43_empty_positive_cohort_safe_metrics` |
| TRAP-44 | 过自信匹配概率 ECE 偏高且对分布外 OOD 异常岗位无拒识保护 | `CalibratedMatchScorer` 执行温度缩放降低 ECE，并对超界薪资、超远通勤距离与极端 z-score 触发 `ood_rejected=True` 与置信度截断 | `src/job_feat_compat/match_predictor/calibrated_scorer.py` | `tests/test_match_predictor.py::TestMatchPredictor::test_trap_44_temperature_scaling_ece_and_ood_rejection` |
| TRAP-53 | 拼批推理引入批内统计耦合导致单条与批量打分及排序不一致 | 推理器采用无状态逐样本固定参数计算与确定性排序键 `(ood_rejected, -prob, pair_id)`，保证单条、正序批、逆序批完全一致 | `src/job_feat_compat/match_predictor/calibrated_scorer.py`, `src/job_feat_compat/match_predictor/service.py` | `tests/test_match_predictor.py::TestMatchPredictor::test_trap_53_single_vs_batch_inference_invariance` |
| TRAP-54 | 特征桥接版本或插补配置变更后继续命中陈旧特征缓存 | 缓存表绑定 `bridge_version` 与联合 `config_digest`，升版或配置哈希变动时自动清理并拒收陈旧缓存条目、触发全量重算 | `src/job_feat_compat/missing_imputer/service.py`, `src/job_feat_compat/version_bridge/service.py` | `tests/test_missing_imputer.py::TestMissingImputer::test_trap_54_stale_cache_rejected_on_version_or_config_change` |
