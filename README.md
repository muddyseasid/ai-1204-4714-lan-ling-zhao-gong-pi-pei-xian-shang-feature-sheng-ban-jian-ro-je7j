> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 蓝领招工匹配线上特征升版兼容与冷启兜底引擎 (`job_feat_compat`)

面向蓝领招工搜索与推荐场景的纯 Python 3.11 标准库特征兼容、冷启兜底与双版对齐审计引擎。输入为岗位与候选人实时特征帧（v1 旧版字段与 v2 新版字段），输出为双版特征对齐快照、校准人岗匹配分以及冷启保底推荐单。

## 核心能力

- **实时特征解析与异常隔离**（`worker_profile`）：工种/持证/班次/薪资多格式规范化、NaN/负值/越界隔离与能力向量编码。
- **特征升版桥接与乐观锁**（`version_bridge`）：v1/v2 字段映射与换算规则持久化、生效窗重叠检测与冲突标记、基于版本号的乐观锁防覆盖。
- **Point-in-Time 防特征穿越**（`leakage_shield`）：候选人历史投递/录用率严格按请求时刻截断，拦截未来事件与延迟录用结果泄漏。
- **冷启插补与 Welford 标准化**（`missing_imputer`）：分层分组中位数插补、大偏移量稳健 Welford 均值方差标准化、零方差除零保护及版本+配置哈希缓存失效。
- **校准匹配打分与批推理不变性**（`match_predictor`）：温度缩放降低 ECE、OOD 异常薪资/通勤距离显式拒识，单条与拼批推理结果逐项一致。
- **自动降级开关与区域急招保底**（`degrade_switch`）：全模型 → 技能规则兜底 → 区域急招保底三级自动/手动降级并持久化到 SQLite WAL。
- **双版对齐核验与空正样本安全统计**（`parity_report`）：双版分数漂移与排序逆序审计、零正样本桶防 0/0 安全返回显式空态码与持久化审计单。

## 快速开始

### 本地运行（仅依赖 Python 3.11+ 标准库）

```bash
# 运行基线双版对齐演示
PYTHONPATH=src python3 -m job_feat_compat.cli demo

# 运行冷启缺失、OOD 拒识与空正样本降级演示
PYTHONPATH=src python3 -m job_feat_compat.cli degraded

# 启动 HTTP 诊断与推荐服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m job_feat_compat.server

# 运行完整单元测试与端到端测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 容器部署

```bash
docker compose up --build
curl http://127.0.0.1:18214/healthz
curl http://127.0.0.1:18214/routes
```

## 目录结构

- `configs/compat_policy.json`：薪资/通勤边界、冷启工种先验、校准温度、降级阈值与区域急招保底岗位表。
- `docs/SPEC.md`：模块边界、SQLite WAL 状态传播协议、CLI 子命令与 HTTP API 规范。
- `docs/DEPTH.md`：7 个独立模块清单与 8 项核心算法/工程陷阱登记表。
- `sample_data/`：双版基线特征帧、升版冲突包、脏数据/冷启降级帧与历史投递录用账本。
- `src/job_feat_compat/`：核心持久化层、7 个物理隔离业务模块、CLI 与 HTTP 服务。
- `tests/`：7 个模块专属测试集与 1 个端到端集成测试集。
