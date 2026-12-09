> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# fitness_plan_feats · 运动课程推荐心率画像特征迁移与新客兜底

Python 3.11 纯标准库后端工程，聚焦健身会员可穿戴心率画像特征视图版本迁移、Out-Of-Fold 与时点防穿越过滤、传感器断流/全空安全补全、平移不变 Welford 标准化、OOD 漂移检验与新客多级冷启兜底。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行演示与脏数据退化演示
PYTHONPATH=src python3 -m fitness_plan_feats.cli demo
PYTHONPATH=src python3 -m fitness_plan_feats.cli degraded

# 启动标准库 HTTP API 服务（默认端口 8000，Compose 映射 18515:8000）
PYTHONPATH=src python3 -m fitness_plan_feats.server
```

## HTTP API 路由

- `GET /healthz`：存活检查与当前心率画像视图哈希
- `GET /routes`：查看注册路由清单
- `GET /api/pulse/views`：查看当前生效与历史心率画像视图版本
- `POST /api/pulse/views/activate`：基于 CAS 乐观锁与半开区间检验升级画像视图
- `POST /api/pulse/features/compile`：执行 OOF 防泄漏、传感器缺失补全、标准化、新客兜底与课程特征包编译（支持 `idempotency_key` 幂等）
- `POST /api/pulse/features/batch`：按锁定版本编译多人乱序/含空位批次，回执重试幂等、不重复审计
- `POST /api/pulse/features/batch-check`：检验 `batch=1` 与填充后 `batch=8` 特征向量一致性
- `GET /api/pulse/batch?request_id=...`：查看某批次 QUEUED/DELIVERED/SUPERSEDED 待发推荐包
- `POST /api/pulse/batch/deliver`：确认投递仍为生效版本的待发包（撤回版本包保持 SUPERSEDED）
- `POST /api/pulse/batch/recheck`：回滚后重新评估批次，撤回版本的 QUEUED 包置 SUPERSEDED
- `GET /api/pulse/audits`：读取 SQLite WAL 审计记录与漂移汇总
- `GET /api/pulse/drift-report`：查看传感器断流补全与 OOD/新客降级统计

### 批处理版本闸门与幂等语义

- 批次请求可带 `view_name` / `view_config_hash` 锁定版本；锁定的 `view_config_hash` 已被回滚撤回时返回 `409 StaleViewVersionError`，不会写出任何带撤回版本号的推荐包或审计。
- 同一 `request_id` 重试为幂等调用：已提交的会员回放原 `audit_id`（响应中 `replayed=true`），审计不重复；空槽位以 `PADDING_MASKED` 返回且不占用画像。
- 百人忙时批次在单条 WAL 事务内逐会员流式落盘，尾时延与峰值内存中位数不超过逐人提交的两倍（见 `tests/test_batch_performance.py`）。
