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
- `POST /api/pulse/features/compile`：执行 OOF 防泄漏、传感器缺失补全、标准化、新客兜底与课程特征包编译
- `POST /api/pulse/features/batch-check`：检验 `batch=1` 与填充后 `batch=8` 特征向量一致性
- `GET /api/pulse/audits`：读取 SQLite WAL 审计记录与漂移汇总
- `GET /api/pulse/drift-report`：查看传感器断流补全与 OOD/新客降级统计
