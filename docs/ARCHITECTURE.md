# 架构与核心设计 · fitness_plan_feats · 运动课程推荐心率画像特征迁移与新客兜底

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：通过 SQLite WAL 半开区间防碰撞与 CAS 乐观锁管理心率画像视图版本并计算 `view_config_hash`，在 Out-Of-Fold 与时点防穿越过滤后处理可穿戴传感器全空/断流守卫，结合平移不变 Welford 标准化、JS/Z 半径 OOD 漂移检测与四级新客兜底，并以行隔离 L2 归一化保证 `batch=1` 与填充 `batch=8` 输出一致及 `view_config_hash` 跨三模块失效。
- **业务场景**：运动课程推荐平台在穿戴设备指标字段迁移、新会员冷启与异常心率传感器场景下生成稳定输入特征包。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `pulse_schema_vault` | 心率画像视图 SQLite WAL 存储、半开区间检查、CAS 乐观锁与旧字段重映射 | `src/fitness_plan_feats/pulse_schema_vault/contracts.py` `src/fitness_plan_feats/pulse_schema_vault/view_registry.py` `src/fitness_plan_feats/pulse_schema_vault/service.py` | `tests/test_pulse_schema_vault.py` |
| `workout_oof_guard` | Out-Of-Fold 同折剔除与训练记录时点水位线防泄漏过滤器 | `src/fitness_plan_feats/workout_oof_guard/contracts.py` `src/fitness_plan_feats/workout_oof_guard/oof_pit_filter.py` `src/fitness_plan_feats/workout_oof_guard/service.py` | `tests/test_workout_oof_guard.py` |
| `sensor_null_imputer` | 可穿戴心率断流均值/年龄段先验补全与空桶/全缺失除零保护 | `src/fitness_plan_feats/sensor_null_imputer/contracts.py` `src/fitness_plan_feats/sensor_null_imputer/dropout_imputer.py` `src/fitness_plan_feats/sensor_null_imputer/service.py` | `tests/test_sensor_null_imputer.py` |
| `cardio_zscore_norm` | 平移不变 Welford 心率标准化、`1e5` 偏置与定常信号安全置零及视图缓存 | `src/fitness_plan_feats/cardio_zscore_norm/contracts.py` `src/fitness_plan_feats/cardio_zscore_norm/welford_scaler.py` `src/fitness_plan_feats/cardio_zscore_norm/service.py` | `tests/test_cardio_zscore_norm.py` |
| `rookie_tier_fallback` | 区间 JS 散度/Z 半径 OOD 检测与四级新客冷启兜底策略路由 | `src/fitness_plan_feats/rookie_tier_fallback/contracts.py` `src/fitness_plan_feats/rookie_tier_fallback/tier_fallback.py` `src/fitness_plan_feats/rookie_tier_fallback/service.py` | `tests/test_rookie_tier_fallback.py` |
| `plan_vector_compiler` | 掩码训练步池化与逐行独立 L2 归一化，保障 batch=1/8 严格对齐 | `src/fitness_plan_feats/plan_vector_compiler/contracts.py` `src/fitness_plan_feats/plan_vector_compiler/batch_compiler.py` `src/fitness_plan_feats/plan_vector_compiler/service.py` | `tests/test_plan_vector_compiler.py` |
| `pulse_feat_audit` | SQLite WAL 审计记录写入、幂等去重、漂移/防泄漏统计与原子 JSON 快照导出 | `src/fitness_plan_feats/pulse_feat_audit/contracts.py` `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py` `src/fitness_plan_feats/pulse_feat_audit/service.py` | `tests/test_pulse_feat_audit.py` |
| `pending_packet_gateway` | 乱序/空位批槽位归一、版本闸门、待发推荐包 QUEUED/DELIVERED/SUPERSEDED 生命周期与回滚筛选 | `src/fitness_plan_feats/pending_packet_gateway/contracts.py` `src/fitness_plan_feats/pending_packet_gateway/gateway_repo.py` `src/fitness_plan_feats/pending_packet_gateway/service.py` | `tests/test_batch_dispatch.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | `pulse_schema_vault`：迁移新版心率视图时有效时间窗口重叠冲突：按 `[valid_from_ts, valid_to_ts)` 半开区间检测碰撞并抛 `ViewIntervalOverlapError` | `src/fitness_plan_feats/pulse_schema_vault/view_registry.py:39` | `tests/test_pulse_schema_vault.py::TestPulseSchemaVault::test_interval_collision_raises_overlap_error` |
| INV-02 | `pulse_schema_vault`：并发升级视图配置时陈旧 CAS 令牌覆盖最新视图：在 `BEGIN IMMEDIATE` 内校验 `expected_cas_token`，不一致即回滚并抛 `OptimisticCasError` | `src/fitness_plan_feats/pulse_schema_vault/view_registry.py:95` | `tests/test_pulse_schema_vault.py::TestPulseSchemaVault::test_stale_cas_token_rejected` |
| INV-03 | `cardio_zscore_norm`：可穿戴原始信号带 `1e5` 偏置或设备卡死输出恒定心率：使用以首值锚定偏移的 `OnlineCardioAccumulator` 及方差 `<=1e-12` 置零分支 | `src/fitness_plan_feats/cardio_zscore_norm/welford_scaler.py:42` | `tests/test_cardio_zscore_norm.py::TestCardioZscoreNorm::test_shift_invariant_welford_at_1e5_offset_and_constant_hr` |
| INV-04 | `workout_oof_guard`：未来课程后心率或同一交叉验证折训练样本泄露进特征：同时剔除 `recorded_ts > session_anchor_ts` 与 `fold_id == target_fold` 样本 | `src/fitness_plan_feats/workout_oof_guard/oof_pit_filter.py:30` | `tests/test_workout_oof_guard.py::TestWorkoutOofGuard::test_blocks_future_and_same_fold_oof_leakage` |
| INV-05 | `sensor_null_imputer`：新客零训练记录或运动手环断连导致心率与区间全为 `null`：显式检测 `valid_zones == 0` 返回 `EMPTY_ZONE_BUCKET` 与 `all_missing_guarded=True` | `src/fitness_plan_feats/sensor_null_imputer/dropout_imputer.py:26` | `tests/test_sensor_null_imputer.py::TestSensorNullImputer::test_empty_and_all_missing_sensor_buckets_guarded` |
| INV-06 | `rookie_tier_fallback`：新客样本稀疏或发生剧烈 OOD 心率区间分布漂移：基于 JS 散度与 Z 半径判定 OOD 并路由至四级显式降级档位 | `src/fitness_plan_feats/rookie_tier_fallback/tier_fallback.py:56` | `tests/test_rookie_tier_fallback.py::TestRookieTierFallback::test_ood_drift_triggers_safe_fallback_tier_3` |
| INV-07 | `plan_vector_compiler`：在线单条 `batch=1` 与离线批量填充 `batch=8` 输出特征不等价：掩码池化仅统计有效步且逐行独立 L2 归一化，二者误差 `<=1e-9` | `src/fitness_plan_feats/plan_vector_compiler/batch_compiler.py:43` | `tests/test_plan_vector_compiler.py::TestPlanVectorCompiler::test_batch1_vs_padded_batch8_parity` |
| INV-08 | `cardio_zscore_norm`：升级视图 `view_config_hash` 后下游标准化/兜底/编译仍用旧缓存：`view_config_hash` 变化同步失效 `cardio_zscore_norm`、`rookie_tier_fallback` 与 `plan_vector_compiler` 缓存 | `src/fitness_plan_feats/cardio_zscore_norm/service.py:22` | `tests/test_cardio_zscore_norm.py::TestCardioZscoreNorm::test_view_config_hash_invalidates_scaler_cache` |
| INV-09 | `pending_packet_gateway`：多人混批画像串号或空槽冒领：保留显式 `slot_index`，仅空令牌/`is_empty` 生成 `PADDING_MASKED`，逐会员走同一单人管线并按 `member_id` 绑定 | `src/fitness_plan_feats/pending_packet_gateway/service.py:50` | `tests/test_batch_dispatch.py::TestBatchDispatch::test_multi_member_batch_every_member_gets_own_profile` |
| INV-10 | `pending_packet_gateway`：回滚后发出已撤回版本包：显式哈希与生效哈希不一致即抛 `StaleViewVersionError`，撤回哈希的 QUEUED 包置 SUPERSEDED，投递只认生效哈希 | `src/fitness_plan_feats/pending_packet_gateway/gateway_repo.py:39` | `tests/test_batch_dispatch.py::TestVersionGateAndRollback` |
| INV-11 | `pulse_feat_audit`：丢回执重试重复审计：`idempotency_key` 部分唯一索引 + 同事务先查后写，命中回放 `audit_id` 且 `replayed=True` | `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py:137` | `tests/test_batch_dispatch.py::TestBatchDispatch::test_retry_same_request_replays_audit_without_duplicate` |
| INV-12 | `pulse_feat_audit`：百人忙时出包尾时延/峰值内存超限：单 WAL 事务逐会员流式落盘并即时释放对象，中位数不超过逐人提交两倍 | `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py:137` | `tests/test_batch_performance.py::TestBatchPerformanceBudget` |
