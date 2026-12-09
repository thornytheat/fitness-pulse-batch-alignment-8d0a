# 系统设计文档 · 运动课程推荐心率画像特征迁移与新客兜底（`fitness_plan_feats`）

## 1. 系统定位与架构概览

- **领域**：AI/ML - 搜索与推荐
- **核心机制**：通过 SQLite WAL 半开区间防碰撞与 CAS 乐观锁管理心率画像视图版本并计算 `view_config_hash`，在 Out-Of-Fold 与时点防穿越过滤后处理可穿戴传感器全空/断流守卫，结合平移不变 Welford 标准化、JS/Z 半径 OOD 漂移检测与四级新客兜底，并以行隔离 L2 归一化保证 `batch=1` 与填充 `batch=8` 输出一致及 `view_config_hash` 跨三模块失效。
- **使用场景**：运动课程推荐平台在穿戴设备指标字段迁移、新会员冷启与异常心率传感器场景下生成稳定输入特征包。
- **业务对象与输出**：对象：健身会员可穿戴心率特征分片与体能画像视图版本；结果：经过分布漂移检验与多级冷启兜底的课程推荐输入特征包
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| `pulse_schema_vault` | 心率画像视图 SQLite WAL 存储、半开区间检查、CAS 乐观锁与旧字段重映射 | 模块门面 `service.py` | `src/fitness_plan_feats/pulse_schema_vault/contracts.py` `src/fitness_plan_feats/pulse_schema_vault/view_registry.py` `src/fitness_plan_feats/pulse_schema_vault/service.py` | `tests/test_pulse_schema_vault.py` |
| `workout_oof_guard` | Out-Of-Fold 同折剔除与训练记录时点水位线防泄漏过滤器 | 模块门面 `service.py` | `src/fitness_plan_feats/workout_oof_guard/contracts.py` `src/fitness_plan_feats/workout_oof_guard/oof_pit_filter.py` `src/fitness_plan_feats/workout_oof_guard/service.py` | `tests/test_workout_oof_guard.py` |
| `sensor_null_imputer` | 可穿戴心率断流均值/年龄段先验补全与空桶/全缺失除零保护 | 模块门面 `service.py` | `src/fitness_plan_feats/sensor_null_imputer/contracts.py` `src/fitness_plan_feats/sensor_null_imputer/dropout_imputer.py` `src/fitness_plan_feats/sensor_null_imputer/service.py` | `tests/test_sensor_null_imputer.py` |
| `cardio_zscore_norm` | 平移不变 Welford 心率标准化、`1e5` 偏置与定常信号安全置零及视图缓存 | 模块门面 `service.py` | `src/fitness_plan_feats/cardio_zscore_norm/contracts.py` `src/fitness_plan_feats/cardio_zscore_norm/welford_scaler.py` `src/fitness_plan_feats/cardio_zscore_norm/service.py` | `tests/test_cardio_zscore_norm.py` |
| `rookie_tier_fallback` | 区间 JS 散度/Z 半径 OOD 检测与四级新客冷启兜底策略路由 | 模块门面 `service.py` | `src/fitness_plan_feats/rookie_tier_fallback/contracts.py` `src/fitness_plan_feats/rookie_tier_fallback/tier_fallback.py` `src/fitness_plan_feats/rookie_tier_fallback/service.py` | `tests/test_rookie_tier_fallback.py` |
| `plan_vector_compiler` | 掩码训练步池化与逐行独立 L2 归一化，保障 batch=1/8 严格对齐 | 模块门面 `service.py` | `src/fitness_plan_feats/plan_vector_compiler/contracts.py` `src/fitness_plan_feats/plan_vector_compiler/batch_compiler.py` `src/fitness_plan_feats/plan_vector_compiler/service.py` | `tests/test_plan_vector_compiler.py` |
| `pulse_feat_audit` | SQLite WAL 审计记录写入、幂等去重、漂移/防泄漏统计与原子 JSON 快照导出 | 模块门面 `service.py` | `src/fitness_plan_feats/pulse_feat_audit/contracts.py` `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py` `src/fitness_plan_feats/pulse_feat_audit/service.py` | `tests/test_pulse_feat_audit.py` |
| `pending_packet_gateway` | 乱序/空位批槽位归一、版本闸门、待发推荐包 QUEUED/DELIVERED/SUPERSEDED 生命周期与回滚筛选 | 模块门面 `service.py` | `src/fitness_plan_feats/pending_packet_gateway/contracts.py` `src/fitness_plan_feats/pending_packet_gateway/gateway_repo.py` `src/fitness_plan_feats/pending_packet_gateway/service.py` | `tests/test_batch_dispatch.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 版本生效时间窗重叠控制 (`pulse_schema_vault`) | 迁移新版心率视图时有效时间窗口重叠冲突；常见误区：闭区间校验或未校验相邻时间段碰撞，导致同时间点双视图歧义 | 按 `[valid_from_ts, valid_to_ts)` 半开区间检测碰撞并抛 `ViewIntervalOverlapError` | `src/fitness_plan_feats/pulse_schema_vault/view_registry.py:39` | `tests/test_pulse_schema_vault.py::TestPulseSchemaVault::test_interval_collision_raises_overlap_error` |
| 并发更新乐观锁冲突拦截 (`pulse_schema_vault`) | 并发升级视图配置时陈旧 CAS 令牌覆盖最新视图；常见误区：无条件覆写配置记录造成高版本参数回退 | 在 `BEGIN IMMEDIATE` 内校验 `expected_cas_token`，不一致即回滚并抛 `OptimisticCasError` | `src/fitness_plan_feats/pulse_schema_vault/view_registry.py:95` | `tests/test_pulse_schema_vault.py::TestPulseSchemaVault::test_stale_cas_token_rejected` |
| 单趟方差归约与零方差保护 (`cardio_zscore_norm`) | 可穿戴原始信号带 `1e5` 偏置或设备卡死输出恒定心率；常见误区：平方均值减均值平方产生负方差 NaN 或常数方差除零 | 使用以首值锚定偏移的 `OnlineCardioAccumulator` 及方差 `<=1e-12` 置零分支 | `src/fitness_plan_feats/cardio_zscore_norm/welford_scaler.py:42` | `tests/test_cardio_zscore_norm.py::TestCardioZscoreNorm::test_shift_invariant_welford_at_1e5_offset_and_constant_hr` |
| 时序防穿越与折外隔离 (`workout_oof_guard`) | 未来课程后心率或同一交叉验证折训练样本泄露进特征；常见误区：仅按会员 ID 聚合历史训练记录，导致时序穿越与 OOF 过拟合 | 同时剔除 `recorded_ts > session_anchor_ts` 与 `fold_id == target_fold` 样本 | `src/fitness_plan_feats/workout_oof_guard/oof_pit_filter.py:30` | `tests/test_workout_oof_guard.py::TestWorkoutOofGuard::test_blocks_future_and_same_fold_oof_leakage` |
| 空集与零正样本安全评测 (`sensor_null_imputer`) | 新客零训练记录或运动手环断连导致心率与区间全为 `null`；常见误区：直接统计心率区间分布分母为零引发 `ZeroDivisionError` | 显式检测 `valid_zones == 0` 返回 `EMPTY_ZONE_BUCKET` 与 `all_missing_guarded=True` | `src/fitness_plan_feats/sensor_null_imputer/dropout_imputer.py:26` | `tests/test_sensor_null_imputer.py::TestSensorNullImputer::test_empty_and_all_missing_sensor_buckets_guarded` |
| 置信度校准与分布外拒识 (`rookie_tier_fallback`) | 新客样本稀疏或发生剧烈 OOD 心率区间分布漂移；常见误区：无告警直接将极端离群值或零填充送入推荐精排模型 | 基于 JS 散度与 Z 半径判定 OOD 并路由至四级显式降级档位 | `src/fitness_plan_feats/rookie_tier_fallback/tier_fallback.py:56` | `tests/test_rookie_tier_fallback.py::TestRookieTierFallback::test_ood_drift_triggers_safe_fallback_tier_3` |
| 单条与拼批推理结果一致性 (`plan_vector_compiler`) | 在线单条 `batch=1` 与离线批量填充 `batch=8` 输出特征不等价；常见误区：跨批行计算统计量或零填充行影响有效会员向量的归一化分母 | 掩码池化仅统计有效步且逐行独立 L2 归一化，二者误差 `<=1e-9` | `src/fitness_plan_feats/plan_vector_compiler/batch_compiler.py:43` | `tests/test_plan_vector_compiler.py::TestPlanVectorCompiler::test_batch1_vs_padded_batch8_parity` |
| 多人混批画像不错位、空位不冒领 (`pending_packet_gateway`) | 课程特征批编译混入多位会员时乱序分批夹空位，易出现画像串号或空槽领到画像；常见误区：按数组位置而非显式 `slot_index` 归属、把零训练新客误判为空槽 | `normalize_batch_slots` 保留显式槽位并仅对 `None`/空令牌/`is_empty` 标记生成 `PADDING_MASKED`，逐会员独立走同一单人管线并按 `member_id` 绑定 | `src/fitness_plan_feats/pending_packet_gateway/service.py:50` | `tests/test_batch_dispatch.py::TestBatchDispatch::test_multi_member_batch_every_member_gets_own_profile` |
| 回滚版本闸门与待发包三态 (`pending_packet_gateway`) | 换版回滚后仍发出标着已撤回版本的推荐包；常见误区：投递/审计不校验当前生效哈希，撤回版本包被继续置为已投递 | 显式 `view_config_hash` 与生效哈希不一致即抛 `StaleViewVersionError`；回滚后 `supersede_withdrawn` 把撤回哈希的 QUEUED 包置 SUPERSEDED，`mark_delivered` 仅放行生效哈希 | `src/fitness_plan_feats/pending_packet_gateway/gateway_repo.py:39` | `tests/test_batch_dispatch.py::TestVersionGateAndRollback::test_pending_packets_superseded_and_audit_keeps_only_valid_version` |
| 回执重试幂等不重复审计 (`pulse_feat_audit`) | 同一批丢回执后重试产生重复审计与重复出包；常见误区：无去重键直接 INSERT，或先查后写无唯一约束 | `pulse_audit_trail.idempotency_key` 部分唯一索引 + 同事务内先查后写，命中即回放 `audit_id`（`replayed=True`） | `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py:137` | `tests/test_batch_dispatch.py::TestBatchDispatch::test_retry_same_request_replays_audit_without_duplicate` |
| 忙时百人批尾时延与峰值内存预算 (`pulse_feat_audit`) | 逐人独立事务连接导致高峰出包慢、整批缓存全部会员对象导致内存膨胀；常见误区：为整批缓冲全部中间对象或每人重开 WAL 连接 | 单条 `BEGIN IMMEDIATE` 事务内逐会员流式落盘并即时释放对象，尾时延与峰值内存中位数不超过逐人提交的两倍 | `src/fitness_plan_feats/pulse_feat_audit/audit_sink.py:137` | `tests/test_batch_performance.py::TestBatchPerformanceBudget` |
| 版本与参数变更缓存自动失效 (`cardio_zscore_norm`) | 升级视图 `view_config_hash` 后下游标准化/兜底/编译仍用旧缓存；常见误区：缓存未绑定配置哈希导致旧统计参数污染新版特征包 | `view_config_hash` 变化同步失效 `cardio_zscore_norm`、`rookie_tier_fallback` 与 `plan_vector_compiler` 缓存 | `src/fitness_plan_feats/cardio_zscore_norm/service.py:22` | `tests/test_cardio_zscore_norm.py::TestCardioZscoreNorm::test_view_config_hash_invalidates_scaler_cache` |

## 4. 核心不变式与一致性约束

- **版本与缓存一致性**：每次策略、词典、特征契约或权限配置发生发布或回滚，均生成确定性配置指纹并同步失效关联子系统缓存。
- **并发写原子性**：所有状态切换均在 SQLite WAL 事务内执行版本校验与原子落盘，过期提交直接拒绝并保留错误码。
- **数值与边界稳定性**：概率归一化、方差归约与空集指标计算均经过极端值保护，确保无 `NaN` / `Inf` 或除零异常。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
