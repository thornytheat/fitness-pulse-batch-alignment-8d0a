# 契约规范 · fitness_plan_feats

## 1. SQLite WAL 持久化表

`PulseSqliteVault` 在 `PRAGMA journal_mode=WAL` 下维护三张核心表：

1. `profile_view_versions`：`view_name`（主键）、`cas_token`（CAS 乐观锁版本）、`valid_from_ts` / `valid_to_ts`（半开有效时间区间 `[from, to)`）、`view_config_hash`（SHA-256）、`spec_blob`、`active_flag`、`modified_ts`。
2. `pulse_audit_trail`：`audit_id`、`member_id`、`view_name`、`view_config_hash`、`fallback_tier`、`ood_flagged`、`leakage_blocked`、`imputed_count`、`cache_generation`、`packet_json`、`created_ts`、`idempotency_key`（可空；非空时带部分唯一索引，回执重试命中即回放而不重复落盘）。
3. `coach_snapshot_index`：`packet_id`、`view_config_hash`、`batch_width`、`bundle_json`、`written_ts`。
4. `pending_reco_packets`：联合主键 `(request_id, member_id)`、`packet_id`、`slot_index`、`view_name`、`view_config_hash`、`status`（`QUEUED` / `DELIVERED` / `SUPERSEDED`）、`packet_json`、`audit_id`、`created_ts` / `updated_ts`，并在 `(status, view_config_hash)` 上建索引以便回滚后按版本筛选。

> 旧库（初始快照中无 `idempotency_key` 列、无 `pending_reco_packets` 表）在打开时通过 `_migrate_legacy_schema` 自动 `ALTER TABLE` 补列并补建索引，不丢弃既有 WAL 数据。

## 1.1 批处理版本闸门与待发推荐包生命周期

- 批请求可携带 `view_name` 与/或 `view_config_hash` 锁定版本：显式 `view_config_hash` 必须仍是当前生效哈希，版本已撤回（回滚）时立即抛 `StaleViewVersionError`，不会写出任何带撤回版本号的推荐包或审计；只给 `view_name` 时解析仍存在的视图，视图被删除才报错；都不给则用当前生效版本。
- 待发推荐包三态：编译后 `QUEUED`；版本仍有效且确认投递后置 `DELIVERED`；回滚后仍 `QUEUED` 且哈希已不在生效集合中的包置 `SUPERSEDED`，投递与审计只认仍有效的同一版本。
- 同一 `request_id` + `member_id` 的回执重试：先在同一事务内查 `idempotency_key`，命中则回放既有 `audit_id`（`replayed=True`），不重复写审计、不重复计数。
- 忙时整批在单条 `BEGIN IMMEDIATE` 事务内逐会员流式计算并落盘，会员中间对象计算完即释放；百人批的尾时延与峰值内存不超过逐人提交的两倍。

## 2. 多级新客与漂移兜底层级

| 层级标识 | 触发条件 | 输出向量策略 |
|---|---|---|
| `TIER_0_MATURE_LIVE` | 成熟会员且无 OOD 漂移 | 直接输出归一化心率画像向量 |
| `TIER_1_ROOKIE_SPARSE_BLEND` | 会员注册天数或有效训练次数未达阈值 | 实测向量与年龄段先验按会话数线性混合 |
| `TIER_2_AGE_BRACKET_PRIOR` | 训练记录为空或传感器全缺失守卫触发 | 切换至确定性年龄段静息心率/区间先验向量 |
| `TIER_3_OOD_SAFE_FALLBACK` | 心率区间 JS 散度或 Z 半径超出阈值 | 80% 锚定先验 + 20% 实测向量安全限幅输出 |

## 3. 跨模块哈希失效链

当 `pulse_schema_vault` 升级或切换心率画像视图并产生新的 `view_config_hash` 时，`FitnessFeatureOrchestrator.broadcast_view_hash()` 立即清空 `cardio_zscore_norm`、`rookie_tier_fallback` 与 `plan_vector_compiler` 的内存缓存并递增 `cache_generation`，最终落盘至 `pulse_feat_audit`。
