# 契约规范 · fitness_plan_feats

## 1. SQLite WAL 持久化表

`PulseSqliteVault` 在 `PRAGMA journal_mode=WAL` 下维护三张核心表：

1. `profile_view_versions`：`view_name`（主键）、`cas_token`（CAS 乐观锁版本）、`valid_from_ts` / `valid_to_ts`（半开有效时间区间 `[from, to)`）、`view_config_hash`（SHA-256）、`spec_blob`、`active_flag`、`modified_ts`。
2. `pulse_audit_trail`：`audit_id`、`member_id`、`view_name`、`view_config_hash`、`fallback_tier`、`ood_flagged`、`leakage_blocked`、`imputed_count`、`cache_generation`、`packet_json`、`created_ts`。
3. `coach_snapshot_index`：`packet_id`、`view_config_hash`、`batch_width`、`bundle_json`、`written_ts`。

## 2. 多级新客与漂移兜底层级

| 层级标识 | 触发条件 | 输出向量策略 |
|---|---|---|
| `TIER_0_MATURE_LIVE` | 成熟会员且无 OOD 漂移 | 直接输出归一化心率画像向量 |
| `TIER_1_ROOKIE_SPARSE_BLEND` | 会员注册天数或有效训练次数未达阈值 | 实测向量与年龄段先验按会话数线性混合 |
| `TIER_2_AGE_BRACKET_PRIOR` | 训练记录为空或传感器全缺失守卫触发 | 切换至确定性年龄段静息心率/区间先验向量 |
| `TIER_3_OOD_SAFE_FALLBACK` | 心率区间 JS 散度或 Z 半径超出阈值 | 80% 锚定先验 + 20% 实测向量安全限幅输出 |

## 3. 跨模块哈希失效链

当 `pulse_schema_vault` 升级或切换心率画像视图并产生新的 `view_config_hash` 时，`FitnessFeatureOrchestrator.broadcast_view_hash()` 立即清空 `cardio_zscore_norm`、`rookie_tier_fallback` 与 `plan_vector_compiler` 的内存缓存并递增 `cache_generation`，最终落盘至 `pulse_feat_audit`。
