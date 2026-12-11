# 接口与数据契约规范 (`rutile_chlor_acc`)

## 1. 核心数据契约

### 1.1 氯化反应釜进料记录 (`ChlorinatorCharge`)

| 字段 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `furnace_id` | `str` | 非空，规范化为大写 | 沸腾氯化反应釜编号（如 `CLF-01`） |
| `campaign_id` | `str` | 非空 | 生产战役/班次标识 |
| `cycle_ts_ms` | `int` | 毫秒时间戳 | 反应周期采样时间，采用 `[start, end)` 半开窗裁剪 |
| `charge_seq` | `int` | 非负整数 | 釜内投料序号，与前三项共同构成规范键 |
| `ore_kg` | `float \| None` | `> 0` 方为有效 | 金红石矿粉投料量；`<= 0` 或缺失视为铁/矿空仓掩码 |
| `coke_kg` | `float \| None` | `> 0` 方为有效 | 石油焦投料量；`<= 0` 或缺失视为焦空仓掩码 |
| `cl2_gauge_kpa` | `float \| None` | kPa | 氯气进气表压 |
| `bed_temp_c` | `float \| None` | ℃ | 沸腾床层实测温度 |
| `o2_cl2_ratio` | `float \| None` | mol/mol | 补充氧气与氯气摩尔比 |
| `tio2_grade_pct` | `float \| None` | % | 金红石原料 $\text{TiO}_2$ 品位 |
| `chlorine_vel_mps` | `float \| None` | m/s | 沸腾床表观气速 |
| `sparger_dp_kpa` | `float \| None` | kPa | 氯气分布板压差 |
| `ticl4_conversion` | `float \| None` | `[0, 1]` | 实测四氯化钛转化率标签 |
| `recipe_version` | `str` | 默认 `rcp-2026.04-v1` | 工艺配方与特征归一化版本号 |
| `is_padded` | `bool` | 默认 `false` | 显式填充槽位标记 |
| `prev_bed_temp_c` | `float \| None` | ℃（可选） | 上一周期床温，用于热偶飞点跳变判定 |

规范键格式：`{FURNACE_ID}|{CAMPAIGN_ID}|{cycle_ts_ms:015d}|{charge_seq:08d}`。

### 1.2 特征归一化与异常隔离约定 (`config/feedstock_bounds.json`)

- 六个固定特征通道顺序：`coke_rutile_ratio`、`cl2_gauge_kpa`、`bed_temp_c`、`o2_cl2_ratio`、`tio2_grade_pct`、`chlorine_vel_mps`。
- 缺失与哨兵值列表：`[-999.0, -9999.0, 999999.0]` 以及 `None`、`NaN`、`Inf`；命中的通道输出标准化值 `0.0` 并置位 `missing_flags`。
- 极端尺度防护：绝对值超过 `extreme_abs_ceiling`（`1e30`）或处于 `extreme_abs_floor`（`1e-30`）量级时，通过二进制指数平移安全计算标准化值并置位 `extreme_flags`。
- 零方差防护：当通道标准差 `<= zero_variance_eps`（`1e-12`）时标记 `zero_variance=True`，标准化输出固定为 `0.0`。

### 1.3 分布板安全边界与天然金红石长尾规则 (`config/reactor_rules.json`)

- 硬拦截（`weight = 0.0`）：床温超出 `[780.0, 1120.0]` ℃、相邻周期床温跳变 `>= 115.0` ℃（热偶飞点）、分布板压差 `> 52.0` kPa（严重堵塞）、表观气速 `< 0.08` m/s（流化失稳）或氯气表压超出 `[18.0, 260.0]` kPa。
- 平滑降权（`weight = 0.15`）：分布板压差处于 `(44.2, 52.0]` kPa 区间（轻度结垢），或低品位原料出现异常偏高转化率。
- 天然金红石长尾保留（`weight = 1.0`，`verdict = "natural_rutile_preserved"`）：当 `tio2_grade_pct >= 94.5` 且转化率在 `(0.955, 0.992]` 或焦矿比在 `[0.175, 0.205)` 区间内且无物理故障时，全权重保留。

## 2. HTTP API 规范

所有接口返回 `application/json; charset=utf-8`。

| 方法 | 路径 | 请求体 / 查询参数 | 状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 无 | `200` |
| `GET` | `/routes` | 无 | `200` |
| `POST` | `/chlorinator/charges/align` | `{charges, idempotency_key?, shard_id?, expected_revision?, slice_size?, window_start_ms?, window_end_ms?, verify_parity?}` | `200` / `400` / `409` |
| `GET` | `/chlorinator/checkpoints` | `?recipe_version=...&limit=50` | `200` / `400` |
| `POST` | `/chlorinator/shards/retract` | `{shard_id}` | `200` / `400` / `404` |
| `POST` | `/chlorinator/rules` | 安全边界局部覆写 JSON（含可选 `rule_revision`） | `200` / `400` |
| `GET` | `/chlorinator/shards` | `?shard_id=...` 查单分片留痕；无参数按提交顺序列台账（可选 `?recipe_version=...`） | `200` / `404` |
| `POST` | `/chlorinator/reconcile` | `{shard_ids?, recipe_version?, only_committed?}` 只读历史重判 | `200` / `400` |

错误响应统一返回 `{"error": "..."}`；乐观锁冲突（`409`）额外返回 `expected_revision` 与 `actual_revision`。

### 2.1 幂等键与负载指纹绑定

`idempotency_key` 在首次提交时与该请求体的 SHA-256 负载摘要（`payload_digest`）永久绑定：

- 相同 key + 相同负载：返回首部落盘检查点，`idempotent_replay=true`，不重复推进步数；
- 相同 key + **不同负载**（例如修正进料后复用原请求号重试）：回滚事务并抛出 `IdempotencyConflict`，HTTP `409`，响应含 `error_type="idempotency_conflict"` 与 `bound_shard_id`，不写入新检查点。原请求号无法借换内容取得成功回执。

### 2.2 分片规则冻结与撤回同口径

每个分片提交时在 `shard_ledger` 冻结两项不可变证据：`rule_revision`（提交时刻安全规则版本）与 `frozen_decisions_json`（逐釜规范键的 `verdict/weight/reasons/rule_revision` 判定留痕）。

- 撤回分片重放后续分片时，一律使用各分片**冻结的规则版本与判定权重**，而非当前最新规则；因此压差规则换版后再撤回，无关炉次的权重与转化率结果保持其提交当时的口径不变。
- 撤回后的模型权重、偏置、有效样本数、总权重与 fold 摘要，与"该故障分片从未被接收、其余分片按原顺序提交"的同口径结果逐位一致，且与故障分片在台账中的位置无关。
- 回滚检查点的 `fold_digest` 覆盖该配方版本下**全部仍处于 `COMMITTED` 的存活分片**的合并定点矩，不随重放分块方式变化。
- 重放工作量不超过"撤回首分片"这一现有最坏批量撤回情形，耗时与峰值内存维持在现有批量撤回上限内。

### 2.3 历史判定留痕与只读重判对账

- `GET /chlorinator/shards?shard_id=...` 可随时查回任一分片提交当时的规则版本与逐釜判定（旧账可查当时判定），规则热更新不修改历史留痕。
- `POST /chlorinator/reconcile` 用**当前规则**对历史分片做只读重判，绝不改写旧台账。系统裁定纳入范围：仅当某规范键的当前判定与冻结判定不同（`verdict` 或 `weight` 变化）时，该条才标记 `included=true` 计入 `included_decisions` 与 `newly_caught`；未变化的计入 `unchanged`。返回 `current_rule_revision`、`scope_shard_ids`、`evaluated/newly_caught/unchanged`。新规可借此补判历史漏检，但补判结果只进对账报表，不回写模型检查点。

## 3. CLI 子命令规范

入口：`python3 -m rutile_chlor_acc <subcommand>`

- `demo [--charges N] [--slice-size K]`：运行内存端到端对齐、残差对账与五态对拍，输出 JSON；五态一致返回退出码 `0`。
- `bench [--charges N] [--slice-size K]`：输出 `charges_processed`、`slice_size`、`total_ms`、`throughput_charges_per_sec`、`p95_ms`、`peak_kb` 及 `parity_passed`。
- `fault-replay`：顺序回放五项核心容错场景，全部通过返回退出码 `0`。
- `serve [--host H] [--port P] [--db PATH]`：启动标准库多线程 HTTP 服务。

## 4. 第二阶段契约预留

后续演进将在保持现有字段向后兼容的前提下补充以下可选扩展：

- `POST /chlorinator/charges/align` 增加可选 `shadow_recipe_version` 参数，用于并行影子版本残差对拍。
- `GET /chlorinator/checkpoints` 增加可选 `campaign_id` 过滤参数，支持按生产战役检索归档快照。
- `config/reactor_rules.json` 增加可选 `furnace_overrides` 字典，允许为不同炉龄氯化炉单独配置正则化系数与分布板压差阈值。
