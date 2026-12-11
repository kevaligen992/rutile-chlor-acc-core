> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 金红石钛白粉沸腾氯化反应釜转化微批梯度累积与批不变对齐引擎 (`rutile_chlor_acc`)

面向多台金红石钛白粉沸腾氯化反应釜的四氯化钛（$\text{TiCl}_4$）转化率在线建模与微批梯度累积工程，基于纯 Python 3.11 标准库实现（零第三方依赖），确保单条投料、微批切片、整批合算、乱序输入与多炉分片合并五种执行形态下的统计矩与回归梯度更新严格一致。

## 本机一键测试与 CLI 诊断

项目无需安装任何第三方依赖，直接使用本机 Python 3.11+ 即可运行全量单元测试与命令行诊断：

```bash
# 运行全量单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机已安装 pytest，也可直接执行
pytest -q

# 运行端到端演示（含五态等价对拍与转化率残差对账）
PYTHONPATH=src python3 -m rutile_chlor_acc demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m rutile_chlor_acc bench --charges 600 --slice-size 16

# 运行故障回放套件（填充槽位、哨兵隔离、大偏移二阶矩、换版重置、分布板拦截、WAL 回滚）
PYTHONPATH=src python3 -m rutile_chlor_acc fault-replay

# 启动本机 HTTP 诊断与控制服务（默认监听 8080）
PYTHONPATH=src python3 -m rutile_chlor_acc serve --host 127.0.0.1 --port 8080 --db ./chlor_state.sqlite3
```

## 系统架构与独立业务模块

核心代码位于 `src/rutile_chlor_acc/`，按严格有向无环依赖（DAG）拆分为七个物理隔离的子包，跨子包仅通过公开契约（`contracts.py`）与服务门面（`service.py`）交互：

| 子包 | 核心职责 |
| --- | --- |
| `chlor_charge` | 沸腾氯化反应釜进料批次接入、反应周期半开时间窗裁剪、空仓/填充槽位掩码隔离、规范键微批切分与多炉分片分配 |
| `coke_normalize` | 版本化焦矿配比/氯气表压/床层温度/氧氯比/品位/表观气速归一化、缺失哨兵隔离、极端尺度（`1e120`/`1e-120`）安全缩放与零方差防除零 |
| `reactor_fold` | 规范键排序 + 定点整数（`10^15`）累加器 + 锚点平移二阶矩归约，保障多炉分片任意合并顺序一致并消除大偏移（`1e9+delta`）相消 |
| `sparger_watch` | 氯气分布板堵塞压差、热偶飞点与流化失稳分片降权/拦截，同时保留高品位天然金红石（$\text{TiO}_2 \ge 94.5\%$）合法高转化长尾工况 |
| `yield_advance` | 版本锁定的 $\text{TiCl}_4$ 转化率加权正则回归微批梯度累积、换版自动重置旧梯度缓冲与溢出安全梯度范数限幅推进 |
| `titania_repo` | SQLite WAL 事务持久化库，支持工艺版本表、转化检查点快照、幂等提交回执（负载指纹绑定，复用原请求号改料将被 409 拒绝）、乐观锁冲突检测、分片规则版本与逐釜判定冻结留痕，以及按冻结规则同口径撤回重放 |
| `conv_bench` | 批前/批后转化率残差对账、五态等价对拍验证器、当前规则对历史分片的只读重判对账，以及 `O(N)` 吞吐、P95 延迟与内存占用基准 |

详细架构设计与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP API 路由与配置文件

服务提供标准库 `ThreadingHTTPServer` JSON 接口：

- `GET /healthz`：检查服务存活、当前工艺配方版本、安全规则版本与 SQLite 日志模式
- `GET /routes`：列出全部可用业务路由清单
- `POST /chlorinator/charges/align`：接入釜次进料批次，执行五步校验与批不变梯度推进并原子落盘检查点（支持 `idempotency_key` 与 `expected_revision`）
- `GET /chlorinator/checkpoints`：按修订号倒序查询持久化转化率检查点与模型摘要
- `POST /chlorinator/shards/retract`：撤回已提交的异常/迟到反应釜分片并按各分片冻结规则同口径重放后续有效分片，结果与"从未接收故障分片"一致
- `POST /chlorinator/rules`：热更新氯气分布板压差、热偶跳变及天然金红石长尾边界参数（历史版本按 `rule_revision` 全量保留）
- `GET /chlorinator/shards`：查询分片台账与提交时冻结的规则版本、逐釜判定留痕（旧账可查当时判定），支持 `?shard_id=` 与 `?recipe_version=`
- `POST /chlorinator/reconcile`：用当前规则对历史分片做只读重判对账，仅输出新旧判定差异（`newly_caught`），不回写旧台账与检查点

> 幂等语义：`idempotency_key` 与首次请求体的负载摘要绑定。同 key 同负载重放返回原回执；同 key 换负载（修正进料后复用原请求号）返回 `409 idempotency_conflict`，不会取得新的成功回执。

配置文件位于 `config/reactor_rules.json` 与 `config/feedstock_bounds.json`。

## 可选容器化部署

如需通过单容器方式启动 HTTP 服务（宿主机端口 `18547` 映射到容器 `8080`，无任何外部数据库或消息队列依赖）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18547/healthz
```

停止并清理容器栈：

```bash
docker compose down
```
