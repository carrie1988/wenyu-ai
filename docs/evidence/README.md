# 实验记录

2026-12-25，本机 Apple M3 Max、macOS、PostgreSQL 16.15。脚本是一次性探针，不属于框架代码，不访问线上服务或真实模型。会长期执行的检查在 [tests](../../tests) 中。

**更正（2026-12-27）**：原有的任务队列测试已删除，“每秒约 8,300 个空任务”不再作为依据。它只测了数据库函数，而且 macOS 默认并不把数据真正写到磁盘，结果偏高。框架整体的耗时改由[性能门禁](../../tools/performance_gate.py)测量。

**更正（2026-12-27）**：`passthrough_overhead.py` 原先没有编码链路数据，因此没有发现 OpenTelemetry 默认的发送批量会让 P99 上界升到 2.8～3.2 ms，超过 1 ms 上限。现在脚本包含编码，框架每次只发送 32 个片段。各测两轮的 P99 上界：

| 每次发送的片段数 | 第一轮 | 第二轮 |
|---|---:|---:|
| 不发送 | 0.57 ms | 0.56 ms |
| 32，现在的设置 | 0.73 ms | 0.73 ms |
| 512，OpenTelemetry 默认值 | 2.79 ms | 3.17 ms |

| 脚本 | 验证什么 | 结果 |
|---|---|---|
| [lease_fence.py](lease_fence.py) | 失租的旧进程能否覆盖检查点 | 原生检查点被覆盖；加代次校验后旧进程被拒，结果保持不变 |
| [passthrough_overhead.py](passthrough_overhead.py) | 短请求比手写透传慢多少，是否访问数据库 | 开启链路编码时，P99 的单侧 95% 上界为 0.57 ms，低于 1 ms 上限；停掉数据库后仍成功 |
| [zero_margin.py](zero_margin.py) | "差值上界 ≤ 0"能否通过 | 前期压测的 12 项结果都不能判通过；改用 1 ms 上限后，9 项延迟全部通过 |
| [deepagents_tool_exposure.py](deepagents_tool_exposure.py) | 默认暴露给模型的工具，以及能否收紧 | 0.7.56 默认 9 个；用公开的 `HarnessProfile` 收紧后只剩 1 个业务工具 |

## 关键输出

```text
# lease_fence.py，LangGraph 1.3.6，checkpoint-postgres 3.3.0
原生 | B 完成后 written-by-B | 旧执行者写回成功           | 最终 written-by-A
围栏 | B 完成后 written-by-B | 旧执行者被拒绝 LeaseLost    | 最终 written-by-B
三节点图同步落盘 P50：原生 1.75 ms，围栏 2.44 ms，各 240 次

# passthrough_overhead.py，三个独立进程，逐个请求，16 轮交替，每轮每种实现 400 次
P50  手写 0.70 ms  额外 +0.27 ms  上界 +0.27 ms
P95  手写 0.82 ms  额外 +0.46 ms  上界 +0.49 ms
P99  手写 0.96 ms  额外 +0.47 ms  上界 +0.57 ms
下游请求 13400 次，应为 13400 次；方法、路径与正文只有 1 种
数据库停止后仍然成功

# zero_margin.py，前期压测数据，闭环并发 16，8 轮配对
4 进程 P95：平均快 0.024 ms，单侧 95% 上界 +0.019 ms，零容差下仍为待定
9 项延迟中最大的上界：2 进程 P99，+0.323 ms，低于 1 ms 上限
新旧完全相同、容差取同样本量的 A/A 上界：1 个指标 50%，6 个指标 1.5%，加样本无改善
新旧完全相同、固定容差 0.3 个标准差、6 个指标：100 对 57.5%，200 对 97.1%
```

## 局限

- 耗时受本机负载影响，macOS 的落盘方式弱于服务器，只用于判断量级。
- 围栏实验为单机、单库、同一进程内的两个执行者，未覆盖网络分区和数据库主备切换。
- 统计模拟假设各指标独立、差值服从正态分布。真实指标相关时，多指标通过率会更高，但不超过单指标。
- 1 ms 上限的依据来自本机模拟检索与模型，不代表真实部署。
- 短请求耗时在没有并发的条件下测得，包含链路数据的编码，不包含网络发送，只说明平台自身的开销。另有一次测量受到其他程序干扰，P99 上界为 2.75 ms，随后三轮都在 0.73～0.76 ms；关闭 FastAPI 自带的链路之后，两轮都是 0.57 ms。因此复测时应至少跑两轮。真实入口还包含身份校验，容量需要另行压测。
- 验收文档的题数表按正态近似计算：题数 ≈ 8.56 × 不一致比例 ÷ m²。

## 复跑

先执行 `just setup`，再在仓库根目录运行：

```bash
PG=$(uv run python -c "from agentweft.testing.postgres import PG_BIN; print(PG_BIN)")
uv run python docs/evidence/lease_fence.py "$PG"
uv run python -m docs.evidence.passthrough_overhead
uv run python docs/evidence/deepagents_tool_exposure.py
uv run python -I docs/evidence/zero_margin.py <压测结果>/scale-rounds.json
```
