# 源码来源记录

本仓库按需复用了 Harnessix 的部分源码，全部以源码形式改造后并入。不依赖它的安装包，运行时也不导入它。

| 项 | 内容 |
|---|---|
| 来源 | Harnessix 仓库，提交 `e1ea8af7faa93e93c5ee4d1bc3626189ec4b5bd1`（2026-12-08） |
| 原许可 | AGPL-3.0-only，版权所有 © 2026 Zhang Jinhui；版权所有者可另行授予许可 |
| 授权 | 2026-12-25，版权所有者同意在本项目中按需复用并修改这些源码；2026-12-29，同意它们随本仓库以 Apache-2.0 发布 |
| 作者核对 | 2026-12-29，下列原文件在 Harnessix 中的全部提交都由版权所有者完成，没有外部贡献 |

本仓库采用 [Apache-2.0](LICENSE)。

## 复用的文件

### 框架

| 原文件 | 本仓库文件 | 主要改动 |
|---|---|---|
| `src/harnessix/secrets/redaction.py` | [redaction.py](packages/agentweft/src/agentweft/adapters/redaction.py) | 保留编码规则，匹配改为预编译的正则表达式 |
| `src/harnessix/observability/logging.py` | [logcontext.py](packages/agentweft/src/agentweft/kernel/logcontext.py) | 只保留日志上下文与字段白名单 |

### 评测包

| 原文件 | 本仓库文件 | 主要改动 |
|---|---|---|
| `packages/evalkit/src/evalkit/contracts.py` | [contracts.py](packages/evaluation/src/agentweft_eval/contracts.py)、[dataset.py](packages/evaluation/src/agentweft_eval/dataset.py)、[plan.py](packages/evaluation/src/agentweft_eval/plan.py)、[trials.py](packages/evaluation/src/agentweft_eval/trials.py)、[report.py](packages/evaluation/src/agentweft_eval/report.py) | 按职责拆开；增加判据、红线、基线与对照组；去掉 Harbor、Langfuse、事后回填计划与成本字段 |
| `packages/evalkit/src/evalkit/digest.py` | [digest.py](packages/evaluation/src/agentweft_eval/digest.py) | 支持普通 JSON 值 |
| `packages/evalkit/src/evalkit/errors.py` | [errors.py](packages/evaluation/src/agentweft_eval/errors.py) | 改名，说明中给出具体位置 |
| `packages/evalkit/src/evalkit/files.py` | [files.py](packages/evaluation/src/agentweft_eval/files.py) | 精简为读、写、按摘要核对三类操作 |
| `packages/evalkit/src/evalkit/grading.py` | [report.py](packages/evaluation/src/agentweft_eval/report.py)、[graders.py](packages/evaluation/src/agentweft_eval/graders.py) | 判分接口改为异步；一致性比较增加 kappa |
| `packages/evalkit/src/evalkit/steps.py` | [trials.py](packages/evaluation/src/agentweft_eval/trials.py) 中的 `Step` | 只保留类型、名称、结果与耗时，由链路片段生成 |

执行器、通用判分器、统计结论与命令行是本仓库新写的。模型裁判与轨迹匹配直接使用 openevals。

### 编程 Agent 示例

| 原文件 | 本仓库文件 | 主要改动 |
|---|---|---|
| `src/harnessix/sandbox/seatbelt.py`、`bubblewrap.py`、`native_policy.py` | [confinement.py](examples/coding/confinement.py) | 合并为一个边界声明和两个系统实现；默认不放行本机端口；隐藏其他用户的工作区与状态目录 |
| `src/harnessix/product_actions/command_rules.py` | [command_rules.py](examples/coding/command_rules.py) | 只保留按前缀匹配与记住规则 |
| `src/harnessix/product_ui/verification.py`、`read_only_commands.py` | [verification.py](examples/coding/verification.py) | 合并；证据取自实际执行记录 |

其余行为（多文件原子修改、防过期修改、撤销、完成证据、审批）按同样的要求在 AgentWeft 与 dcode 上重新实现，没有搬运源码。

## 没有复用的部分

| 内容 | 原因 |
|---|---|
| 受管动作路由、会话库、Agent 循环 | 依赖单机 SQLite 与单用户工作区；AgentWeft 使用 PostgreSQL 账本，支持多进程与多租户 |
| 全屏终端界面 | 与它的会话库绑定；示例提供逐行对话与断线续读 |
| Harbor 与 Langfuse 对接 | 面向编码基准；AgentWeft 直接调用应用，链路使用 OpenTelemetry 标准格式 |

它的受管动作测试场景（审批过期、同键异参、执行途中退出、回执丢失、重复回调）用作了本仓库故障用例的参考。

## 第三方项目

| 项目 | 使用方式 |
|---|---|
| openevals | 作为依赖使用 |
| deepagents-code 0.2.30（dcode，MIT） | 作为依赖使用，是编程 Agent 的引擎。没有复制源码；执行环境与模型通过替换它模块中的几个名称接入，见 [dcode_hosting.py](packages/agentweft/src/agentweft/adapters/dcode_hosting.py) |
| deepagents 仓库中的评测（提交 `7c12a665f828902543de7ef9ee2bbc26dc5398f0`，MIT）、agentevals 0.0.9（MIT） | 只参考设计，没有复制源码 |

## 增补规则

再次复用外部源码时，在上表增加一行，写明原路径、提交与改动。不得以安装包、wheel 或子模块方式引入 Harnessix。
