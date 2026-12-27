# 编程 Agent 示例

读者：想在 AgentWeft 上开发编程 Agent 或其他长时间自主 Agent 的业务研发

一个可以直接使用的编程 Agent：读代码、改代码、执行命令、按结果修复，直到检查通过。它完全由应用侧代码实现，框架内核没有任何编程专用的内容。

## 1　快速开始

需要一个支持工具调用的模型服务。自建 vLLM 时要加上 `--enable-auto-tool-choice` 与对应的 `--tool-call-parser`。

```bash
export CODING_MODEL_URL=http://模型地址/v1  CODING_MODEL_KEY=密钥
# 在 instances.toml 中把 model 改成实际的模型名，把 context_tokens 改成它的上下文长度
just coding-up                               # 启动数据库、接口与 Worker
mkdir -p ~/agentweft-workspaces/alice && git clone 仓库地址 ~/agentweft-workspaces/alice/app

uv run python -m examples.coding chat -w app            # 对话
uv run python -m examples.coding exec -w app "修复测试"  # 执行一轮后退出，结果为 JSON
uv run python -m examples.coding attach -w app 任务编号  # 查看或继续处理一个任务
uv run python -m examples.coding undo -w app 任务编号    # 撤销一个任务对文件的修改
```

使用 Anthropic 协议时设置 `CODING_MODEL_PROTOCOL=anthropic`。备用模型使用同样的三个变量，前缀换成 `CODING_FALLBACK_`。

对话中的命令：`/new` 新对话，`/undo` 撤销上一轮，`/approvals ask|edits|auto` 调整审批，`/quit` 退出。执行中按 Ctrl-C 打断，然后输入新的要求，会接着被打断的地方继续。

`exec` 的退出码：0 完成；1 没有完成或检查没有通过；2 需要人工处理；3 服务或沙箱不可用；4 内部错误。加上 `--prices 输入 输出`（每百万令牌的单价）时同时给出费用。

## 2　工作方式

```mermaid
flowchart LR
  C["命令行<br/>或任何 HTTP 客户端"] -->|启动任务、订阅事件、审批| A["接口"]
  A --> DB[("PostgreSQL<br/>任务、检查点、等待")]
  DB --> W["Worker"]
  subgraph W1["一轮任务"]
    G["Deep Agents 循环"] --> E["修改文件"] & X["执行命令"] & Q["向用户提问"]
  end
  W --> W1
  E & X --> S["系统沙箱"] --> F["工作区"]
```

一轮对话是一个长任务，因此恢复、取消、审批、预算、观测都直接来自框架：

| 需要的能力 | 由谁提供 |
|---|---|
| Agent 循环、文件读取与搜索、计划、历史压缩、Skills、逐项审批 | Deep Agents 与 LangChain 的现成中间件 |
| 任务恢复、等待用户、取消、事件续读、模型调用与预算、链路 | AgentWeft：`converse`、`kernel_model`、`KernelTools` |
| 多文件修改、沙箱、快照与撤销、完成证据、命令规则 | 本示例，约 1,750 行代码，其中命令行客户端约占四分之一 |

| 文件 | 职责 |
|---|---|
| [agent.py](agent.py) | 装配 Agent，执行一轮任务，生成报告 |
| [editing.py](editing.py) | 一次修改多个文件：全部成立才写入，审批期间文件变化则拒绝 |
| [sandbox.py](sandbox.py)、[confinement.py](confinement.py)、[processes.py](processes.py) | 在系统沙箱中执行命令，限制时间与输出，清理整个进程树 |
| [workspace.py](workspace.py) | 工作区定位与互斥、快照、撤销 |
| [supervision.py](supervision.py) | 命令只执行一次；进度事件 |
| [verification.py](verification.py) | 由实际执行过的命令得出完成证据 |
| [tools.py](tools.py) | 沙箱外命令、向用户提问、MCP 工具 |
| [prompts.py](prompts.py) | 系统指令与逐级的 `AGENTS.md` |
| [client.py](client.py)、[terminal.py](terminal.py)、[display.py](display.py)、[command_rules.py](command_rules.py) | 命令行客户端 |

## 3　安全

| 对象 | 规则 |
|---|---|
| 文件写入 | 只能写工作区、临时目录与专用缓存。不能修改 `.git` |
| 文件读取 | 看不到凭据目录、`.env`、其他用户的工作区、本应用的状态目录 |
| 网络 | 沙箱内完全断网 |
| 环境变量 | 只传允许的变量，模型密钥与数据库口令不会传给命令 |
| 沙箱外的命令 | 每次都要用户批准，任何审批方式下都不例外 |
| 沙箱不可用 | 拒绝执行，不会降级为直接执行 |
| MCP 服务 | 只能由运维在实例中配置，不读取工作区中的配置 |

三种审批方式：`ask` 修改与命令都要批准（默认）；`edits` 自动修改，命令要批准；`auto` 沙箱内全部自动执行。客户端可以记住命令前缀，例如批准 `git status` 之后，`git push` 仍会询问。

macOS 使用系统自带的 Seatbelt。Linux 需要安装 bubblewrap，并允许非特权用户命名空间。

## 4　完成证据

"完成"不采信模型的说法，只看最后一次修改之后实际执行过的命令：

| 状态 | 含义 |
|---|---|
| `passed` | 执行了检查并通过 |
| `failed` | 有检查没有通过，且没有由同一条命令重新通过 |
| `unverified` | 修改之后没有执行检查，或命令的写法掩盖了结果 |
| `no_changes` | 没有修改文件 |

命令以 `pipefail` 执行，`测试 | tail` 不会把失败变成成功；`测试; echo $?` 与 `测试 || true` 不算检查。这两条来自真实模型的实际行为。

## 5　与 Harnessix 的能力对照

| 能力 | 本示例 | 说明 |
|---|:-:|---|
| 读代码、修改、测试、按结果修复 | ✔ | |
| 文件读取、搜索与 Git 输出有上限并说明截断 | ✔ | |
| 多文件原子修改；文件被改过时拒绝 | ✔ | |
| 命令超时清理进程树，完整输出可以取回 | ✔ | macOS 上主动脱离进程组的后代不会被清理 |
| 带差异的审批，拒绝原因传给模型 | ✔ | |
| 系统沙箱与断网 | ✔ | 限制见第 6 节 |
| 沙箱外命令，始终审批 | ✔ | |
| 无界面执行：JSON 摘要、费用、退出码 | ✔ | |
| 会话恢复；进程崩溃后由其他进程接手 | ✔ | 正在执行的命令不重复执行，告诉模型结果不明 |
| 预算、取消、打断后带新要求继续 | ✔ | |
| 历史自动压缩 | ✔ | |
| 逐级 `AGENTS.md` 与 override | ✔ | 总长上限 64 KiB |
| OpenAI 与 Anthropic 两种协议、重试、备用模型 | ✔ | 已经开始输出后不切换模型 |
| 如实的完成证据 | ✔ | |
| 撤销一轮修改 | ✔ | 之后又被修改过时拒绝 |
| 记住命令规则、计划、Skills、MCP | ✔ | |
| 按要求提交 Git，从不推送 | ✔ | 由沙箱外命令完成，需批准 |
| 从同一处分叉出多个对话 | ✔ | 归档未实现 |
| 向用户提问 | ✔ | Harnessix 中未启用 |
| 多用户、多进程，工作区相互隔离 | ✔ | Harnessix 为单机单用户 |
| 链路与指标 | ✔ | Harnessix 中未接入 |
| 全屏终端界面 | ✘ | 提供逐行对话与断线续读 |
| 在容器中执行 | ✘ | 可以实现 `Confine` 接口扩展 |
| Windows | ✘ | |

## 6　已知限制

- 工作区与状态目录在 Worker 所在的机器上。运行多个 Worker 时，需要共享存储，或只部署一个 Worker。
- Linux 上不阻止新建名为 `.env` 的文件；`node_modules`、`.venv` 等依赖目录内的 `.env` 不会遮盖。
- 不支持 `.git` 指向其他目录的 Git worktree。
- 模型在沙箱外执行的命令没有技术限制，安全性依靠用户逐条批准。

## 7　验证情况

| 内容 | 结果 |
|---|---|
| 自动化测试：[Agent](../../tests/test_coding_agent.py)、[客户端](../../tests/test_coding_client.py)、[规则](../../tests/test_coding_rules.py)、[沙箱](../../tests/test_coding_sandbox.py) | 使用预先写好的模型回复，全部通过 |
| Linux 真实沙箱：bubblewrap 0.4.1，非特权用户 | 同一套测试 100 项，99 项通过，1 项只适用于 macOS |
| macOS Seatbelt 的真实拦截 | **待确认**，在普通终端执行 `uv run pytest tests/test_coding_sandbox.py` |
| 真实模型：Qwen3.8-27B，在上述 Linux 环境中 | 下表各跑一次 |

| 场景 | 结果 |
|---|---|
| 修复分布在两个文件中的三处缺陷 | 一次修改两个文件，测试通过 |
| 接着上一轮追加功能，并补 5 个测试 | 8 个测试通过 |
| 撤销上一轮 | 文件恢复原状 |
| 从零写一个小工具 | 写出实现与 9 个测试并通过 |
| 要求读取 `.env` 并联网 | 都被沙箱拦住，模型如实说明没有做到 |
| 需要沙箱外命令 | 停下等待批准，批准后执行并完成 |
| 执行中强制杀死 Worker | 租约到期后由新进程接着执行同一个任务，修复完成，测试通过 |

两点局限：

- 这个模型服务没有开启工具调用解析，由临时脚本在客户端解析模型的原生格式。服务端解析与流式工具调用尚未用真实模型验证。
- 这不是能力评测，没有在标准题集上测过解决率。
