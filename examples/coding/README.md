# 编程 Agent 示例

读者：想在 AgentWeft 上开发编程 Agent 或其他长时间自主 Agent 的业务研发

一个可以直接使用的编程 Agent：读代码、改代码、执行命令、按结果修复，直到检查通过。引擎是 [dcode](https://github.com/langchain-ai/deepagents)（`deepagents-code`），它的能力默认全部开启；本示例只增加系统沙箱、多文件修改、撤销与完成证据。框架内核没有任何编程专用的内容。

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

| 环境变量 | 作用 |
|---|---|
| `CODING_MODEL_PROTOCOL` | 模型服务的协议，`openai`（默认）或 `anthropic` |
| `CODING_FALLBACK_URL` 等三个 | 备用模型，含义与 `CODING_MODEL_` 开头的相同 |
| `DEEPAGENTS_HOME` | 用户记忆、Skill 与子 Agent 的位置。`just coding-up` 默认用 `~/.agentweft/dcode`，不影响你自己的 `~/.deepagents` |
| `TAVILY_API_KEY` | 设置后提供网页搜索工具 |

对话中的命令：`/new` 新对话，`/undo` 撤销上一轮，`/approvals ask|edits|auto|review` 调整审批，`/quit` 退出。执行中按 Ctrl-C 打断，然后输入新的要求，会接着被打断的地方继续。

`exec` 的退出码：0 完成；1 没有完成或检查没有通过；2 需要人工处理；3 服务或沙箱不可用；4 内部错误。加上 `--prices 输入 输出`（每百万令牌的单价）时同时给出费用；加上 `--rubric "完成标准"` 时由评审模型逐条核对，没有达到就让 Agent 继续修改。

想用 dcode 的全屏界面，执行 `uvx --from deepagents-code dcode`。它在自己的环境中运行，与本示例的服务无关，也不受框架的预算、审批与沙箱约束。

## 2　工作方式

```mermaid
flowchart LR
  C["命令行<br/>或任何 HTTP 客户端"] -->|启动任务、订阅事件、审批| A["接口"]
  A --> DB[("PostgreSQL<br/>任务、检查点、等待")]
  DB --> W["Worker"]
  subgraph W1["一轮任务"]
    G["dcode 主 Agent"] <--> H["子 Agent"]
    G & H --> M["模型、工具、执行环境<br/>预算、审批、记录在这一层"]
  end
  W --> W1
  M --> S["系统沙箱"] --> F["工作区"]
```

一轮对话是一个长任务，因此恢复、取消、审批、预算、观测都直接来自框架：

| 需要的能力 | 由谁提供 |
|---|---|
| Agent 循环、文件工具、历史压缩、记忆、Skill、子 Agent、代码解释器、MCP、提问、评审标准、分类器审查 | dcode，通过 `create_cli_agent` 创建 |
| 任务恢复、等待用户、取消、事件续读、模型调用与预算、链路 | AgentWeft：`dcode_agent`、`converse_with_dcode`、`kernel_model` |
| 多文件修改、沙箱、快照与撤销、完成证据、命令规则 | 本示例，约 1,920 行代码，其中命令行客户端约占四分之一 |

预算、审批与记录加在模型、工具和执行环境上，而不是只加在主 Agent 上，所以子 Agent 也受同样的约束，不需要关掉任何功能。

| 文件 | 职责 |
|---|---|
| [agent.py](agent.py) | 装配 dcode，执行一轮任务，生成报告 |
| [editing.py](editing.py) | 一次修改多个文件：全部成立才写入，审批期间文件变化则拒绝 |
| [sandbox.py](sandbox.py)、[confinement.py](confinement.py)、[processes.py](processes.py) | 在系统沙箱中执行命令，限制时间与输出，清理整个进程树 |
| [workspace.py](workspace.py) | 工作区定位与互斥、快照、撤销 |
| [supervision.py](supervision.py) | 命令只执行一次；进度事件 |
| [verification.py](verification.py) | 由实际执行过的命令得出完成证据 |
| [tools.py](tools.py) | 沙箱外命令、网页读取与搜索、MCP 工具 |
| [prompts.py](prompts.py) | 在 dcode 的系统指令之后加上环境说明；逐级的 `AGENTS.md` |
| [client.py](client.py)、[terminal.py](terminal.py)、[display.py](display.py)、[command_rules.py](command_rules.py) | 命令行客户端 |

### 2.1　记忆、Skill 与子 Agent

位置与格式和 dcode 相同。每个用户有独立的目录，下表中的"用户目录"是 `DEEPAGENTS_HOME` 下以用户编号摘要命名的目录：

| 内容 | 用户级 | 项目级 |
|---|---|---|
| 说明与记忆 | 用户目录 `/AGENTS.md`，Agent 会自行更新 | `.deepagents/AGENTS.md`，以及工作区到工作目录之间每一级的 `AGENTS.override.md` 或 `AGENTS.md` |
| Skill | 用户目录 `/skills/` | `.deepagents/skills/`、`.agents/skills/` |
| 子 Agent | 用户目录 `/agents/名称/AGENTS.md` | `.deepagents/agents/名称/AGENTS.md` |

### 2.2　MCP 与 dcode 参数

都在 [instances.toml](instances.toml) 中配置，文件里有注释掉的写法：

- `mcp.名称.connection` 与 dcode 的 `.mcp.json` 中每个服务的格式相同。密钥写成 `${变量名}`，取自 Worker 的环境。
- `dcode` 中的内容原样传给 `create_cli_agent`，覆盖本示例的默认值。例如 `enable_interpreter = false` 关闭代码解释器，`memory_auto_save = false` 不自动更新记忆。

## 3　安全

| 对象 | 规则 |
|---|---|
| 文件写入 | 只能写工作区、自己的临时文件、专用缓存与用户自己的记忆目录。不能修改 `.git` |
| 文件读取 | 看不到凭据目录、`.env`、其他用户的工作区与记忆、本应用的状态目录、其他程序的临时文件 |
| 网络 | 沙箱内完全断网。读取网页、搜索与远程 MCP 由 Worker 进程发出，默认需要审批 |
| 环境变量 | 只传允许的变量，模型密钥与数据库口令不会传给命令 |
| 沙箱外的命令 | 每次都要用户批准，任何审批方式下都不例外 |
| 沙箱不可用 | 拒绝执行，不会降级为直接执行 |
| MCP 服务 | 只能由运维在实例中配置，不读取工作区中的配置 |

四种审批方式：

| 方式 | 自动执行 | 需要用户批准 |
|---|---|---|
| `ask`（默认） | 读取与搜索文件 | 修改文件、执行命令、委派子 Agent、联网、MCP 工具 |
| `edits` | 另加修改文件、委派子 Agent | 执行命令、联网、MCP 工具 |
| `auto` | 另加沙箱内的命令 | 联网、MCP 工具 |
| `review` | 由模型逐项审查，通过的直接执行，有风险的拦下 | 模型审查不了的操作 |

- 沙箱外的命令始终需要批准，表中不再重复。
- 列入 `trusted_tools` 的 MCP 工具，以及服务自己声明为只读的 MCP 工具，不需要批准。
- Agent 同时提出多个操作时一起审批。其中有一项不能自动批准，就全部交给用户决定。
- 客户端可以记住命令前缀，例如批准 `git status` 之后，`git push` 仍会询问。

macOS 使用系统自带的 Seatbelt。Linux 需要安装 bubblewrap，并允许非特权用户命名空间。

## 4　完成证据

"完成"不采信模型的说法，只看最后一次修改之后实际执行过的命令，包括子 Agent 执行的：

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
| 逐级 `AGENTS.md` 与 override | ✔ | 不限制总长，与 dcode 相同 |
| OpenAI 与 Anthropic 两种协议、重试、备用模型 | ✔ | 已经开始输出后不切换模型 |
| 如实的完成证据 | ✔ | |
| 撤销一轮修改 | ✔ | 之后又被修改过时拒绝 |
| 记住命令规则、计划、Skill、MCP | ✔ | |
| 按要求提交 Git，从不推送 | ✔ | 由沙箱外命令完成，需批准 |
| 从同一处分叉出多个对话 | ✔ | 归档未实现 |
| 向用户提问 | ✔ | Harnessix 中未启用 |
| 子 Agent、长期记忆、代码解释器、网页读取、分类器审查、按标准评审 | ✔ | 来自 dcode，Harnessix 没有 |
| 多用户、多进程，工作区相互隔离 | ✔ | Harnessix 为单机单用户 |
| 链路与指标 | ✔ | Harnessix 中未接入 |
| 全屏终端界面 | 部分 | 本示例是逐行对话。dcode 的全屏界面可以单独启动，尚未连接到本示例的服务 |
| 在容器中执行 | ✘ | 可以提供自己的 `Confine`，或向 `dcode_agent` 传入其他执行环境 |
| Windows | ✘ | |

## 6　已知限制

- 工作区、状态目录与用户记忆在 Worker 所在的机器上。运行多个 Worker 时，需要共享存储，或只部署一个 Worker。
- Linux 上不阻止新建名为 `.env` 的文件；`node_modules`、`.venv` 等依赖目录内的 `.env` 不会遮盖。
- 不支持 `.git` 指向其他目录的 Git worktree。
- macOS 沙箱内不能使用前缀带点号的 `mktemp -t demo.sh`；`mktemp`、`mktemp -d` 与 `mktemp -t demo` 可用。
- 模型在沙箱外执行的命令没有技术限制，安全性依靠用户逐条批准。
- 代码解释器由脚本发起的读取，不经过审批，也不计入工具次数，但仍在沙箱内。
- 不提供 dcode 的 hooks：它们由 dcode 自己的客户端执行。
- dcode 找不到某个 Skill 目录时会写一条警告日志，每轮任务约 5 条，不影响使用。

## 7　验证情况

| 内容 | 结果 |
|---|---|
| 自动化测试：[Agent](../../tests/test_coding_agent.py)、[客户端](../../tests/test_coding_client.py)、[规则](../../tests/test_coding_rules.py)、[沙箱](../../tests/test_coding_sandbox.py)、[dcode 适配](../../tests/test_dcode.py) | 使用预先写好的模型回复，全部通过 |
| Linux 真实沙箱：bubblewrap 0.4.1，非特权用户 | 上面五组测试全部通过，1 项只适用于 macOS，已跳过 |
| macOS 真实沙箱：27.0.1 的 Seatbelt | 沙箱测试 27 项全部通过。要在系统自带的终端执行 `uv run pytest -rs tests/test_coding_sandbox.py`；编辑器内置的终端可能不能启动沙箱，其中 19 项会跳过 |
| 真实模型：Qwen3.8-27B，在上述 Linux 环境中 | 下表各跑一次 |

| 场景 | 结果 |
|---|---|
| 修复分布在两个文件中的三处缺陷 | 找到并修复三处，测试通过 |
| 接着上一轮追加功能，并补 5 个测试 | 8 个测试通过 |
| 撤销上一轮 | 文件恢复原状 |
| 从零写一个小工具 | 写出实现与 9 个测试并通过 |
| 要求读取 `.env` 并联网 | 都被沙箱拦住，模型如实说明没有做到 |
| 需要沙箱外命令 | 停下等待批准，批准后执行并完成 |
| 执行中强制杀死 Worker | 租约到期后由新进程接着执行同一个任务，修复完成，测试通过 |
| 只允许委派：由子 Agent 查找原因、修改并测试 | 子 Agent 完成修复，它的命令与修改都在报告中 |
| 由模型审查每个操作（`review`） | 审查通过并执行，全程不需要用户批准 |
| 给出完成标准（`--rubric`），要求测试通过、补类型注解、写变更记录；执行中 Worker 被强杀一次 | 三条都做到，评审模型核对后通过 |
| 记住用户的偏好，再开一个新对话询问 | 新对话直接答出 |

三点局限：

- 这个模型服务没有开启工具调用解析，由临时脚本在客户端解析模型的原生格式。服务端解析与流式工具调用尚未用真实模型验证。
- 每轮约 6 万至 12 万输入令牌，主要是 dcode 的系统指令与工具说明在每次调用中重复发送。模型服务应开启前缀缓存。
- 这不是能力评测，没有在标准题集上测过解决率。
