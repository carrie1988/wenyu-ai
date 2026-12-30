# AgentWeft（问语·智纬）

企业 Agent 应用框架：用声明和普通的 LangGraph 代码写业务，由框架负责任务恢复、审批写入、权限、预算、观测和评测。

| 你是 | 从这里开始 |
|---|---|
| 业务研发 | [应用开发指南](docs/05-应用开发指南.md)，对照[公告示例](examples/notices)阅读 |
| 想做编程 Agent 或长时间自主 Agent | [编程 Agent 示例](examples/coding/README.md) |
| 架构与评审 | [总体架构](docs/01-框架方案设计.md)、[验收目标](docs/02-验收目标.md) |
| 前端与接入方 | [接口与契约](docs/03-接口与契约设计.md)，或运行后打开 http://127.0.0.1:8720/docs |
| 运维与安全 | [容器化安装部署](docs/10-容器化安装部署方案.md)、[部署、安全与运维设计](docs/06-部署安全与运维设计.md)、[可观测性](docs/07-可观测性设计.md) |
| 测试与评测 | [评测体系](docs/08-评测体系设计.md) |
| 框架研发与评审人 | [合入门禁](docs/09-合入门禁.md) |

**当前阶段**：框架、评测包、两个示例和本地开发环境已实现并通过自动化测试。尚未在公司环境运行，没有接入真实业务，详见[验收状态](docs/02-验收目标.md)第 8 节。

许可证：[Apache-2.0](LICENSE)。

## 准备

需要 [uv](https://docs.astral.sh/uv/) 和 [just](https://just.systems/)。Python 3.14 和 PostgreSQL 16 都由 uv 安装，不需要 Docker。

```bash
just setup    # 安装开发环境
just up       # 启动数据库、下游模拟器、接口、Worker 与执行器，运行公告示例
just check    # 每次提交前的检查，约 40 秒
```

企业网络需要代理时，设置 `HTTPS_PROXY` 后再执行 `just setup`。

## 试一次完整流程

发布一则公告：由模型起草，等待审批，然后写入下游。第一条命令让下游在写入成功后丢失响应，观察框架怎样避免重复写入。

```bash
SIM="curl -s --unix-socket .dev/downstream.sock -H Content-Type:application/json"
API="curl -s --unix-socket .dev/api.sock -H Content-Type:application/json"

$SIM -X PUT http://sim/_sim/behaviour -d '{"faults":["lost_response"]}'

# alice 启动任务，得到 run_id
$API -H "Authorization: Bearer alice" -H "Idempotency-Key: demo-0001" \
  -d '{"input":{"text":"周六上午停水"}}' http://local/v1/apps/notice-publishing/runs

# bob 查看待审批的内容，得到 approval_id、params_digest 与 action_id，然后批准
$API -H "Authorization: Bearer bob" http://local/v1/approvals
$API -H "Authorization: Bearer bob" -d '{"approve":true,"params_digest":"…"}' \
  http://local/v1/approvals/审批编号/decision

# 动作记录依次为 dispatch、unknown、reconcile、succeeded；下游只有一条公告
$API -H "Authorization: Bearer alice" http://local/v1/actions/动作编号
$SIM http://sim/_sim/records
```

故障名称见 [faults.py](simulators/src/downstream_sim/faults.py)。

## 常用命令

| 命令 | 用途 |
|---|---|
| `just` | 列出全部命令 |
| `just up` / `down` / `status` / `logs` | 启动、停止、查看状态与日志。停止后数据保留 |
| `just coding-up` | 改为运行编程 Agent 示例 |
| `just reset` | 清空本地数据库。迁移脚本有变化时需要执行，再 `just up` |
| `just psql` | 进入本地数据库 |
| `just fix` | 整理格式和导入顺序 |
| `just test [参数]` | 运行测试，使用独立的临时数据库，不依赖 `just up` |
| `just gate` | 合入主分支前的全部检查，约 3 分钟，见[合入门禁](docs/09-合入门禁.md) |
| `just mutation` | 逐个改坏数据库函数的关键逻辑，确认测试能发现 |
| `just performance` | 与主分支交替测量，确认没有变慢 |
| `just deploy 节点` | 构建镜像并发布到 k3s 调测节点，见[部署说明](deploy/README.md) |

运行自己的应用：设置环境变量 `AGENTWEFT_PLATFORM` 与 `AGENTWEFT_INSTANCES` 后执行 `just up`。

## 本地服务

| 服务 | 地址 | 说明 |
|---|---|---|
| 接口 | http://127.0.0.1:8720/docs ，或套接字 `.dev/api.sock` | 端口用 `AGENTWEFT_API_PORT` 修改。令牌就是用户名：`alice` 发起，`bob` 审批，`ops` 运维 |
| 下游模拟器 | http://127.0.0.1:8710/docs ，或套接字 `.dev/downstream.sock` | 文章查询、写入、模型，以及路径为 `/mcp` 的 MCP 服务。数据在内存中，重启清空。端口用 `AGENTWEFT_SIM_PORT` 修改 |
| PostgreSQL 16 | Unix 套接字，目录 `.dev/pg` | 不监听网络端口。账号的权限与线上角色一致 |

## 目录

| 目录 | 内容 |
|---|---|
| [packages/agentweft](packages/agentweft/src/agentweft) | 框架，含数据库迁移脚本 |
| [packages/evaluation](packages/evaluation/src/agentweft_eval) | 评测包，只装在评测环境 |
| [examples/notices](examples/notices) | 公告示例：短请求、长任务、Agent、审批写入、Skill、MCP、评测 |
| [examples/coding](examples/coding) | 编程 Agent 示例，引擎是 dcode |
| [simulators](simulators/src/downstream_sim) | 下游模拟器，支持故障注入 |
| [tests](tests) | 测试 |
| [tools](tools) | 本地环境、合入门禁、变异检查 |
| [docs](docs) | 设计文档、实验记录与参考资料 |

部分源码由 Harnessix 改造而来，来源与许可见 [PROVENANCE.md](PROVENANCE.md)。

## 代码要求

九项指标与执行方法见[合入门禁](docs/09-合入门禁.md)。由 `just check` 强制执行：文件不超过 600 行，类不超过 100 行，函数不超过 60 行，决策复杂度不超过 12；模块、类、字段、参数、返回值和常量都要有说明；类型检查使用严格模式；依赖方向见 [pyproject.toml](pyproject.toml) 中的 `importlinter`。
