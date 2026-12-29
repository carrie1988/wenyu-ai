# AgentWeft（问语·智纬）

企业 Agent 应用框架：用声明和普通的 LangGraph 代码写业务，由框架负责任务恢复、审批写入、权限、预算、观测和评测。

```bash
pip install "agentweft[runtime]"           # 任务执行与 HTTP 服务
pip install "agentweft[runtime,coding]"    # 另外包含编程 Agent（dcode）
```

需要 Python 3.14 与 PostgreSQL 16。用法见[应用开发指南](https://github.com/carrie1988/wenyu-ai/blob/main/docs/05-应用开发指南.md)。

`coding` 会一并安装 dcode 的依赖 `langgraph-api`（Elastic License 2.0）。只有 dcode 自带的终端界面使用它，AgentWeft 不使用。

许可证：Apache-2.0。
