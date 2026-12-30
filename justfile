# 开发命令。执行 just 查看列表。

# 显示全部命令
default:
    @just --list --unsorted

# 安装开发环境
setup:
    uv sync --locked

# 启动数据库、下游模拟器、接口、Worker 与执行器，运行公告示例
up:
    uv run --locked python -m tools.devstack up

# 改为运行编程 Agent 示例，模型地址等环境变量见 examples/coding/README.md
coding-up: down
    DEEPAGENTS_HOME="${DEEPAGENTS_HOME:-$HOME/.agentweft/dcode}" \
    AGENTWEFT_PLATFORM=examples.coding.local:platform \
    AGENTWEFT_INSTANCES=examples/coding/instances.toml \
    uv run --locked python -m tools.devstack up

# 停止本地环境，保留数据
down:
    uv run --locked python -m tools.devstack down

# 查看本地环境状态与访问地址
status:
    uv run --locked python -m tools.devstack status

# 查看各进程最近的日志
logs:
    uv run --locked python -m tools.devstack logs

# 停止本地环境并清空数据库
reset:
    uv run --locked python -m tools.devstack reset

# 进入本地数据库命令行
psql:
    uv run --locked python -m tools.devstack psql

# 构建镜像并发布到 k3s 调测节点，例如 just deploy root@节点地址，说明见 deploy/README.md
deploy node:
    uv lock --check
    rsync -a --delete --delete-excluded --exclude=__pycache__ \
        .dockerignore pyproject.toml uv.lock packages simulators examples deploy {{node}}:/opt/agentweft/
    ssh {{node}} /opt/agentweft/deploy/release.sh

# 自动整理格式与导入顺序
fix:
    uv run --locked ruff check --fix .
    uv run --locked ruff format .

# 运行测试，使用独立的临时数据库
test *args:
    uv run --locked pytest -n auto {{args}}

# 每次提交前的检查：代码要求、重复代码、全部测试与覆盖率
check:
    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked mypy
    uv run --locked lint-imports
    uv run --locked python -m tools.quality_gate
    uv run --locked pylint packages/agentweft/src/agentweft packages/evaluation/src/agentweft_eval
    uv run --locked pytest -n auto --cov --cov-report=term

# 合入主分支前的全部检查，规则见 docs/09-合入门禁.md
gate base="main": check mutation race (performance base)

# 并发测试加到 1000 轮
race:
    RACE_ROUNDS=1000 uv run --locked pytest -n auto tests/test_runs.py

# 与指定版本交替测量，确认没有变慢
performance base="main":
    uv run --locked python -m tools.performance_gate {{base}}

# 故意改坏数据库函数，确认测试能发现
mutation:
    uv run --locked python -m tools.mutation_check
