# 两个镜像：`platform` 运行框架的全部角色，用命令选择；`simulator` 是调测用的下游模拟器。
# 在仓库根目录构建：docker build -f deploy/Dockerfile --target platform .
#
# 参数 DOCKER_HUB、GHCR、PYPI_INDEX、PYPI_FILES 可以指向镜像站。基础镜像固定了官方摘要，运行依赖按
# uv.lock 核对校验值，镜像站无法改变它们。只有打包工具 hatchling 不在锁文件中，直接信任镜像站。
ARG DOCKER_HUB=docker.io
ARG GHCR=ghcr.io

FROM ${GHCR}/astral-sh/uv@sha256:3b368e735c0227077902233a73c5ba17a3c2097ecdd83049cbaf2aa83adc8a20 AS uv

# python:3.14-slim-trixie
FROM ${DOCKER_HUB}/library/python@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS python

FROM python AS build
ARG PYPI_INDEX=https://pypi.org/simple
ARG PYPI_FILES=https://files.pythonhosted.org
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 \
    UV_DEFAULT_INDEX=${PYPI_INDEX}
WORKDIR /app
# 使用 --frozen：锁文件是否过期由发布前的 `uv lock --check` 检查。
# 先只安装第三方依赖。只改业务代码时，这一层不必重新下载。
COPY pyproject.toml uv.lock ./
COPY packages/agentweft/pyproject.toml packages/agentweft/
COPY packages/evaluation/pyproject.toml packages/evaluation/
COPY simulators/pyproject.toml simulators/
RUN sed -i "s#https://files.pythonhosted.org#${PYPI_FILES}#g" uv.lock

FROM build AS platform-build
RUN uv sync --frozen --no-default-groups --group examples --no-install-workspace
COPY packages packages
COPY simulators simulators
RUN uv sync --frozen --no-default-groups --group examples --no-editable

FROM build AS simulator-build
RUN uv sync --frozen --package downstream-sim --no-default-groups --no-install-workspace
COPY packages packages
COPY simulators simulators
RUN uv sync --frozen --package downstream-sim --no-default-groups --no-editable

FROM python AS runtime
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin agentweft
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
USER 10001

FROM runtime AS simulator
COPY --from=simulator-build /app/.venv .venv
ENTRYPOINT ["python", "-m", "downstream_sim"]

FROM runtime AS platform
COPY --from=platform-build /app/.venv .venv
COPY examples examples
ENTRYPOINT ["python", "-m", "agentweft"]
