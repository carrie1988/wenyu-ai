"""沙箱策略：命令能读写什么、能看到哪些环境变量，以及如何转换成系统沙箱的参数。

策略与拒读清单移植自 Harnessix 的原生进程沙箱（见 PROVENANCE.md），并做了精简。与原实现相比，
增加了对其他用户工作区与共用临时目录的隔离，默认不放行本机端口。
"""

import os
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

# 保存凭据、登录状态或命令历史的位置，相对用户目录。命令既不能读也不能写。
_CREDENTIALS = (
    *(".ssh", ".gnupg", ".netrc", ".git-credentials", ".config/gh"),
    *(".npmrc", ".yarnrc.yml", ".pypirc", ".cargo/credentials", ".cargo/credentials.toml"),
    *(".docker", ".m2/settings.xml", ".gradle/gradle.properties"),
    *(".aws", ".config/gcloud", ".azure", ".kube", ".terraform.d/credentials.tfrc.json"),
    *(".zsh_history", ".bash_history", ".python_history", ".node_repl_history"),
    *(".psql_history", ".mysql_history", ".claude", ".codex"),
    # macOS 的钥匙串与浏览器。
    *("Library/Keychains", "Library/Cookies", "Library/Safari"),
    *("Library/Application Support/Google/Chrome", "Library/Application Support/Firefox"),
    *("Library/Application Support/Microsoft Edge", "Library/Application Support/BraveSoftware"),
    # Linux 的密钥环与浏览器。
    *(".local/share/keyrings", ".mozilla", ".config/google-chrome", ".config/chromium"),
    *(".config/microsoft-edge", ".config/BraveSoftware"),
)
# 可以传给命令的环境变量。Worker 的环境中有模型密钥与数据库口令，因此只列出允许的。
_INHERITED = frozenset(
    {
        *("HOME", "USER", "LOGNAME", "SHELL", "PATH", "LANG", "TERM", "TZ"),
        *("JAVA_HOME", "GOPATH", "GOROOT", "GOPROXY", "GOFLAGS", "GOPRIVATE", "GONOSUMDB"),
        *("CARGO_HOME", "RUSTUP_HOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"),
        *("PYENV_ROOT", "NVM_DIR", "PNPM_HOME", "DEVELOPER_DIR", "SDKROOT"),
    }
)
# 只传给沙箱外命令的环境变量。
_HOST_ONLY = frozenset(
    {
        *("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"),
        *("http_proxy", "https_proxy", "all_proxy", "no_proxy"),
        *("CI", "NODE_EXTRA_CA_CERTS", "COREPACK_HOME", "PLAYWRIGHT_BROWSERS_PATH", "TMPDIR"),
    }
)
# 指向私有目录的缓存变量：命令不能写用户目录中的缓存。
_CACHES = {
    "XDG_CACHE_HOME": "xdg",
    "PIP_CACHE_DIR": "pip",
    "UV_CACHE_DIR": "uv",
    "npm_config_cache": "npm",
    "YARN_CACHE_FOLDER": "yarn",
    "GOCACHE": "go-build",
}

# macOS 上名字解析、用户信息、日志与临时目录所需的最少系统服务，不含钥匙串与剪贴板。
_MACH_SERVICES = (
    "com.apple.bsd.dirhelper",
    "com.apple.cfprefsd.agent",
    "com.apple.cfprefsd.daemon",
    "com.apple.diagnosticd",
    "com.apple.logd",
    "com.apple.system.DirectoryService.libinfo_v1",
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.system.opendirectoryd.libinfo",
)
# Seatbelt 策略的开头：默认拒绝，放行进程创建、整机读取与少数设备文件。
_SEATBELT_BASE = (
    "(version 1)",
    "(deny default)",
    "(allow process-exec)",
    "(allow process-fork)",
    "(allow signal (target same-sandbox))",
    "(allow process-info* (target same-sandbox))",
    "(allow sysctl-read)",
    "(allow user-preference-read)",
    "(allow ipc-posix-sem)",
    "(allow ipc-posix-shm)",
    "(allow pseudo-tty)",
    f"(allow mach-lookup {' '.join(f'(global-name "{name}")' for name in _MACH_SERVICES)})",
    "(allow file-read*)",
    '(allow file-write* file-ioctl (literal "/dev/null") (literal "/dev/zero")'
    ' (literal "/dev/tty") (literal "/dev/dtracehelper") (literal "/dev/ptmx")'
    ' (regex #"^/dev/fd/") (regex #"^/dev/ttys[0-9]+$"))',
)
# 名为 `.env` 或 `.env.*` 的普通文件，不区分大小写；同名的虚拟环境目录不受影响。
_SEATBELT_ENV_FILES = (
    '(deny file-read* file-write* (require-all (regex #"/\\.[Ee][Nn][Vv](\\.[^/]*)?$")'
    " (vnode-type REGULAR-FILE)))"
)
# `confstr` 中当前用户临时目录的编号。本机的全部程序共用它，因此不能整个放行：其中的 `xcrun_db`
# 决定了沙箱外的 `git` 与 `clang` 实际执行哪个程序。
_DARWIN_USER_TEMP_DIR = 65537
# macOS 自带的 `mktemp` 不读 TMPDIR，只在共用的临时目录中创建文件，名称以点号与 10 个随机字符结尾。
# 目录本身不能列出，因此命令无法得知其他程序的随机名称。前缀不允许含点号，否则会放行
# `com.apple.calaccessd` 这类固定名称的目录；代价是 `mktemp -t demo.sh` 不可用。
_SEATBELT_MKTEMP = f'(regex #"/T/[^/.]+\\.{"[A-Za-z0-9]" * 10}(/|$)")'

# 查找 `.env` 时不进入的依赖与构建目录。
_SKIPPED = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__", "target", "build", "dist", ".tox"}
)
# 查找 `.env` 时最多检查的条目数，超过时拒绝执行，而不是漏掉一部分。
_MAX_ENTRIES = 200_000


@dataclass(frozen=True, slots=True)
class Boundary:
    """一个工作区的沙箱边界，路径都已解析符号链接。

    Attributes:
        workspace: 工作区，可读写；其中的 `.git` 只读。
        private: 私有目录，可读写，存放临时文件、缓存与命令输出。
        memory: 用户的记忆、Skill 与子 Agent 目录，可读写。
        plugins: 运维安装的 dcode 插件，只读。
        hidden: 除以上几处外都不可见的目录：其他用户的工作区与记忆，以及本应用的状态。
        home: 用户目录，用来确定凭据的位置。
        loopback: 是否允许访问本机端口，只影响 macOS。
    """

    workspace: Path
    private: Path
    memory: Path
    plugins: Path
    hidden: tuple[Path, ...]
    home: Path
    loopback: bool = False

    @property
    def writable(self) -> tuple[Path, ...]:
        """可以读写的目录。"""
        return self.workspace, self.private, self.memory

    @property
    def credentials(self) -> tuple[Path, ...]:
        """凭据所在的位置，包括目前还不存在的。"""
        return tuple(self.home / name for name in _CREDENTIALS)

    def environment(self) -> dict[str, str]:
        """生成沙箱内命令的环境变量。

        Returns:
            环境变量，临时目录与缓存指向私有目录。
        """
        caches = {name: str(self.private / "cache" / part) for name, part in _CACHES.items()}
        temporary = dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(self.private / "tmp"))
        return _inherited(_INHERITED) | caches | temporary


def host_environment() -> dict[str, str]:
    """生成沙箱外命令的环境变量。同样不含密钥，但可以使用网络代理。

    Returns:
        环境变量。
    """
    return _inherited(_INHERITED | _HOST_ONLY)


def _inherited(names: frozenset[str]) -> dict[str, str]:
    """从当前进程取得允许传递的环境变量。

    Args:
        names: 允许的名称；区域设置始终允许。

    Returns:
        环境变量。
    """
    return {name: value for name, value in os.environ.items() if name in names or name[:3] == "LC_"}


# 把命令放进沙箱：由边界、工作目录与命令得出实际执行的命令。
type Confine = Callable[[Boundary, Path, Sequence[str]], Sequence[str]]


def system_confinement() -> Confine | None:
    """选择本机可用的系统沙箱。

    Returns:
        沙箱；没有可用的沙箱时为 None，此时不得执行命令。
    """
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return seatbelt
    if sys.platform == "linux" and shutil.which("bwrap"):
        return bubblewrap
    return None


def seatbelt(boundary: Boundary, cwd: Path, command: Sequence[str]) -> list[str]:
    """生成 macOS 的沙箱命令。工作目录由启动进程时指定。

    同一操作以最后一条匹配的规则为准，因此放行都写在前面，拒绝都写在后面。路径通过参数传入，
    不拼进策略文本，路径中的任何字符都不能改变策略。

    Args:
        boundary: 边界。
        cwd: 工作目录，未使用。
        command: 要执行的命令。

    Returns:
        实际执行的命令。
    """
    parameters: dict[str, Path] = {}

    def subpaths(*paths: Path) -> str:
        """登记路径参数。

        Args:
            paths: 路径。

        Returns:
            引用这些参数的策略片段。
        """
        names = [f"P{len(parameters) + index}" for index in range(len(paths))]
        parameters.update(zip(names, paths, strict=True))
        return " ".join(f'(subpath (param "{name}"))' for name in names)

    shared = Path(os.confstr(_DARWIN_USER_TEMP_DIR) or "/private/tmp").resolve()
    writable = f"{subpaths(*boundary.writable)} (require-all {subpaths(shared)} {_SEATBELT_MKTEMP})"
    # `git` 等命令要读取 `xcrun_db` 才能找到实际的程序。
    visible = f"(require-any {writable} {subpaths(boundary.plugins, shared / 'xcrun_db')})"
    hidden = subpaths(*boundary.hidden, shared, Path("/private/tmp"))
    rules = [
        *_SEATBELT_BASE,
        f"(allow file-write* {writable})",
        f"(allow network* (local unix-socket {subpaths(boundary.private)}))",
        f"(allow network* (remote unix-socket {subpaths(boundary.private)}))",
    ]
    if boundary.loopback:
        rules += [
            '(allow network* (local ip "localhost:*"))',
            '(allow network-outbound (remote ip "localhost:*"))',
        ]
    rules += [
        f"(deny file-write* {subpaths(boundary.workspace / '.git')})",
        # 属性仍可查询，否则程序逐级解析工作区路径时会失败；目录内容与文件内容不可读。
        "(deny file-read-data file-read-xattr file-write*"
        f" (require-all (require-any {hidden}) (require-not {visible})))",
        f"(deny file-read* file-write* {subpaths(*boundary.credentials)})",
        _SEATBELT_ENV_FILES,
    ]
    defined = [f"-D{name}={path}" for name, path in parameters.items()]
    return ["/usr/bin/sandbox-exec", "-p", "\n".join(rules), *defined, *command]


def bubblewrap(boundary: Boundary, cwd: Path, command: Sequence[str]) -> list[str]:
    """生成 Linux 的沙箱命令。

    后挂载的覆盖先挂载的，因此顺序是：整机只读、隐藏目录、可写目录、只读的 `.git`、凭据与 `.env`。

    Args:
        boundary: 边界。
        cwd: 工作目录。
        command: 要执行的命令。

    Returns:
        实际执行的命令。

    Raises:
        PermissionError: 工作区过大，无法找出全部 `.env`。
    """
    arguments = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
    arguments += ["--cap-drop", "ALL", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    # 系统运行目录中有 Docker、D-Bus 与 ssh-agent 的套接字。
    system = [Path("/", name) for name in ("tmp", "run", "var/run")]
    for path in (*system, *boundary.hidden):
        if path.is_dir() and not path.is_symlink():
            arguments += ["--tmpfs", str(path)]
    for path in boundary.writable:
        arguments += ["--bind", str(path), str(path)]
    if boundary.plugins.is_dir():
        arguments += ["--ro-bind", str(boundary.plugins), str(boundary.plugins)]
    if (git := boundary.workspace / ".git").exists():
        arguments += ["--ro-bind", str(git), str(git)]
    for path in (*boundary.credentials, *_env_files(boundary.workspace)):
        target = path.resolve()
        if target.is_dir():
            arguments += ["--tmpfs", str(target)]
        elif target.exists():
            arguments += ["--ro-bind", "/dev/null", str(target)]
    return [*arguments, "--chdir", str(cwd), "--", *command]


def _env_files(workspace: Path) -> Iterator[Path]:
    """找出工作区内的 `.env` 文件，不跟随符号链接，不进入依赖与构建目录。

    Args:
        workspace: 工作区。

    Yields:
        文件路径。

    Raises:
        PermissionError: 条目过多。
    """
    seen = 0
    for directory, children, files in os.walk(workspace):
        seen += len(children) + len(files)
        if seen > _MAX_ENTRIES:
            raise PermissionError("工作区文件过多，无法确认其中的 .env 都已遮盖")
        children[:] = [name for name in children if name not in _SKIPPED]
        for name in files:
            if name.lower() == ".env" or name.lower().startswith(".env."):
                yield Path(directory, name)
