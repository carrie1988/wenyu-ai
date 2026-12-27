"""编程 Agent 的系统指令，以及从工作区读取的项目说明。"""

from datetime import date
from pathlib import Path

from deepagents_code.agent import get_system_prompt
from deepagents_code.project_utils import ProjectContext

# 每一级目录中的说明文件，只使用存在的第一个。
_FILES = ("AGENTS.override.md", "AGENTS.md")

# 加在 dcode 的系统指令之后，说明本示例特有的规则。
_ENVIRONMENT = """
### 执行环境

- 命令由 bash 在工作目录中执行，不必先切换目录；管道中任何一段失败，整条命令都算失败。
  退出码会随输出返回，不要追加 echo $? 或 || true，那样会掩盖失败，检查将被视为没有执行。
- execute 与文件工具在沙箱中执行：只能写工作区与临时目录，不能联网，不能读取凭据与 .env，
  不能修改 .git。被禁止的文件在沙箱中显示为空、设备或无权限，不代表文件本身有问题；
  需要其中的内容时请用户提供。
- 确实需要联网、安装依赖或提交 Git 时，用 run_on_host 并说明理由，由用户审批。
- 只有用户要求时才提交 Git，任何时候都不要推送。

### 修改与检查

- 相关的多处修改用 edit_files 放在同一次调用中，它要么全部生效，要么全部不改。
- 修改之后执行与改动相关的测试或检查；失败时找到原因并修复，再重新执行同一条命令。
- 任务有多个步骤时用 write_todos 记录计划并及时更新。
- 最后用简短的文字说明做了什么、检查结果如何、还有什么没有完成；没有执行过的检查要明确说明。
"""


def instructions(cwd: Path, *, search: bool) -> str:
    """生成系统指令：dcode 的指令，加上本示例的执行环境说明。

    Args:
        cwd: 工作目录。
        search: 是否提供搜索网页的工具。

    Returns:
        系统指令。
    """
    # dcode 不提供日期，模型写入记忆与变更记录时会编造。放在最后，不影响前面内容的缓存。
    today = f"\n今天是 {date.today().isoformat()}。\n"
    return get_system_prompt(cwd=cwd, has_tavily=search) + _ENVIRONMENT + today


class Project(ProjectContext):
    """项目位置。在 dcode 读取的 `AGENTS.md` 之外，增加工作区到工作目录之间各级的说明。"""

    def project_agent_md_paths(self) -> list[Path]:
        """列出项目说明，越靠近工作目录的越靠后。内容由沙箱读取，因此不必检查符号链接。

        Returns:
            存在的文件。每一级中 `AGENTS.override.md` 优先于 `AGENTS.md`。
        """
        root = self.project_root or self.user_cwd
        inner = self.user_cwd.relative_to(root).parts
        levels = [root.joinpath(*inner[:depth]) for depth in range(len(inner) + 1)]
        choices = [[root / ".deepagents" / "AGENTS.md"]]
        choices += [[level / name for name in _FILES] for level in levels]
        found = [next((path for path in paths if path.is_file()), None) for paths in choices]
        return [path for path in found if path]
