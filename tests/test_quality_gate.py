"""门禁自身的边界测试：刚好达到上限时通过，超过一行或一个分支就阻断。"""

from pathlib import Path

import pytest

from tools.quality_gate import MAX_EXEMPTIONS, Module, check_module, main


def problems(tmp_path: Path, source: str) -> list[str]:
    """检查一段源码。

    Args:
        tmp_path: 临时目录。
        source: 源码。

    Returns:
        问题列表。
    """
    path = tmp_path / "sample.py"
    path.write_text(source, encoding="utf-8")
    return list(check_module(Module(path)))


def function(lines: int, indent: str = "") -> str:
    """生成指定长度的函数。

    Args:
        lines: 代码行数，包含函数头。
        indent: 整体缩进。

    Returns:
        函数源码。
    """
    body = ["    x = 1"] * (lines - 1)
    text = [
        "def sample(x: int) -> None:",
        '    """示例。',
        "",
        "    Args:",
        "        x: 值。",
        '    """',
    ]
    return "\n".join(indent + line for line in [*text, *body]) + "\n"


@pytest.mark.parametrize(
    ("source", "blocked"),
    [
        (function(60), False),
        (function(61), True),
        ('class A:\n    """示例。"""\n\n' + function(50, indent="    ") * 2, True),
        ("\n".join(["# 值", "V = 1"] * 599) + "\n", False),
        ("\n".join(["# 值", "V = 1"] * 601) + "\n", True),
    ],
)
def test_limits_are_exact(tmp_path: Path, source: str, blocked: bool) -> None:
    """长度上限精确到一行。"""
    assert bool(problems(tmp_path, f'"""示例。"""\n\n{source}')) is blocked


@pytest.mark.parametrize(
    "source",
    [
        "x = 1\n",
        '"""示例。"""\n\nx = 1\n',
        '"""示例。"""\n\n\ndef f() -> None:\n    pass\n',
        '"""示例。"""\n\n\ndef f(a: int) -> int:\n    """首句。"""\n    return a\n',
        '"""示例。"""\n\n\nclass A:\n    pass\n',
        '"""示例。"""\n\n\n# 说明\nclass A(BaseModel):\n    x: int\n',
        '"""示例。"""\n\n\nclass A(BaseModel):\n    """会改变 Schema。"""\n',
    ],
)
def test_missing_explanations_are_blocked(tmp_path: Path, source: str) -> None:
    """模块、变量、函数、参数、返回值、类与字段缺少说明时都会阻断。"""
    assert problems(tmp_path, source)


@pytest.mark.parametrize(("count", "blocked"), [(MAX_EXEMPTIONS, 0), (MAX_EXEMPTIONS + 1, 1)])
def test_exemptions_cannot_grow(tmp_path: Path, count: int, blocked: int) -> None:
    """框架源码中的豁免标记超过上限时阻断，其他目录不受影响。"""
    for folder, expected in (("packages", blocked), ("examples", 0)):
        path = tmp_path / folder / "sample.py"
        path.parent.mkdir()
        path.write_text('"""示例。"""\n' + "print(1)  # noqa: T201\n" * count, "utf-8")
        assert main([str(path)]) == expected


def test_empty_scope_is_not_a_pass(tmp_path: Path) -> None:
    """没有找到任何文件时判定失败，防止配置错误被当成通过。"""
    assert main([str(tmp_path)]) == 1
