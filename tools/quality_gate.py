"""代码可读性门禁（R12）。检查长度上限、说明是否齐全与豁免数量，不判断说明写得对不对。

决策复杂度由 ruff 的 C901 规则检查，上限见 pyproject.toml。

用法: python -m tools.quality_gate [目录或文件 ...]
说明是否准确由非作者复核（V20），本工具通过不代表复核通过。
"""

import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterable, Iterator
from pathlib import Path

# 单个文件、类、函数的代码行上限，空行、注释和文档字符串不计。
MAX_FILE_LINES, MAX_CLASS_LINES, MAX_FUNCTION_LINES = 600, 100, 60
# 框架源码中允许的豁免标记数量，只能减少。每多一处豁免，就少一处自动检查。
MAX_EXEMPTIONS = 7
# 豁免检查的标记。
_EXEMPTION = re.compile(r"# (noqa|type: ignore|pragma: no cover)")
# 默认检查范围。
DEFAULT_PATHS = ("packages", "simulators", "examples", "tools", "tests")
# 类的字段说明写在字段上方注释中的基类。用文档字符串会改变对外 Schema。
COMMENTED_BASES = {"BaseModel", "Contract", "StrEnum", "Enum"}

type Function = ast.FunctionDef | ast.AsyncFunctionDef


class Module:
    """一个已解析的源文件。

    Attributes:
        path: 文件路径，用于报告。
        tree: 语法树。
        lines: 源码行。
        code: 含有代码的行号。
    """

    def __init__(self, path: Path) -> None:
        """读取并解析文件。

        Args:
            path: 文件路径。

        Raises:
            SyntaxError: 文件无法解析。
        """
        source = path.read_text(encoding="utf-8")
        self.path = path
        self.tree = ast.parse(source, str(path))
        self.lines = source.splitlines()
        self.code = _code_lines(source, self.tree)

    def size(self, node: ast.stmt) -> int:
        """统计一个定义的代码行数。

        Args:
            node: 类或函数。

        Returns:
            代码行数，包含装饰器。
        """
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        return len(self.code & set(range(start, (node.end_lineno or node.lineno) + 1)))

    def commented(self, node: ast.stmt) -> bool:
        """判断语句上方或行尾是否有注释。

        Args:
            node: 赋值语句或类定义。

        Returns:
            有注释为 True。
        """
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        above = self.lines[start - 2].strip() if start > 1 else ""
        return above.startswith("#") or "  # " in self.lines[(node.end_lineno or start) - 1]


def _code_lines(source: str, tree: ast.Module) -> set[int]:
    """找出含有代码的行，排除注释与文档字符串。

    Args:
        source: 源码。
        tree: 语法树。

    Returns:
        行号集合。
    """
    skipped = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    lines: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in skipped and token.type != tokenize.ENDMARKER:
            lines.update(range(token.start[0], token.end[0] + 1))
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | Function.__value__) and ast.get_docstring(
            node
        ):
            doc = node.body[0]
            lines -= set(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    return lines


def check_module(module: Module) -> Iterator[str]:
    """检查一个文件。

    Args:
        module: 已解析的文件。

    Yields:
        每个问题一行说明。
    """
    if not ast.get_docstring(module.tree):
        yield "1: 缺少模块说明"
    if len(module.code) > MAX_FILE_LINES:
        yield f"1: 文件 {len(module.code)} 行，上限 {MAX_FILE_LINES}"
    for node in module.tree.body:
        assigned = isinstance(node, ast.Assign | ast.AnnAssign | ast.TypeAlias)
        if assigned and not _exempt(node) and not module.commented(node):
            yield f"{node.lineno}: 模块级变量缺少说明"
    for item in ast.walk(module.tree):
        if isinstance(item, ast.ClassDef):
            yield from _check_class(module, item)
        elif isinstance(item, Function.__value__):
            yield from _check_function(module, item)


def check_exemptions(modules: Iterable[Module]) -> Iterator[str]:
    """检查框架源码中的豁免标记是否超出数量。

    Args:
        modules: 全部已解析的文件。

    Yields:
        超出时逐个列出位置。
    """
    found = [
        f"{module.path}:{number}: 豁免标记"
        for module in modules
        if "packages" in module.path.parts
        for number, line in enumerate(module.lines, 1)
        if _EXEMPTION.search(line)
    ]
    if len(found) > MAX_EXEMPTIONS:
        yield from (f"{place}，共 {len(found)} 处，上限 {MAX_EXEMPTIONS}" for place in found)


def _exempt(node: ast.stmt) -> bool:
    """判断模块级语句是否不需要单独说明。

    `__all__` 含义固定；契约声明（如 `Tool(...)`）的每个参数已在契约中说明；
    类型别名的含义由名称表达。

    Args:
        node: 模块级赋值。

    Returns:
        不需要说明为 True。
    """
    if isinstance(node, ast.TypeAlias):
        return True
    if isinstance(node, ast.Assign):
        name = node.targets[0]
        if isinstance(name, ast.Name) and name.id == "__all__":
            return True
    value = getattr(node, "value", None)
    return isinstance(value, ast.Call) and bool(value.keywords)


def _check_class(module: Module, node: ast.ClassDef) -> Iterator[str]:
    """检查类的长度与类说明，再逐个检查字段。

    Args:
        module: 所在文件。
        node: 类定义。

    Yields:
        每个问题一行说明。
    """
    if (size := module.size(node)) > MAX_CLASS_LINES:
        yield f"{node.lineno}: 类 {node.name} {size} 行，上限 {MAX_CLASS_LINES}"
    bases = {b.id for b in node.bases if isinstance(b, ast.Name)}
    document = ast.get_docstring(node) or ""
    if not bases & COMMENTED_BASES:
        if not document:
            yield f"{node.lineno}: 类 {node.name} 缺少说明"
    elif document:
        yield f"{node.lineno}: 类 {node.name} 的说明应写成上方注释，避免改变对外 Schema"
    elif not module.commented(node):
        yield f"{node.lineno}: 类 {node.name} 缺少上方注释"
    yield from _check_fields(module, node, document)


def _check_fields(module: Module, node: ast.ClassDef, document: str) -> Iterator[str]:
    """检查每个字段是否在注释或类说明中解释过。

    Args:
        module: 所在文件。
        node: 类定义。
        document: 类的文档字符串，没有则为空。

    Yields:
        每个问题一行说明。
    """
    for field in node.body:
        if isinstance(field, ast.Assign | ast.AnnAssign):
            target = field.target if isinstance(field, ast.AnnAssign) else field.targets[0]
            name = ast.unparse(target)
            if not module.commented(field) and f"{name}:" not in document:
                yield f"{field.lineno}: 字段 {node.name}.{name} 缺少说明"


def _check_function(module: Module, node: Function) -> Iterator[str]:
    """检查函数的长度与说明。

    测试函数和局部函数只要求首句说明；其他函数还要求参数与返回值齐全。

    Args:
        module: 所在文件。
        node: 函数定义。

    Yields:
        每个问题一行说明。
    """
    if (size := module.size(node)) > MAX_FUNCTION_LINES:
        yield f"{node.lineno}: 函数 {node.name} {size} 行，上限 {MAX_FUNCTION_LINES}"
    document = ast.get_docstring(node)
    if not document:
        yield f"{node.lineno}: 函数 {node.name} 缺少说明"
    elif not node.name.startswith("test_") and not _is_local(module, node):
        yield from _check_signature(node, document)


def _check_signature(node: Function, document: str) -> Iterator[str]:
    """检查参数与返回值是否都有说明。

    Args:
        node: 函数定义。
        document: 函数的文档字符串。

    Yields:
        每个问题一行说明。
    """
    for name in _parameters(node.args):
        if f"\n    {name}: " not in document:
            yield f"{node.lineno}: 函数 {node.name} 的参数 {name} 缺少说明"
    returns = ast.unparse(node.returns) if node.returns else "None"
    # 属性用首句说明含义，不重复写返回值。
    is_property = any(ast.unparse(item) == "property" for item in node.decorator_list)
    explained = "Returns:" in document or "Yields:" in document
    if returns not in ("None", "Never") and not is_property and not explained:
        yield f"{node.lineno}: 函数 {node.name} 缺少返回值说明"


def _parameters(signature: ast.arguments) -> list[str]:
    """列出需要说明的参数名。

    Args:
        signature: 函数签名。

    Returns:
        参数名，包含可变参数，不含 `self` 与 `cls`。
    """
    parameters = [*signature.posonlyargs, *signature.args, *signature.kwonlyargs]
    parameters += [extra for extra in (signature.vararg, signature.kwarg) if extra]
    return [item.arg for item in parameters if item.arg not in ("self", "cls")]


def _is_local(module: Module, node: Function) -> bool:
    """判断函数是否定义在另一个函数内部。

    Args:
        module: 所在文件。
        node: 函数定义。

    Returns:
        是局部函数为 True。
    """
    return any(
        isinstance(outer, Function.__value__)
        and outer is not node
        and outer.lineno < node.lineno <= (outer.end_lineno or 0)
        for outer in ast.walk(module.tree)
    )


def main(arguments: list[str]) -> int:
    """检查指定范围并输出全部问题。

    Args:
        arguments: 目录或文件；为空时使用默认范围。

    Returns:
        退出码，发现问题或没有找到文件时为 1。
    """
    files: list[Path] = []
    for item in map(Path, arguments or DEFAULT_PATHS):
        files += [item] if item.is_file() else sorted(item.rglob("*.py"))
    files = [f for f in files if ".venv" not in f.parts and f.stat().st_size > 0]
    modules = [Module(path) for path in files]
    problems = [f"{module.path}:{text}" for module in modules for text in check_module(module)]
    problems += check_exemptions(modules)
    print("\n".join([*problems, f"检查 {len(files)} 个文件，{len(problems)} 个问题"]))
    return 1 if problems or not files else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
