"""执行数据库迁移。迁移脚本随框架发布，已应用的脚本不可修改。"""

import hashlib
from pathlib import Path

import psycopg

# 迁移脚本目录，按文件名顺序执行。
SCRIPTS = Path(__file__).parent / "migrations"
# 防止多个进程同时迁移的咨询锁编号。
_LOCK = 7_240_091


def migrate(dsn: str) -> list[str]:
    """执行尚未应用的迁移。

    Args:
        dsn: 数据库所有者的连接串，需要有创建角色的权限。

    Returns:
        本次执行的脚本名；没有新脚本时为空列表。

    Raises:
        RuntimeError: 已应用的脚本内容发生变化。
    """
    applied = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS public.agentweft_migrations "
            "(name text PRIMARY KEY, digest text NOT NULL, "
            "applied_at timestamptz NOT NULL DEFAULT now())"
        )
        known: dict[str, str] = dict(
            conn.execute("SELECT name, digest FROM public.agentweft_migrations").fetchall()
        )
        for script in sorted(SCRIPTS.glob("*.sql")):
            body = script.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            if known.get(script.name, digest) != digest:
                raise RuntimeError(f"迁移已应用但内容变化: {script.name}")
            if script.name in known:
                continue
            with conn.transaction():
                conn.execute(body)
                conn.execute(
                    "INSERT INTO public.agentweft_migrations (name, digest) VALUES (%s, %s)",
                    (script.name, digest),
                )
            applied.append(script.name)
    return applied
