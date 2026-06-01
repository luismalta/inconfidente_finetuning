"""DDL do schema ``transparencia`` para injetar nos system prompts.

A DDL é obtida por introspecção (``PostgresConnection.get_schemas_info``) e
cacheada em disco, para que ``stages.py``/``build.py`` funcionem offline
depois do primeiro acesso ao banco.
"""

from pathlib import Path

_CACHE = Path(__file__).resolve().parents[2] / "data" / "schema_cache.sql"


def get_ddl(force_refresh: bool = False) -> str:
    """Retorna a DDL do schema, do cache ou introspectando o banco."""
    if _CACHE.exists() and not force_refresh:
        return _CACHE.read_text(encoding="utf-8")
    return refresh_ddl()


def refresh_ddl() -> str:
    """Introspecta o banco e atualiza o cache."""
    from inconfidente_finetuning.db import get_connection

    conn = get_connection()
    ddl = conn.get_schemas_info()
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE.write_text(ddl, encoding="utf-8")
    return ddl


def has_cache() -> bool:
    return _CACHE.exists()
