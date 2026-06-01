"""Conexão com o banco ``transparencia`` (reutiliza o agente)."""

import os

from dotenv import load_dotenv
from inconfidente_agent.db_connections.postgres import PostgresConnection

load_dotenv()


def get_connection() -> PostgresConnection:
    """Cria a conexão a partir das variáveis de ambiente (.env)."""
    return PostgresConnection(
        user=os.getenv("DB_USER", "admin"),
        password=os.getenv("DB_PASSWORD", "admin"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "transparencia"),
    )
