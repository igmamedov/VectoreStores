from typing import Any

import asyncpg

from encoder.encoder_client import APIEncoder


class PostgresDB:
    """
    Класс для работы с базой данных Postgres.

    Args:
        dsn (str): DSN строка подключения к базе данных.
        encoder_endpoint (str): Адрес энкодера.
    """

    def __init__(self, dsn: str, encoder_endpoint: str) -> None:
        self.dsn = dsn
        self.conn: asyncpg.Connection | None = None
        self.encoder_endpoint = encoder_endpoint
        self.encoder = APIEncoder(self.encoder_endpoint)

    async def init(self, embedding_dim: int = 1536) -> None:
        """
        Создание подключения и таблиц.

        Args:
            embedding_dim (int): Размерность эмбеддинга.
        """
        self.conn = await asyncpg.connect(self.dsn)

        await self.conn.execute(
            """
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            source TEXT,
            page INT,
            content TEXT,
            tsv tsvector,
            embedding vector({embedding_dim})
        )
        """.format(
                embedding_dim=embedding_dim
            )
        )

    async def add(self, docs: list[dict[str, Any]]) -> None:
        """
        Добавление документов в базу данных.

        Args:
            docs (list[dict[str, Any]]): Список документов.
        """
        for doc in docs:
            embedding: list[str] = (await self.encoder.encode(doc["content"])).tolist()
            embedding_str = "[" + ",".join(str(v) for v in embedding) + "]"
            await self.conn.execute(
                """
                INSERT INTO documents(source, page, content, tsv, embedding)
                VALUES ($1, $2, $3, to_tsvector('russian', $3), $4::vector)
                """,
                doc["source"],
                doc["page"],
                doc["content"],
                embedding_str,
            )

    async def search_text(self, query: str) -> list[dict]:
        """
        Поиск документов по тексту.

        Arsg:
            query (str): Запрос.

        Returns:
            res: (list[dict]): Список документов
        """

        raw_res = await self.conn.fetch(
            """
        SELECT id, source, page, content
        FROM documents
        WHERE tsv @@ plainto_tsquery('russian', $1)
        """,
            query,
        )

        res = [dict(res) for res in raw_res]
        return res

    async def search_vector(self, query: str, k: int = 2) -> list[dict]:
        """
        Поиск документов по вектору.

        Args:
            query (str): Запрос.
            k (int): Количество результатов.

        Returns:
            res (list[dict]): Список документов
        """
        embedding: list[str] = (await self.encoder.encode(query)).tolist()
        embedding_str = "[" + ",".join(str(v) for v in embedding) + "]"

        raw_res = await self.conn.fetch(
            """
        SELECT id, source, page, content, embedding <-> $1::vector AS distance
        FROM documents
        ORDER BY embedding <-> $1::vector
        LIMIT $2
        """,
            embedding_str,
            k,
        )

        res = [dict(res) for res in raw_res]
        return res
