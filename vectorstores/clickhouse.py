from typing import Any, List

import clickhouse_connect

from encoder.encoder_client import APIEncoder
from vectorstores.normalizer import TextNormalizer


class ClickHouseDB:
    """
    Полностью асинхронный интерфейс для ClickHouse.

    Args:
        host (str): Хост сервера ClickHouse.
        port (int): Порт сервера ClickHouse.
        username (str): Имя пользователя
        password (str): Пароль
        encoder_endpoint (str): Адрес энкодера.
    """

    def __init__(
        self, host: str, port: int, encoder_endpoint: str, username: str, password: str
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.encoder = APIEncoder(encoder_endpoint)
        self.client = None
        self.normalizer = TextNormalizer()

    async def init(self) -> None:
        """Создание async-клиента и таблицы."""
        self.client = await clickhouse_connect.get_async_client(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password,
        )

        await self.client.command(
            """
            CREATE TABLE IF NOT EXISTS documents (
                source String,
                page Int32,
                content String,
                content_index Array(LowCardinality(String)),
                embedding Array(Float32)
            )
            ENGINE = MergeTree()
            ORDER BY tuple()
            """
        )

    async def add(self, docs: List[dict[str, Any]]) -> None:
        """
        Асинхронное добавление документов.

        Args:
            docs (List[dict[str, Any]]): Список документов в формате:
        """
        rows = []

        for doc in docs:
            emb = (await self.encoder.encode(doc["content"])).tolist()

            tokens = self.normalizer.normalize(doc["content"])

            rows.append(
                (
                    doc["source"],
                    doc["page"],
                    doc["content"],
                    tokens,
                    list(map(float, emb)),
                )
            )

        await self.client.insert(
            "documents",
            rows,
            column_names=["source", "page", "content", "content_index", "embedding"],
        )

    async def search_text(self, query: str) -> list[dict]:
        """
        Поиск по тексту.

        Args:
            query (str): Текстовый запрос.

        Returns:
            res (list[dict]): Список найденных документов.
        """
        tokens = self.normalizer.normalize(query)

        result = await self.client.query(
            """
            SELECT
                source,
                page,
                content,
                arrayCount(x -> x IN {tokens:Array(String)}, content_index) AS score
            FROM documents
            WHERE
                arrayExists(x -> x IN {tokens:Array(String)}, content_index)
            ORDER BY score DESC
            """,
            parameters={"tokens": tokens},
        )

        rows = result.result_rows

        return [{"source": r[0], "page": r[1], "content": r[2]} for r in rows]

    async def search_vector(self, query: str, k: int = 2) -> list[dict]:
        """
        Векторный поиск.

        Args:
            query (str): Текстовый запрос.
            k (int): Количество результатов.

        Returns:
            res (list[dict]): Список найденных документов.
        """
        emb = (await self.encoder.encode(query)).tolist()
        emb = list(map(float, emb))

        result = await self.client.query(
            """
            SELECT
                source,
                page,
                content,
                cosineDistance(embedding, {vec:Array(Float32)}) AS distance
            FROM documents
            ORDER BY distance ASC
            LIMIT {k:Int32}
        """,
            parameters={"vec": emb, "k": k},
        )

        rows = result.result_rows

        return [
            {"source": r[0], "page": r[1], "content": r[2], "distance": r[3]}
            for r in rows
        ]
