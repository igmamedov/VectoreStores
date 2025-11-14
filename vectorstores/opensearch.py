from typing import Any

import aiohttp

from encoder.encoder_client import APIEncoder
from vectorstores.normalizer import TextNormalizer


class AsyncOpenSearchClient:
    """
    Асинхронный OpenSearch-клиент на aiohttp.
    """

    def __init__(self, host: str, port: int):
        self.base_url = f"http://{host}:{port}"
        self.session = aiohttp.ClientSession()

    async def close(self):
        """
        Закрытие сессии.
        """
        await self.session.close()

    async def create_index(self, index: str, body: dict):
        """
        Создание индекса.
        """
        async with self.session.put(f"{self.base_url}/{index}", json=body) as r:
            return await r.json()

    async def delete_index(self, index: str):
        """
        Удаление индекса.
        """
        async with self.session.delete(f"{self.base_url}/{index}") as r:
            return await r.json()

    async def index_doc(self, index: str, id: str | int, body: dict):
        """
        Добавление документа в индекс.
        """
        async with self.session.put(
            f"{self.base_url}/{index}/_doc/{id}", json=body
        ) as r:
            return await r.json()

    async def search(self, index: str, body: dict):
        """
        Поиск в индексе.
        """
        async with self.session.post(
            f"{self.base_url}/{index}/_search", json=body
        ) as r:
            return await r.json()


class OpenSearchDB:
    """
    Класс для работы с OpenSearch.

    Args:
        host (str): Хост OpenSearch.
        port (int): Порт OpenSearch.
        index (str): Имя индекса.
        encoder_endpoint (str): Адрес энкодера.
    """

    def __init__(self, host: str, port: int, index: str, encoder_endpoint: str) -> None:
        self.host = host
        self.port = port
        self.index = index
        self.encoder_endpoint = encoder_endpoint
        self.encoder = APIEncoder(self.encoder_endpoint)
        self.normalizer = TextNormalizer()

        self.client = AsyncOpenSearchClient(host, port)
        self.dimension = None

    async def init(self, embedding_dim: int = 1536) -> None:
        """
        Создание индекса с KNN.

        Args:
            embedding_dim (int): Размерность эмбеддинга.
        """
        self.dimension = embedding_dim

        try:
            await self.client.delete_index(index=self.index)
        except Exception:
            pass

        body = {
            "settings": {"index": {"knn": True}},
            "mappings": {
                "properties": {
                    "source": {"type": "keyword"},
                    "page": {"type": "integer"},
                    "content": {"type": "text"},
                    "tokens": {"type": "keyword"},
                    "embedding": {"type": "knn_vector", "dimension": embedding_dim},
                }
            },
        }

        await self.client.create_index(index=self.index, body=body)

    async def add(self, docs: list[dict[str, Any]]) -> None:
        """
        Добавление документов.

        Args:
            docs (list[dict[str, Any]]): Список документов.
        """
        for i, doc in enumerate(docs, start=1):
            embedding = (await self.encoder.encode(doc["content"])).tolist()
            tokens = self.normalizer.normalize(doc["content"])

            payload = {**doc, "tokens": tokens, "embedding": embedding}

            await self.client.index_doc(index=self.index, id=i, body=payload)

    async def search_text(self, query: str) -> list[dict]:
        """
        Полнотекстовый поиск.

        Args:
            query (str): Запрос.

        Returns:
            res (list[dict]): Результаты поиска.
        """
        tokens = self.normalizer.normalize(query)

        body = {
            "query": {
                "script_score": {
                    "query": {
                        "bool": {
                            "should": [
                                {"terms": {"tokens": tokens}}
                            ],
                            "minimum_should_match": 1
                        }
                    },
                    "script": {
                        "source": """
                            int score = 0;
                            for (token in params.query_tokens) {
                                if (doc['tokens'].contains(token)) {
                                    score += 1;
                                }
                            }
                            return score;
                        """,
                        "params": {
                            "query_tokens": tokens
                        }
                    }
                }
            },
            "size": 10
        }

        res = await self.client.search(index=self.index, body=body)

        return [
            {
                **hit["_source"],
                "_score": hit["_score"]
            }
            for hit in res["hits"]["hits"]
        ]

    async def search_vector(self, query: str, k: int = 2) -> list[dict]:
        """
        Векторный поиск (KNN).

        Args:
            query (str): Запрос.
            k (int): Количество результатов.
            
        Returns:
            res (list[dict]): Результаты поиска.
        """
        embedding = (await self.encoder.encode(query)).tolist()

        body = {
            "size": k,
            "query": {"knn": {"embedding": {"vector": embedding, "k": k}}},
        }

        res = await self.client.search(index=self.index, body=body)

        return [hit["_source"] for hit in res["hits"]["hits"]]
