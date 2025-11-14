from typing import Any, List

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from encoder.encoder_client import APIEncoder
from vectorstores.normalizer import TextNormalizer


class QdrantDB:
    """
    Класс для работы с Qdrant

    Args:
        host (str): Хост Qdrant.
        port (int): Порт Qdrant.
        collection (str): Имя коллекции.
        encoder_endpoint (str): Адрес энкодера.
    """

    def __init__(
        self, host: str, port: int, collection: str, encoder_endpoint: str
    ) -> None:
        self.host = host
        self.port = port
        self.collection = collection
        self.encoder_endpoint = encoder_endpoint
        self.encoder = APIEncoder(self.encoder_endpoint)

        self.client = AsyncQdrantClient(host=host, port=port, check_compatibility=False)
        self.normalizer = TextNormalizer()

        self.dimension = None

    async def init(self, embedding_dim: int = 1536) -> None:
        """
        Создание коллекции, либо пересоздание, если уже существует.

        Args:
            embedding_dim (int): Размерность векторов.
        """
        self.dimension = embedding_dim

        try:
            await self.client.delete_collection(self.collection)
        except Exception:
            pass

        await self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=embedding_dim, distance=models.Distance.COSINE
            ),
        )

    async def add(self, docs: List[dict[str, Any]]) -> None:
        """
        Добавление документов.

        Args:
            docs (list[dict]): Список документов.
        """

        points = []
        for i, doc in enumerate(docs, start=1):

            tokens = self.normalizer.normalize(doc["content"])
            embedding = (await self.encoder.encode(doc["content"])).tolist()

            payload = {**doc, "tokens": tokens}

            points.append(models.PointStruct(id=i, vector=embedding, payload=payload))

        await self.client.upsert(collection_name=self.collection, points=points)

    async def search_text(self, query: str) -> list[dict]:
        """
        Полнотекстовый поиск.

        Args:
            query (str): Текст запроса.

        Returns:
            res (list[dict]): Найденные документы.
        """

        tokens = set(self.normalizer.normalize(query))
        res = await self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tokens",
                        match=models.MatchAny(any=list(tokens))
                    )
                ]
            ),
            limit=200
        )

        points = res[0]
        scored = []
        for p in points:
            doc_tokens = set(p.payload.get("tokens", []))
            score = len(tokens.intersection(doc_tokens))
            scored.append((score, p.payload))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored]

    async def search_vector(self, query: str, k: int = 2) -> list[dict]:
        """
        Векторный поиск.

        Args:
            query (str): Текст запроса.
            k (int): Количество результатов.

        Returns:
            res (list[dict]): Найденные документы.
        """

        embedding = (await self.encoder.encode(query)).tolist()

        res = await self.client.search(
            collection_name=self.collection,
            query_vector=embedding,
            limit=k,
        )

        return [hit.payload for hit in res]
