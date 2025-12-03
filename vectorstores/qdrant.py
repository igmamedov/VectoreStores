from typing import Any, List

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from encoder.encoder_client import APIEncoder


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
                size=embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )

        await self.client.create_payload_index(
            collection_name=self.collection,
            field_name="content",
            field_schema=models.TextIndexParams(
                type="text",
                tokenizer=models.TokenizerType.WHITESPACE,
                stopwords=models.Language.RUSSIAN,
                stemmer=models.SnowballParams(
                    type=models.Snowball.SNOWBALL,
                    language=models.SnowballLanguage.RUSSIAN,
                ),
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
            text = doc["content"]
            embedding = (await self.encoder.encode(text)).tolist()
            points.append(
                models.PointStruct(
                    id=i,
                    vector=embedding,
                    payload={"content": text, **doc},
                )
            )
        await self.client.upsert(collection_name=self.collection, points=points)

    async def search_text(self, query: str) -> list[dict]:
        """
        Полнотекстовый поиск.

        Args:
            query (str): Текст запроса.

        Returns:
            res (list[dict]): Найденные документы.
        """

        result = await self.client.query_points(
            collection_name=self.collection,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="content", match=models.MatchText(text=query)
                    )
                ]
            ),
            with_payload=True,
            limit=10,
        )

        hits = result.points
        return [hit.payload for hit in hits]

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

        result = await self.client.query_points(
            collection_name=self.collection,
            query=embedding,
            limit=k,
            with_payload=True,
        )

        hits = result.points
        return [hit.payload for hit in hits]
