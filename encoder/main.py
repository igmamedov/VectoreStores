from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


class EncoderRequest(BaseModel):
    query: List[str]
    prefix: Optional[str] = None
    batch_size: int = 5


@asynccontextmanager
async def lifespan(app: FastAPI):
    encoder_model = SentenceTransformer("ai-forever/FRIDA")
    app.state.encoder = encoder_model
    yield
    # Clean up state and release the resources
    del encoder_model


app = FastAPI(
    title="Encoder Service",
    lifespan=lifespan,
)


@app.post("/api/v1/encode")
def encode(request: EncoderRequest) -> List[List[float]]:
    encoder: SentenceTransformer = app.state.encoder
    if request.prefix:
        text = [f"{request.prefix}{query}" for query in request.query]
    else:
        text = request.query
    return encoder.encode(text, batch_size=request.batch_size).tolist()


@app.get("/api/v1/encode/get_embedding_dimension")
def get_transformer_embedding_diminsion() -> int:
    encoder: SentenceTransformer = app.state.encoder
    return encoder.get_sentence_embedding_dimension()
