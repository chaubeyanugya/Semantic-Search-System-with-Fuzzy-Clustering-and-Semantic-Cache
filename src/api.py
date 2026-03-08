from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any

from src.semantic_cache import SemanticCache
from src.search_engine import SearchEngine


app = FastAPI()

cache = SemanticCache()
engine = SearchEngine()


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_api(req: QueryRequest):
    query = req.query

    hit, item, score = cache.search(query)

    if hit:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": item["query"],
            "similarity_score": float(score),
            "result": item["result"],
            "dominant_cluster": item["cluster"]
        }

    result, cluster = engine.search(query)

    cache.add(query, result, cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats", response_model=Dict[str, Any])
def stats():
    return cache.stats()


@app.delete("/cache")
def clear():
    cache.clear()
    return {"message": "cache cleared"}


@app.get("/")
def home():
    return {"message": "Semantic Search API is running"}