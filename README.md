## Overview

This project implements a semantic search system built on the 20 Newsgroups dataset. The system retrieves documents based on semantic similarity rather than keyword matching and includes a custom semantic cache to avoid recomputing similar queries.

The system consists of:
- A vector database for storing document embeddings
- Fuzzy clustering to discover semantic structure in the corpus
- A semantic cache that detects similar queries
- A FastAPI service that exposes the system through REST endpoints

## Key Features

| # | Feature | Benefit |
|---|---|---|
| 1 | Embeddings built once | No recomputation on API restart |
| 2 | Clustering model persisted | Fast startup, consistent results |
| 3 | Semantic cache | Similar queries served instantly |
| 4 | Dataset cleaned before embedding | Vectors capture content, not noise |
| 5 | Soft clustering with GMM | Reflects overlapping topic structure |

### 1. Embeddings Built Once, Not on Every Start

> `build_vector_db.py` runs as a **one-time setup step** — embeddings for all ~20,000 documents are generated and persisted to ChromaDB on disk. The API reads from the existing database on startup with no recomputation.

### 2. Clustering Model Persisted to Disk

> The GMM is trained once and saved to `cluster_model.pkl` via Joblib. The API loads it at startup rather than retraining — keeping startup fast and results consistent.

### 3. Semantic Cache Avoids Redundant Searches

> Previously seen query embeddings are cached and compared against new queries using cosine similarity. If similarity exceeds a threshold, the cached result is returned — skipping the vector search entirely.
```
Query 1: "space shuttle launch"  →  cache miss, searches ChromaDB
Query 2: "nasa rocket launch"    →  cache hit, returns instantly
```

### 4. Dataset Cleaned Before Embedding

> `data_loader.py` strips email headers, footers, and quoted replies before generating embeddings — so vectors represent actual content rather than metadata noise.

### 5. Soft Clustering with GMM

> Unlike k-means, the GMM assigns a **probability distribution** across all clusters rather than a single hard label — reflecting the naturally overlapping topics in the dataset.


## Technologies Used

| Library | Purpose |
|---|---|
| FastAPI | Web API framework |
| Uvicorn | ASGI server |
| SentenceTransformers | Text embeddings |
| ChromaDB | Vector database |
| Scikit-learn | Clustering algorithms |
| NumPy | Numerical computation |
| Joblib | Model persistence |

---

## Project Structure

```
semantic_search_system
│
├── database/
├── cluster_model.pkl
│
├── src/
│   ├── api.py
│   ├── clustering.py
│   ├── data_loader.py
│   ├── embedding_store.py
│   ├── search_engine.py
│   └── semantic_cache.py
│
├── build_vector_db.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── README.md
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
python -m venv venv
```

Activate:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / Mac**
```bash
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Build Vector Database

Run once:

```bash
python build_vector_db.py
```

This step:
- Loads the dataset
- Generates embeddings
- Stores them in the vector database

### 4. Train Clustering Model

```bash
python -c "from src.clustering import train_clustering_model; train_clustering_model()"
```

### 5. Start the API

```bash
uvicorn src.api:app --reload
```

### 6. Access API Interface

Open in browser:

```
http://127.0.0.1:8000/docs
```

This provides an interactive API interface.

## Example Query

**Endpoint:**
```
POST /query
```

**Example request:**
```json
{
  "query": "space shuttle launch"
}
```

**Example response:**
```json
{
  "query": "space shuttle launch",
  "cache_hit": false,
  "similarity_score": null,
  "result": [...],
  "dominant_cluster": 14
}
```

## Cache Statistics

**Endpoint:**
```
GET /cache/stats
```

**Example output:**
```json
{
  "total_entries": 1,
  "hit_count": 0,
  "miss_count": 1,
  "hit_rate": 0
}
```

## Semantic Cache

The semantic cache compares query embeddings using cosine similarity. If a new query is sufficiently similar to a cached query, the cached result is returned instead of recomputing the search.

## Clustering

Documents are clustered using Gaussian Mixture Models, which assign each document a probability distribution over clusters instead of a single label.

---

## Bonus: Docker Support

The project includes full Docker support as a bonus feature, allowing the entire system to be run in a container without any manual environment setup.

### Docker Files

| File         | Purpose |
|------------- |---------|
| `Dockerfile` | Defines the container image — sets up Python, installs dependencies, copies source code, and starts the API server |
| `docker-compose.yml` | Simplifies running the container with pre-configured port mapping and environment settings |
| `.dockerignore` | Excludes unnecessary files (like `venv/`, `__pycache__`) from the container image to keep it lean |

### Why Docker?

- No manual Python environment setup on new machines
- Consistent behaviour across Windows, Mac, and Linux
- Easier deployment to any cloud platform
- Isolates the application from your local system

### Build the Container

```bash
docker build -t semantic-search .
```

This builds the image and handles all setup steps — including installing dependencies and preparing the application — inside the container.

### Run the Container

```bash
docker run -p 8000:8000 semantic-search
```

Or using Docker Compose:

```bash
docker-compose up
```

### Access the API

```
http://localhost:8000/docs
```


> **Note:** Use `localhost:8000` instead of `127.0.0.1:8000` when running via Docker.