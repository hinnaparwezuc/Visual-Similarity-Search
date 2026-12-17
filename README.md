
# Visual Similarity Search

[![Tests](https://github.com/hinnaparwezuc/Visual-Similarity-Search/actions/workflows/tests.yml/badge.svg)](https://github.com/hinnaparwezuc/Visual-Similarity-Search/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A semantic image search engine supporting natural-language queries, image-to-image retrieval, and near-duplicate detection.

Built with OpenCLIP, FAISS, and FastAPI, featuring a from-scratch Python implementation of Hierarchical Navigable Small World (HNSW) graphs benchmarked against established vector search libraries.

## Performance Highlights

| Metric | Result |
| --- | ---: |
| HNSW recall@10 | 99.9% |
| Speedup over exact NumPy search | 2.4× |
| Median index lookup latency | 0.24 ms |
| Benchmark dataset | 7,390 images |
| Same-breed precision@10 | 80.8% |
| Automated tests | 101 |

Performance measured using the custom HNSW index at `efSearch=16` on the Oxford-IIIT Pet dataset. See [benchmarks](#benchmarks) for methodology and limitations.

![Visual Similarity Search application](docs/screenshot.png)

## Key Features

- **Custom HNSW implementation:** Approximate nearest-neighbor search built from scratch in Python.
- **Semantic retrieval:** Search images using natural-language descriptions or example images.
- **Incremental indexing:** Re-embed only new or modified images without rebuilding all embeddings.
- **Near-duplicate detection:** Identify visually similar images, resized copies, and duplicate exports.
- **REST API and web interface:** FastAPI endpoints, interactive API documentation, and Streamlit.
- **Reproducible deployment:** Docker Compose with automated testing through GitHub Actions.

## Architecture

```mermaid
flowchart TD
    A[Image Collection] --> B[OpenCLIP Embeddings]
    B --> C[Indexer and Metadata]
    C --> D[FAISS Exact Index]
    C --> E[Custom HNSW Index]
    F[Text or Image Query] --> G[Query Embedding]
    G --> H[Search Service]
    D --> H
    E --> H
    H --> I[Ranked Results]
    I --> J[FastAPI / Streamlit]
```

OpenCLIP maps images and text into a shared embedding space. L2-normalized vectors are indexed and retrieved using cosine similarity.

The search engine supports both exact FAISS retrieval and approximate retrieval through the custom HNSW implementation, allowing users to evaluate accuracy and latency trade-offs.

## Technical Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Embeddings | OpenCLIP |
| Vector Search | FAISS, NumPy |
| Approximate Search | Custom HNSW |
| Backend | FastAPI |
| Web Interface | Streamlit |
| Containerization | Docker, Docker Compose |
| Testing & CI | pytest, GitHub Actions |

## Quick Start

Requires Python 3.9 or newer. CUDA is used automatically when available; otherwise, the application runs on CPU.

```bash
git clone https://github.com/hinnaparwezuc/Visual-Similarity-Search.git
cd Visual-Similarity-Search
pip install -r requirements.txt
```

Add images to `data/images/` and build the search index:

```bash
python src/indexer.py --hnsw
```

Launch the web application:

```bash
streamlit run src/app.py
```

### Docker

Run the application without a local Python installation:

```bash
docker compose run --rm api python src/indexer.py --hnsw
docker compose up --build
```

| Service | URL |
| --- | --- |
| Search Interface | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Streamlit Application | http://localhost:8501 |

The Docker image runs on CPU as a non-root user and includes pretrained CLIP weights. Images and indexes persist through the mounted `data/` directory.

## Benchmarks

The custom HNSW implementation follows Malkov and Yashunin (2016), including the diverse-neighbor selection heuristic.

Performance was evaluated using the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/):

- 7,390 images across 37 cat and dog breeds
- CLIP ViT-B-32 embeddings with 512 dimensions
- 500 queries with k = 10
- Leave-one-out evaluation
- Windows laptop CPU, with FAISS limited to one thread

### Results

| Index | Recall@10 | Median Latency | p95 Latency | Build Time |
| --- | ---: | ---: | ---: | ---: |
| NumPy Exact | 100% | 0.56 ms | 0.82 ms | — |
| FAISS Exact | 100% | 0.89 ms | 1.98 ms | 0.01 s |
| FAISS HNSW (ef=16) | 99.1% | 0.03 ms | 0.04 ms | 1.7 s |
| FAISS HNSW (ef=64) | 99.9% | 0.08 ms | 0.20 ms | 1.2 s |
| FAISS HNSW (ef=256) | 100% | 0.30 ms | 0.59 ms | 1.2 s |
| **Custom HNSW (ef=16)** | **99.9%** | **0.24 ms** | **0.61 ms** | **81 s** |
| Custom HNSW (ef=64) | 100% | 0.60 ms | 1.07 ms | 81 s |
| Custom HNSW (ef=256) | 100% | 2.63 ms | 5.64 ms | 81 s |

### Engineering Findings

- The custom HNSW index achieves approximately 2.4× faster retrieval than exact NumPy search while retaining 99.9% recall.
- At comparable recall, FAISS HNSW remains approximately 3× faster at query time. Index construction is the primary bottleneck in the Python implementation.
- Increasing `efSearch` from 16 to 256 increases query latency by approximately 11× for a recall improvement of approximately 0.1 percentage points.
- Approximately 81% of the top 10 retrieved images match the query's breed without additional model training.
- The serialized custom HNSW index occupies 15.9 MB compared with 15.1 MB for the raw vectors.

Reported latency measures index lookup only, excluding embedding generation and application overhead. NumPy may use multiple BLAS threads, while FAISS was limited to one thread.

### Reproducing Results

```bash
python benchmarks/prepare_pets.py
python src/indexer.py --images data/benchmark/images --output data/benchmark/index
python benchmarks/bench.py --index-directory data/benchmark/index --k 10 --queries 500
```

The full dataset requires approximately 790 MB of downloads. Use `--per-breed 50` when preparing the dataset for a smaller benchmark.

Raw measurements are available in [benchmarks/results.json](benchmarks/results.json).

## Usage

### Text and Image Search

```bash
# Natural-language search
python src/search.py --text "a dog running on the beach" --top-k 5

# Image-to-image search
python src/search.py --image path/to/query.jpg --top-k 5

# Approximate search using HNSW
python src/search.py --text "a wild cat" --backend hnsw --ef-search 16
```

### Incremental Indexing

```bash
python src/indexer.py --update
```

New and modified images are re-embedded, while unchanged embeddings are reused. Deleted images are removed from the index.

The custom HNSW implementation supports incremental additions. Modifications and deletions trigger a graph rebuild using stored embeddings.

### Duplicate Detection

```bash
python src/duplicates.py --threshold 0.95
```

Groups visually similar images using a configurable similarity threshold without requiring additional embedding inference.

## REST API

Start the FastAPI server:

```bash
uvicorn src.api:app --reload
```

Interactive documentation is available at http://localhost:8000/docs.

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Index status |
| POST | `/search/text` | Natural-language search |
| POST | `/search/image` | Image-to-image search |
| GET | `/images/{image_id}` | Retrieve an indexed image |
| GET | `/duplicates` | Find near-duplicate images |

Example request:

```bash
curl -X POST localhost:8000/search/text \
     -H "Content-Type: application/json" \
     -d '{"query": "a wild cat", "top_k": 3, "backend": "hnsw"}'
```

The API includes input validation, upload size limits, error handling, and indexed image retrieval through image identifiers rather than arbitrary file paths.

## Testing

The project includes 101 automated tests covering:

- HNSW retrieval accuracy and serialization
- Full and incremental indexing
- Exact and approximate search
- Near-duplicate detection
- REST API validation and error handling
- Streamlit interface behavior

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use lightweight simulated embeddings to avoid model downloads and GPU dependencies.

GitHub Actions runs the test suite across Python 3.9–3.13 on every push.

## Project Structure

```text
Visual-Similarity-Search/
├── .github/workflows/     # Continuous integration
├── benchmarks/            # Performance evaluation
├── data/                  # Images and generated indexes
├── docs/                  # Application screenshots
├── src/
│   ├── api.py             # FastAPI backend
│   ├── app.py             # Streamlit interface
│   ├── duplicates.py      # Duplicate detection
│   ├── embedder.py        # OpenCLIP embeddings
│   ├── hnsw.py            # Custom HNSW implementation
│   ├── indexer.py         # Index construction and updates
│   ├── search.py          # Search functionality
│   └── static/            # API search interface
├── tests/                 # Automated test suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## License

[MIT](LICENSE)
