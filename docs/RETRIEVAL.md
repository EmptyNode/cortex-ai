# Retrieval & Chunking Strategies

## Chunking (`cortex/chunking.py`)
- `words` — sliding word window with configurable `size` and `overlap`
- `sentences` — groups complete sentences within a word budget
- `paragraphs` — packs short paragraphs together and splits oversized ones
- `markdown` — preserves hierarchical heading breadcrumbs in `chunk.section`

## Hybrid Search & Reranking
- **Dense baseline**: Signed feature hashing (`DIM = 256`) with optional bigrams
- **Lexical**: In-memory `BM25Index` with stopword filtering
- **Fusion**: Weighted Reciprocal Rank Fusion (`reciprocal_rank_fusion`)
- **Diversity**: Maximal Marginal Relevance (`mmr_rerank`)
