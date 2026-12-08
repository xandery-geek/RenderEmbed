from __future__ import annotations

from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever


class BM25Retriever(BaseVisionRetriever):
    """
    Minimal placeholder used by the vendored ViDoRe evaluators for isinstance checks.

    Residual MVR evaluation uses visual embeddings through RenderQwen2_5Retriever, so
    BM25 scoring is intentionally not implemented in this repository.
    """

    def __init__(self):
        super().__init__(use_visual_embedding=False)

    def forward_queries(self, queries, batch_size: int, **kwargs):
        raise NotImplementedError("BM25Retriever is not available in this vendored evaluator.")

    def forward_passages(self, passages, batch_size: int, **kwargs):
        raise NotImplementedError("BM25Retriever is not available in this vendored evaluator.")

    def get_scores(self, query_embeddings, passage_embeddings, batch_size=None):
        raise NotImplementedError("BM25Retriever is not available in this vendored evaluator.")
