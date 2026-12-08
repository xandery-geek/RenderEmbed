from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict

import torch

from datasets import Dataset

from vidore_benchmark.evaluation.vidore_evaluators.base_vidore_evaluator import (
    AnchorSelection,
    BaseViDoReEvaluator,
    rank0_print,
    select_anchor_tokens,
    validate_anchor_budget_config,
)
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.retrievers.bm25_retriever import BM25Retriever


class BEIRDataset(TypedDict):
    """
    BEIR dataset type. A BEIR dataset must contain 3 subsets:
        corpus: The dataset containing the corpus of documents. Should contain the following columns:
            - corpus-id: The column containing the document IDs as integers.
            - image: The column containing the image data (PIL format).
        queries: The dataset containing the queries. Should contain the following columns:
            - query-id: The column containing the query IDs as integers.
            - query: The column containing the query text.
        qrels: The dataset containing the query relevance scores (TREC format). Should contain the following columns:
            - query-id: The column containing the query IDs as integers.
            - corpus-id: The column containing the document IDs as integers.
            - score: The column containing the relevance scores as integers.

    Note: In the TREC format used here, `score` is an integer indicating the relevance of the document to the query.
    For each query i, the relevance scores are integers in the range [0, N_i], where the higher the score, the more
    relevant the document is to the given query.
    """

    corpus: Dataset
    queries: Dataset
    qrels: Dataset


class ViDoReEvaluatorBEIR(BaseViDoReEvaluator):
    """
    Evaluator for the ViDoRe benchmark for datasets with a BEIR format, i.e. where each
    dataset contains 3 subsets:
        corpus: The dataset containing the corpus of documents.
        queries: The dataset containing the queries.
        qrels: The dataset containing the query relevance scores.

    **Important**: Do NOT use this evaluator for the ViDoRe (v1) leaderboard as the handling of duplicates
    slightly differs from the `ViDoReEvaluatorQA` evaluator.
    TODO: compare the difference of BEIR and QA evaluator
    """

    def __init__(
        self,
        vision_retriever: BaseVisionRetriever,
        corpus_id_column: Optional[str] = None,
        query_id_column: Optional[str] = None,
        query_column: Optional[str] = None,
        passage_column: Optional[str] = None,
        score_column: Optional[str] = None,
    ):
        super().__init__(vision_retriever=vision_retriever)

        # Dataset column names
        self.corpus_id_column = corpus_id_column if corpus_id_column else "corpus-id"
        self.query_id_column = query_id_column if query_id_column else "query-id"
        self.query_column = query_column if query_column else "query"
        if passage_column:
            self.passage_column = passage_column
        else:
            self.passage_column = (
                "image"
                if self.vision_retriever.use_visual_embedding
                else "text_description"
            )
        self.score_column = score_column if score_column else "score"

        # added for multi-processing
        self.mp_query_id_column = "query_id"
        self.mp_passage_id_column = "passage_id"

    def _add_query_group_metrics(
        self,
        metrics: Dict[str, Any],
        ds_queries: Dataset,
        qrels: Dict[str, Dict[str, int]],
        results: Dict[str, Dict[str, float]],
        query_group_column: Optional[str],
        query_group_values: Optional[List[str]],
    ) -> Dict[str, Any]:
        if not query_group_values:
            return metrics
        if query_group_column is None:
            raise ValueError("query_group_column is required when query_group_values are set.")
        if query_group_column not in ds_queries.column_names:
            raise ValueError(
                f"Query group column {query_group_column!r} is missing from the queries dataset."
            )

        query_ids_by_group = {value: [] for value in query_group_values}
        for query in ds_queries:
            group_value = query[query_group_column]
            if group_value in query_ids_by_group:
                query_ids_by_group[group_value].append(
                    str(query[self.query_id_column])
                )

        group_metrics = {}
        for group_value, group_query_ids in query_ids_by_group.items():
            if not group_query_ids:
                raise ValueError(
                    f"No queries found for {query_group_column}={group_value!r}."
                )
            group_qrels = {
                query_id: qrels[query_id]
                for query_id in group_query_ids
                if query_id in qrels
            }
            group_results = {
                query_id: results[query_id]
                for query_id in group_query_ids
                if query_id in results
            }
            group_metrics[group_value] = self.compute_retrieval_scores(
                qrels=group_qrels,
                results=group_results,
                ignore_identical_ids=False,
            )

        return {**metrics, "query_group_metrics": group_metrics}

    def evaluate_dataset(
        self,
        ds: BEIRDataset,
        batch_query: int,
        batch_passage: int,
        batch_score: Optional[int] = None,
        dataloader_prebatch_query: Optional[int] = None,
        dataloader_prebatch_passage: Optional[int] = None,
        anchor_budget_pairs: Optional[List[List[int]]] = None,
        anchor_selection: AnchorSelection = "uniform",
        query_group_column: Optional[str] = None,
        query_group_values: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Evaluate the given BEIR dataset.

        Args:
            ds (BEIRDataset): The dataset to evaluate.
            batch_query (int): The batch size for processing queries.
            batch_passage (int): The batch size for processing passages.
            batch_score (Optional[int]): The batch size for computing similarity scores.
            dataloader_prebatch_query (Optional[int]): The number of queries to pre-batch before processing.
            dataloader_prebatch_passage (Optional[int]): The number of passages to pre-batch before processing.
        """
        if anchor_budget_pairs is not None:
            validate_anchor_budget_config(anchor_budget_pairs, anchor_selection)

        rank0_print(
            f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for dataset processing..."
        )
        # Load datasets
        ds_corpus = ds["corpus"]
        ds_queries = ds["queries"]
        ds_qrels = ds["qrels"]

        # Cast IDs to string to ensure compatibility with MTEB
        passage_ids: List[str] = [str(elt) for elt in ds_corpus[self.corpus_id_column]]
        query_ids: List[str] = [str(elt) for elt in ds_queries[self.query_id_column]]

        qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
        for qrel in ds_qrels:
            query_id = str(qrel[self.query_id_column])
            corpus_id = str(qrel[self.corpus_id_column])
            qrels[query_id][corpus_id] = qrel[self.score_column]

        # Edge case: using the BM25Retriever
        if isinstance(self.vision_retriever, BM25Retriever):
            passages = ds_corpus[self.passage_column]
            queries: List[str] = ds_queries[self.query_column]

            scores = self.vision_retriever.get_scores_bm25(
                queries=queries,
                passages=passages,
            )
            results = self._get_retrieval_results(
                query_ids=query_ids,
                passage_ids=passage_ids,
                scores=scores,
            )
            metrics = self.compute_retrieval_scores(qrels=qrels, results=results)
            return self._add_query_group_metrics(
                metrics,
                ds_queries,
                qrels,
                results,
                query_group_column,
                query_group_values,
            )

        # added index for multi-processing
        ds_queries = ds_queries.add_column(
            self.mp_query_id_column, list(range(len(ds_queries)))
        )
        ds_corpus = ds_corpus.add_column(
            self.mp_passage_id_column, list(range(len(ds_corpus)))
        )

        rank0_print(
            f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for query processing..."
        )

        # Get the embeddings for the queries and passages
        query_embeddings = self._get_query_embeddings(
            ds=ds_queries,
            query_column=self.query_column,
            batch_query=batch_query,
            dataloader_prebatch_size=dataloader_prebatch_query,
        )

        rank0_print(
            f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for passage processing..."
        )

        passage_embeddings = self._get_passage_embeddings(
            ds=ds_corpus,
            passage_column=self.passage_column,
            batch_passage=batch_passage,
            dataloader_prebatch_size=dataloader_prebatch_passage,
        )

        if anchor_budget_pairs is None:
            rank0_print(
                f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for score processing..."
            )
            # Get the similarity scores
            scores = self.vision_retriever.get_scores(
                query_embeddings=query_embeddings,
                passage_embeddings=passage_embeddings,
                batch_size=batch_score,
            )
            rank0_print(
                f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for recall calculation..."
            )
            # Get the relevant passages and results
            results = self._get_retrieval_results(
                query_ids=query_ids,
                passage_ids=passage_ids,
                scores=scores,
            )

            # Compute the MTEB metrics
            metrics = self.compute_retrieval_scores(
                qrels=qrels,
                results=results,
                ignore_identical_ids=False,
            )

            return self._add_query_group_metrics(
                metrics,
                ds_queries,
                qrels,
                results,
                query_group_column,
                query_group_values,
            )
        else:
            all_metrics = dict()
            for i, (num_query_token, num_passage_token) in enumerate(anchor_budget_pairs):
                rank0_print(
                    f"Start at {datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S')} for anchor budget {num_query_token}-{num_passage_token} score processing..."
                )
                # Get the similarity scores
                scores = self.vision_retriever.get_scores(
                    query_embeddings=select_anchor_tokens(
                        query_embeddings,
                        num_query_token,
                        anchor_selection,
                    ),
                    passage_embeddings=select_anchor_tokens(
                        passage_embeddings,
                        num_passage_token,
                        anchor_selection,
                    ),
                    batch_size=batch_score,
                )
                # Get the relevant passages and results
                results = self._get_retrieval_results(
                    query_ids=query_ids,
                    passage_ids=passage_ids,
                    scores=scores,
                )

                # Compute the MTEB metrics
                metrics = self.compute_retrieval_scores(
                    qrels=qrels,
                    results=results,
                    ignore_identical_ids=False,
                )
                metrics = self._add_query_group_metrics(
                    metrics,
                    ds_queries,
                    qrels,
                    results,
                    query_group_column,
                    query_group_values,
                )

                all_metrics[f"anchor_budget_{num_query_token}_{num_passage_token}"] = metrics
                if i == len(anchor_budget_pairs) - 1:
                    # use the last one as the final metrics -- avoid crashing the out-loop
                    all_metrics.update(metrics)

            return all_metrics

    def _get_retrieval_results(
        self,
        query_ids: List[str],
        passage_ids: List[str],
        scores: torch.Tensor,
    ) -> Dict[str, Dict[str, float]]:
        """
        Get the retrieval results from the model's scores, i.e. the retrieval scores for each passage for each query.

        Args:
            query_ids (List[str]): The list of query IDs.
            passage_ids (List[str]): The list of passage IDs.
            scores(torch.Tensor): The similarity scores between queries and passages (shape: n_queries, n_passages).

        Returns:
            (Dict[str, Dict[str, float]]): The retrieval results.

        Example output:
            ```python
            {
                "query_0": {"doc_i": 19.125, "doc_1": 18.75, ...},
                "query_1": {"doc_j": 17.25, "doc_1": 16.75, ...},
                ...
            }
            ```
        """
        results: Dict[str, Dict[str, float]] = {}

        for query_idx, query_id in enumerate(query_ids):
            for image_idx, score in enumerate(scores[query_idx]):
                image_id = passage_ids[image_idx]
                score_passage = float(score.item())

                if query_id in results:
                    current_score = results[query_id].get(image_id, 0)
                    results[query_id][image_id] = max(current_score, score_passage)
                else:
                    results[query_id] = {image_id: score_passage}

        return results
