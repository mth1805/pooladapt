"""Frozen runtime helpers retained after removal of the offline cross-domain runner.

Copied without algorithm changes from release d99270d; no training or evaluation.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from src.evaluation.phase2_inputs import frozen_features
from src.pooladapt.features import characterize_candidates
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from improvement.improvement_2.scripts.protocol import align_probabilities, shifted_budget


def digest(path: Path) -> str:
    """Hash a file in bounded memory."""
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()

def identity(value: Any) -> str:
    """Hash deterministic JSON metadata, including ordering when meaningful."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def local_model_identity(spec: dict[str, Any]) -> dict[str, Any]:
    """Bind local weights/tokenizer/config without downloads or invented revisions."""
    snapshot = Path(spec["local_snapshot"])
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Local model snapshot unavailable: {snapshot}")
    weight = snapshot / "model.safetensors"
    if not weight.is_file():
        weight = snapshot / "pytorch_model.bin"
    if not weight.is_file():
        raise FileNotFoundError("Expected local model weights unavailable")
    files = [weight, *[snapshot / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.txt", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json") if (snapshot / name).is_file()]]
    return {"model_id": spec["model_id"], "local_snapshot": str(snapshot),
            "local_snapshot_directory_revision": snapshot.name,
            "files": {p.relative_to(snapshot).as_posix(): digest(p) for p in files},
            "revision_limit": "Local snapshot identity; historical SciFact exact weight-revision linkage is not independently established here"}

def offline_models() -> None:
    """Prevent library fallback to downloading a model or tokenizer."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

def dense_model(config: dict[str, Any], device: str) -> Any:
    """Load one existing local encoder, preserving its persisted text limits."""
    offline_models()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config["dense"]["local_snapshot"], device=device, local_files_only=True)
    if model.max_seq_length != 256 or model.get_sentence_embedding_dimension() != 384:
        raise ValueError("Persisted dense model must retain max_seq_length=256 and dimension=384")
    return model.float()

def hydrate_dense(corpus: dict[str, dict[str, Any]], model: Any, embeddings: np.ndarray,
                  model_id: str) -> DenseRetriever:
    """Reuse DenseRetriever's query encoding/ranking without re-encoding corpus."""
    if embeddings.shape[0] != len(corpus):
        raise ValueError("Document/embedding alignment mismatch")
    retriever = object.__new__(DenseRetriever)
    retriever.document_ids = list(corpus)
    retriever.model_name = model_id
    retriever._model = model
    retriever._document_embeddings = embeddings
    return retriever

def candidate_features(query_id: str, pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt the existing logging-only eight-feature schema, without a new definition.

    The original producer is embedded in run_candidate_logging.main, which also
    reads queries. Reuse characterize_candidates' missing-source rank gap here.
    """
    result = []
    for i, row in enumerate(characterize_candidates(pool)):
        result.append({"query_id": query_id, "doc_id": str(row["id"]),
            "bm25_rank": row.get("bm25_rank"), "bm25_score": row.get("bm25_score"),
            "dense_rank": row.get("dense_rank"), "dense_score": row.get("dense_score"),
            "rrf_rank": row["rank"], "rrf_score": row["rrf_score"],
            "local_rrf_margin": row["rrf_score"] - pool[i + 1]["rrf_score"] if i + 1 < len(pool) else None,
            "rank_displacement": row["rank_gap"]})
    return result

def a1_features(query: str, pool: list[dict[str, Any]], sparse: list[dict[str, Any]],
                neural: list[dict[str, Any]], corpus: dict[str, dict[str, Any]],
                bm25: BM25Retriever, feature_order: list[str]) -> dict[str, float]:
    """Project the original frozen extractor to the approved 12-feature order."""
    values = frozen_features(query, pool, sparse, neural, corpus, bm25)
    return {key: values[key] for key in feature_order}

@dataclass
class CandidateScores:
    """Explicit ID alignment contract for a future frozen candidate scorer."""
    query_id: str
    document_ids: list[str]
    scores: list[float]

class FrozenArtifact:
    """Load a trusted, hashed SciFact pipeline under an explicit future contract."""
    def __init__(self, bundle: Path, kind: str, feature_names: list[str], trusted: bool = False) -> None:
        if not trusted or not bundle.is_file():
            raise RuntimeError("PENDING_INTEGRATION: trusted frozen artifact required")
        metadata = json.loads(bundle.with_suffix(".json").read_text(encoding="utf-8"))
        if (metadata.get("kind") != kind or metadata.get("source_dataset") != "scifact"
                or metadata.get("feature_names") != feature_names or metadata.get("frozen") is not True
                or metadata.get("deployment_artifact") is not True
                or metadata.get("preprocessing_frozen") is not True or metadata.get("weights_sha256") != digest(bundle)):
            raise ValueError("Frozen SciFact artifact contract mismatch; OOF tables/legacy schemas are not accepted")
        training_manifest = bundle.parent / metadata["training_manifest"]
        if digest(training_manifest) != metadata["training_manifest_sha256"]:
            raise ValueError("Training provenance reference hash mismatch")
        training = json.loads(training_manifest.read_text(encoding="utf-8"))
        if training.get("source_dataset") != "scifact" or training.get("fiqa_used") is not False:
            raise ValueError("SciFact-only training provenance required")
        with bundle.open("rb") as handle:
            self.pipeline = pickle.load(handle)  # Only explicitly trusted local artifacts.
        self.metadata, self.feature_names = metadata, feature_names

    def budget(self, features: dict[str, float]) -> int:
        """Apply frozen A1 probability-to-K policy; never recalibrate on FiQA."""
        if self.metadata["kind"] != "adaptive_controller" or self.metadata.get("policy_method") != "a1_log_probability_shift":
            raise ValueError("Unsupported frozen controller policy")
        probability = self.pipeline.predict_proba([[features[name] for name in self.feature_names]])
        aligned, available = align_probabilities(self.pipeline.classes_, probability)
        lam = float(self.metadata["scifact_frozen_lambda"])
        if not math.isfinite(lam):
            raise ValueError("Finite frozen SciFact lambda required")
        return int(shifted_budget(aligned, available, lam)[0])

    def score(self, query_id: str, features: list[dict[str, Any]]) -> CandidateScores:
        """Apply frozen candidate pipeline, preserving undefined features as NaN."""
        if self.metadata["kind"] != "candidate_scorer":
            raise ValueError("Wrong artifact kind")
        x = [[np.nan if row[name] is None else float(row[name]) for name in self.feature_names] for row in features]
        return CandidateScores(query_id, [row["doc_id"] for row in features], self.pipeline.predict(x).tolist())

def semantic_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Compare exact semantic identities across machines without absolute paths."""
    value = json.loads(json.dumps(contract))
    value["model"].pop("local_snapshot", None)
    value["model"].pop("revision_limit", None)
    return value

def inspect_checkpoint(cache: Path, corpus_info: dict[str, Any], model_info: dict[str, Any],
                       ids: list[str], max_length: int = 256) -> tuple[np.ndarray, dict[str, Any]]:
    """Read and validate every committed row; never consume an uncommitted tail."""
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    expected = encoding_contract(corpus_info, model_info, ids, max_length)
    if semantic_contract(metadata["contract"]) != semantic_contract(expected):
        raise ValueError("Foreign corpus/model/revision/tokenizer/preprocessing cache")
    if json.loads((cache / "document_ids.json").read_text(encoding="utf-8")) != ids:
        raise ValueError("Cached ID-to-embedding ordering mismatch")
    embeddings = np.load(cache / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if (embeddings.shape != (len(ids), 384) or list(embeddings.shape) != metadata["shape"]
            or embeddings.dtype != np.float32):
        raise ValueError("Embedding shape/dtype mismatch")
    committed = metadata["completed_rows"]
    if (not isinstance(committed, int) or isinstance(committed, bool) or not 0 <= committed <= len(ids)
            or metadata["status"] not in ("INCOMPLETE", "COMPLETE")
            or (metadata["status"] == "COMPLETE" and committed != len(ids))):
        raise ValueError("Invalid checkpoint boundary/status")
    for start in range(0, committed, 2048):
        part = embeddings[start:min(committed, start + 2048)]
        if not np.isfinite(part).all() or not np.allclose(np.linalg.norm(part, axis=1), 1, atol=2e-5, rtol=0):
            raise ValueError("Nonfinite or incorrectly normalized committed embeddings")
    if metadata["status"] == "COMPLETE":
        if (digest(cache / "embeddings.npy") != metadata["embedding_sha256"]
                or digest(cache / "document_ids.json") != metadata["document_ids_sha256"]):
            raise ValueError("Completed cache byte hash mismatch")
    return embeddings, metadata

def encoding_contract(corpus_info: dict[str, Any], model_info: dict[str, Any], ids: list[str], max_length: int) -> dict[str, Any]:
    """Describe fixed row alignment, local weights and original text processing."""
    return {"dataset": "fiqa", "corpus_sha256": corpus_info["sha256"], "document_order_sha256": identity(ids),
            "model": model_info, "max_seq_length": max_length, "dtype": "float32",
            "text_construction": "title + single space + text, without stripping",
            "normalization": "src.retrieval.dense.DenseRetriever._normalize, floor=1e-12",
            "rows": len(ids)}

def verify_dense_cache(cache: Path, corpus_info: dict[str, Any], model_info: dict[str, Any],
                       ids: list[str], max_length: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify a complete compatible cache in bounded chunks without overwriting."""
    embeddings, metadata = inspect_checkpoint(cache, corpus_info, model_info, ids, max_length)
    if metadata["status"] != "COMPLETE" or metadata["completed_rows"] != len(ids):
        raise ValueError("Dense cache is incomplete; resume preparation first")
    return embeddings, metadata
