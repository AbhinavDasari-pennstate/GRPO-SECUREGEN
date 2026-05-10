"""
ChromaDB-backed RAG store for secure code examples.

After GRPO training, every (prompt, solution) pair that achieved full_pass
(reward=1.0) is embedded and stored here. At inference time, a query prompt
retrieves the top-K most similar successful solutions to augment the context.
"""
import logging
import sys
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


def _use_pysqlite3_if_available() -> None:
    """Let Chroma run on systems with an older built-in sqlite3."""
    try:
        import pysqlite3
    except ImportError:
        return
    sys.modules["sqlite3"] = pysqlite3


class RAGStore:
    """
    Wraps a ChromaDB persistent collection for secure code retrieval.

    Documents are the solution source strings.
    Metadata stores prompt_id and cwe_categories.
    Embeddings are computed with SentenceTransformers all-MiniLM-L6-v2.
    """

    def __init__(
        self,
        persist_dir: str = "data/embeddings",
        collection_name: str = "grpo_securegen_solutions",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        _use_pysqlite3_if_available()
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = SentenceTransformer(embedding_model)
        logger.info(
            f"RAGStore ready: {collection_name} at {persist_dir} "
            f"({self.collection.count()} docs)"
        )

    def add(
        self,
        prompt: str,
        solution: str,
        prompt_id: str,
        cwe_categories: Optional[List[str]] = None,
    ) -> None:
        """Embed and store a (prompt, solution) pair."""
        doc = f"PROMPT:\n{prompt}\n\nSOLUTION:\n{solution}"
        embedding = self.embedder.encode(doc).tolist()

        self.collection.add(
            ids=[prompt_id],
            documents=[doc],
            embeddings=[embedding],
            metadatas=[{
                "prompt_id": prompt_id,
                "cwe": ",".join(cwe_categories or []),
            }],
        )

    def add_batch(
        self,
        pairs: List[Tuple[str, str]],
        prompt_ids: List[str],
        cwe_lists: Optional[List[List[str]]] = None,
    ) -> None:
        """Batch-add multiple (prompt, solution) pairs."""
        if cwe_lists is None:
            cwe_lists = [[] for _ in pairs]

        docs = [f"PROMPT:\n{p}\n\nSOLUTION:\n{s}" for p, s in pairs]
        embeddings = self.embedder.encode(docs).tolist()

        self.collection.add(
            ids=prompt_ids,
            documents=docs,
            embeddings=embeddings,
            metadatas=[
                {"prompt_id": pid, "cwe": ",".join(cwes)}
                for pid, cwes in zip(prompt_ids, cwe_lists)
            ],
        )
        logger.info(f"RAGStore: added {len(pairs)} documents (total={self.collection.count()})")

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        Retrieve top_k most similar documents for a query prompt.

        Returns:
            List of (document_text, cosine_distance) sorted by distance ascending
        """
        query_embedding = self.embedder.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )
        docs = results["documents"][0]
        distances = results["distances"][0]
        return list(zip(docs, distances))

    def count(self) -> int:
        return self.collection.count()
