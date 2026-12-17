import numpy as np

from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.dense import DenseIndex
from app.retrieval.fusion import dedup, rrf


def test_tokenize_normalizes_numbers_and_stems():
    assert tokenize("Net sales were $391,035 million in fiscal 2024; risks increasing") == [
        "net", "sale", "391035", "million", "fiscal", "2024", "risk", "increas"]


def test_bm25_matches_hand_computed_score():
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add("apple revenue")          # doc 0, len 2
    idx.add("banana")                 # doc 1, len 1
    idx.add("apple apple pie crust")  # doc 2, len 4
    # avgdl = 7/3, N = 3, df(apple) = 2 -> idf = ln(1 + (3-2+0.5)/(2+0.5)) = ln(1.6)
    idf = np.log(1.6)

    def term(tf, dl):
        return idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / (7 / 3)))

    scores = dict(idx.search("apple", 10))
    assert set(scores) == {0, 2}
    assert np.isclose(scores[0], term(1, 2)) and np.isclose(scores[2], term(2, 4))


def test_bm25_rare_terms_weigh_more():
    idx = BM25Index()
    for t in ["revenue grew", "revenue fell", "revenue tolminc"]:
        idx.add(t)
    assert idx.search("revenue tolminc", 3)[0][0] == 2


def test_dense_search_orders_by_cosine():
    d = DenseIndex()
    d.add(np.array([[1, 0], [0.7, 0.7], [0, 1]], dtype=np.float32))
    hits = d.search(np.array([1.0, 0.1]), 2)
    assert [i for i, _ in hits] == [0, 1]
    assert np.isclose(hits[0][1], 1 / np.sqrt(1.01), atol=1e-5)


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == 1  # ranks 1 and 2
    assert ids[1] == 3  # ranks 3 and 1
    assert np.isclose(dict(fused)[4], 1 / 63)


def test_dedup_drops_near_duplicates():
    m = np.array([[1, 0], [0.999, 0.0447], [0, 1]], dtype=np.float32)
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    assert dedup([0, 1, 2], m, 0.95) == [0, 2]
    assert dedup([0, 1, 2], m, 0.95, kinds=["text", "table", "text"]) == [0, 1, 2]


def test_mentioned_documents_matches_file_stems():
    from app.retrieval.hybrid import mentioned_documents
    from app.store import ChunkRecord

    recs = [ChunkRecord(i, "d", f, "", 1, 1, "text", "") for i, f in
            enumerate(["apple-10k.pdf", "alphabet-10k.pdf", "amazon-10k.pdf", "apple-10k.pdf"])]
    assert mentioned_documents(recs, "Compare Apple and Amazon revenue") == [
        "apple-10k.pdf", "amazon-10k.pdf"]
    assert mentioned_documents(recs, "What is pineapple revenue?") == []


def test_snapshot_taken_before_a_delete_stays_consistent(tmp_path):
    import numpy as np

    from app.ingestion.chunker import Chunk
    from app.store import KnowledgeBase

    kb = KnowledgeBase(tmp_path)
    rng = np.random.default_rng(0)
    for doc, word in (("a", "alpha"), ("b", "beta")):
        chunks = [Chunk(f"{word} chunk {i}", "S", 1, 1, "text") for i in range(3)]
        kb.add_document(doc, f"{doc}.pdf", 1, chunks, rng.normal(size=(3, 8)))
    records, matrix, bm25 = kb.snapshot()
    assert kb.delete_document("a") and not kb.delete_document("a")

    hits = kb.bm25_search("beta", 10, limit=len(records), index=bm25)
    assert hits and all(records[i].filename == "b.pdf" for i, _ in hits)
    assert len(records) == matrix.shape[0] == 6           # the old snapshot is untouched
    assert [r.filename for r in kb.snapshot()[0]] == ["b.pdf"] * 3
