"""Hybrid retrieval: BM25 + dense → Reciprocal Rank Fusion → doc-level rerank.

Pipeline for one ticket
-----------------------
1. **Query building** — subject (weighted ×2) + subcategory + description,
   expanded with a small store-staff→KB synonym map ("card machine" →
   "PIN pad payment terminal").  Store staff and runbook authors use different
   words; this is the cheapest fix for that vocabulary gap.
2. **First stage** — top-K chunks from BM25 (exact tokens: error codes such as
   ``E-407``/``0x8004``, model names, versions) and from dense similarity
   (paraphrases).  Each catches what the other misses.
3. **RRF fusion** (k=60) — rank-based, so no score calibration between two
   very different scorers is required.
4. **Doc-level rerank** — chunks are aggregated per document and re-scored with
   (a) fused chunk evidence, (b) similarity of the ticket to the doc's
   *Symptoms/Overview* sections (tickets describe symptoms, runbooks list
   them), and (c) a soft prior for the ticket's category.  The prior is soft on
   purpose: ~5% of tickets are mis-categorised by the submitter.
5. **Confidence** — the final score is on a fixed 0-1 scale so a threshold can
   be applied; below it the agent does not pretend it found the right runbook.
"""
from __future__ import annotations

import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import SETTINGS
from ..schemas import Chunk, RetrievedDoc
from .chunker import load_kb
from .embeddings import make_embedder

STOP = set("""a an and are as at be been but by can for from has have i if in into is it its
of on or our please so that the their then there these this to was we were will with you your
not no any all also just very really some get got still been being""".split())

SYNONYMS = {
    r"\bwon'?t (start|boot|turn on)\b": "startup failure boot power",
    r"\b(frozen|freez\w*|stuck|hang\w*|unresponsive)\b": "frozen unresponsive freeze",
    r"\bcard (machine|reader)\b": "pin pad payment terminal reader",
    r"\b(wifi|wi-fi|wireless|internet)\b": "wi-fi network wireless connectivity",
    r"\b(ice ?cream|soft[- ]?serve|froyo)\b": "soft serve machine",
    r"\breceipts?\b": "receipt printer",
    r"\b(kot|kitchen ticket|kitchen printer)\b": "kitchen printer order ticket",
    r"\b(zomato|swiggy|aggregator)\b": "aggregator integration zomato swiggy online orders",
    r"\bkds\b": "kitchen display system kds",
    r"\b(slow|lag\w*|sluggish)\b": "slow performance latency",
    r"\b(garbled|gibberish|weird characters|misaligned)\b": "garbled wrong output encoding",
    r"\bblank\b": "blank receipt wrong output thermal",
    r"\b(eod|end of day|settlement|close out)\b": "end-of-day settlement",
    r"\bip address|dhcp\b": "dhcp ip address lease",
    r"\btoo (hard|icy)|over-?freez\w*|overcool\w*\b": "overcooling temperature",
    r"\bnot cold|warm|melting\b": "not cooling temperature",
}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text)
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        out.append(t)
        if "-" in t or "." in t:  # also index the parts of "e-407", "v4.2.1"
            out.extend(p for p in re.split(r"[.\-]", t) if len(p) > 1 and p not in STOP)
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            out.append(t[:-1])
    return out


def expand_query(text: str) -> str:
    extra = [rep for pat, rep in SYNONYMS.items() if re.search(pat, text, re.I)]
    return text + (" " + " ".join(extra) if extra else "")


def build_query(subject: str, description: str, subcategory: str | None = None, system: str | None = None) -> str:
    q = f"{subject}. {subject}. {subcategory or ''}. {description[:1200]} {system or ''}"
    return expand_query(q)


class BM25:
    """Okapi BM25 over an inverted index (no external dependency)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.72):
        self.k1, self.b = k1, b
        self.n = len(docs)
        dl = np.array([len(d) for d in docs], float)
        avgdl = float(dl.mean()) if self.n else 1.0
        self.norm = k1 * (1 - b + b * dl / avgdl)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                tmp[t].append((i, f))
        for t, lst in tmp.items():
            ids = np.array([i for i, _ in lst])
            tfs = np.array([f for _, f in lst], float)
            self.postings[t] = (ids, tfs)
        self.idf = {t: math.log(1 + (self.n - len(v[0]) + 0.5) / (len(v[0]) + 0.5)) for t, v in self.postings.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for t, qtf in Counter(q).items():
            p = self.postings.get(t)
            if p is None:
                continue
            ids, tfs = p
            s[ids] += self.idf[t] * tfs * (self.k1 + 1) / (tfs + self.norm[ids]) * min(qtf, 3) ** 0.5
        return s


class KBIndex:
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.embedder = embedder
        index_texts = [self._index_text(c) for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in index_texts])
        self.embedder.fit(index_texts)
        self.emb = self.embedder.encode(index_texts)
        self.by_doc: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.by_doc[c.doc_id].append(i)
        self.doc_titles = {c.doc_id: c.doc_title for c in chunks}
        # per-doc "symptom profile" vector = mean of symptoms/overview/title chunks
        self.doc_profile = {}
        for d, idxs in self.by_doc.items():
            sel = [i for i in idxs if chunks[i].section_type in ("symptoms", "overview")] or idxs[:2]
            v = self.emb[sel].mean(0)
            self.doc_profile[d] = v / (np.linalg.norm(v) + 1e-9)

    @staticmethod
    def _index_text(c: Chunk) -> str:
        return f"{c.section_path}\n{c.text}"

    # ------------------------------------------------------------ build/io
    @classmethod
    def build(cls, kb_dir: Path | None = None) -> "KBIndex":
        kb_dir = kb_dir or SETTINGS.dataset_dir / "kb"
        chunks = load_kb(kb_dir, SETTINGS.chunk_max_words, SETTINGS.chunk_overlap_words)
        emb = make_embedder(SETTINGS.embedding_backend, SETTINGS.st_model_name, SETTINGS.lsa_dims)
        return cls(chunks, emb)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(self.embedder, "model", None) is not None:  # don't pickle torch models
            raise RuntimeError("ST backend index is rebuilt on load; nothing to save")
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_or_build(cls, path: Path | None = None) -> "KBIndex":
        path = path or SETTINGS.artifacts_dir / "kb_index.pkl"
        if path.exists() and SETTINGS.embedding_backend in ("auto", "lsa"):
            try:
                with open(path, "rb") as f:
                    idx = pickle.load(f)
                if SETTINGS.embedding_backend == "lsa" or idx.embedder.name.startswith("lsa"):
                    return idx
            except Exception:  # noqa: BLE001 — stale pickle → rebuild
                pass
        idx = cls.build()
        try:
            idx.save(path)
        except RuntimeError:
            pass
        return idx

    # ------------------------------------------------------------- search
    def search_chunks(self, query: str, k: int | None = None, doc_types: tuple[str, ...] | None = None,
                      mode: str = "hybrid") -> list[tuple[int, float, dict]]:
        k = k or SETTINGS.first_stage_k
        mask = np.ones(len(self.chunks), bool)
        if doc_types:
            mask = np.array([c.doc_type in doc_types for c in self.chunks])
        bm = self.bm25.scores(tokenize(query))
        qv = self.embedder.encode([query], is_query=True)[0]
        dn = self.emb @ qv
        bm[~mask] = -1e9
        dn[~mask] = -1e9
        fused: dict[int, float] = defaultdict(float)
        comp: dict[int, dict] = defaultdict(dict)
        rk = SETTINGS.rrf_k
        if mode in ("hybrid", "bm25"):
            for r, i in enumerate(np.argsort(-bm)[:k]):
                if bm[i] <= 0:
                    break
                fused[i] += 1 / (rk + r + 1)
                comp[i]["bm25_rank"] = r + 1
        if mode in ("hybrid", "dense"):
            for r, i in enumerate(np.argsort(-dn)[:k]):
                fused[i] += 1 / (rk + r + 1)
                comp[i]["dense_rank"] = r + 1
                comp[i]["cos"] = round(float(dn[i]), 4)
        ranked = sorted(fused.items(), key=lambda x: -x[1])
        return [(i, s, comp[i]) for i, s in ranked]

    def rank_docs(self, query: str, category_hint: str | None = None, doc_types=("runbook",), k: int = 5,
                  mode: str = "hybrid", rerank: bool = True, doc_prior: dict[str, float] | None = None) -> list[RetrievedDoc]:
        hits = self.search_chunks(query, doc_types=doc_types, mode=mode)
        per_doc: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, s, _ in hits:
            per_doc[self.chunks[i].doc_id].append((i, s))
        if not per_doc:
            return []
        max_rrf = 2 / (SETTINGS.rrf_k + 1) if mode == "hybrid" else 1 / (SETTINGS.rrf_k + 1)
        qv = self.embedder.encode([query], is_query=True)[0]
        out = []
        for d, lst in per_doc.items():
            lst.sort(key=lambda x: -x[1])
            top = lst[0][1] / max_rrf
            breadth = min(1.0, sum(s for _, s in lst[:4]) / (max_rrf * 2.2))
            if rerank:
                sym = max(0.0, float(self.doc_profile[d] @ qv))
                cat = self.chunks[lst[0][0]].category
                prior = 1.0 if (category_hint and cat == category_hint) else 0.0
                w = SETTINGS.category_prior_weight
                score = 0.35 * top + 0.25 * breadth + 0.40 * sym
                score = (1 - w) * score + w * prior * score ** 0.5  # prior only amplifies real evidence
                hp = (doc_prior or {}).get(d, 0.0)
                if doc_prior:
                    wp = SETTINGS.history_prior_weight
                    score = (1 - wp) * score + wp * hp * score ** 0.5
                why = (f"rrf_top={top:.2f} breadth={breadth:.2f} symptom_sim={sym:.2f} "
                       f"cat_prior={prior:.0f} history_prior={hp:.2f}")
            else:
                score = 0.6 * top + 0.4 * breadth
                why = f"rrf_top={top:.2f} breadth={breadth:.2f}"
            out.append(RetrievedDoc(doc_id=d, score=round(min(score, 1.0), 4),
                                    best_chunks=[self.chunks[i] for i, _ in lst[:3]], why=why))
        out.sort(key=lambda r: -r.score)
        return out[:k]

    def doc_chunks(self, doc_id: str) -> list[Chunk]:
        return [self.chunks[i] for i in self.by_doc.get(doc_id, [])]
