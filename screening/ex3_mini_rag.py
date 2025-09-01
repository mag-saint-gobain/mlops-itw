from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple
import math
import re


@dataclass
class Doc:
    id: str
    text: str


# Load corpus (put the six .md files into sample_docs/)
def load_docs(root: str = "sample_docs") -> list[Doc]:
    docs = []
    for p in Path(root).glob("*.md"):
        docs.append(Doc(id=p.name, text=p.read_text(encoding="utf-8")))
    return docs


# Baseline BM25 (tiny, no deps). Candidate can adjust tokenization/params.
class BM25:
    def __init__(self, docs: List[Doc], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.term_df: dict[str,int] = {}
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.doc_terms: list[list[str]] = []
        for d in docs:
            terms = re.findall(r"[a-z0-9]+", d.text.lower())
            self.doc_terms.append(terms)
            self.doc_len.append(len(terms))
            for t in set(terms):
                self.term_df[t] = self.term_df.get(t, 0) + 1
        self.avgdl = sum(self.doc_len)/max(1,self.N)


    def score(self, q: str, i: int) -> float:
        terms = self.doc_terms[i]
        tf: dict[Any, Any] = {}
        for t in terms: 
            tf[t] = tf.get(t,0)+1
        s = 0.0
        for qt in re.findall(r"[a-z0-9]+", q.lower()):
            if qt not in self.term_df: 
                continue
            n = self.term_df[qt]
            idf = math.log(1 + (self.N - n + 0.5)/(n + 0.5))
            s += idf * (tf.get(qt,0) * (self.k1+1)) / (tf.get(qt,0) + self.k1*(1 - self.b + self.b*self.doc_len[i]/self.avgdl))
        return s


    def topk(self, q: str, k: int=3) -> list[Tuple[str,float]]:
        scores = [(d.id, self.score(q, i)) for i,d in enumerate(self.docs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# TODO 1: Implement simple heading‑aware chunking (split on lines that start with '#', keep 20‑token overlap)
# TODO 2: Implement contextual_query(user_q: str, chat_history: list[str]) -> str that expands the query
# using recent chat topics (e.g., if history mentions "indexes", append synonyms: btree, cardinality)
# TODO 3: Evaluate with 5 queries and expected doc ids. Report Hit@3 and one failure analysis.