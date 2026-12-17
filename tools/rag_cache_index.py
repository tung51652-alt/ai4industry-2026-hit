"""Persist the corpus-only BM25 and normalized vector index used by the RAG."""

from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile

from calc_rag_rules import fold_vi
from ocr_rag_ab import Chunk, DualTechBM25, make_chunks, rank_query, read_jsonl


SCHEMA_VERSION = 2
CARD_SCHEMA_VERSION = 1
CARD_FIELDS = {"id", "pdf_page", "anchor", "kind", "title", "text"}
CARD_KINDS = {"table", "figure", "frame", "formula"}

NEGATIVE_QUERY_RE = re.compile(
    r"\b(?:ngoai tru|khong (?:dung|chinh xac|phu hop|thoa man)|"
    r"(?:chon|danh dau|liet ke)[^.!?\n]{0,90}\bsai|"
    r"(?:mo ta|phuong an|phat bieu|nhan dinh)\s+(?:nao\s+)?sai|except|false statements?)\b",
    re.I,
)
COMPARE_QUERY_RE = re.compile(
    r"\b(?:so sanh|khac nhau|khac biet|giong nhau|uu diem|nhuoc diem|"
    r"nao sau day|phat bieu nao|nhan dinh nao|menh de nao)\b",
    re.I,
)
PROTOCOL_FAMILIES = [
    ("profibus", re.compile(r"\bprofibus(?:\s*[-]?\s*(?:dp|pa|fms))?\b|\bfdl\b", re.I)),
    ("profinet", re.compile(r"\bprofinet\b", re.I)),
    ("modbus", re.compile(r"\bmodbus\b", re.I)),
    ("devicenet", re.compile(r"\bdevicenet\b", re.I)),
    ("canopen", re.compile(r"\bcanopen\b", re.I)),
    ("can", re.compile(r"\bcan\b", re.I)),
    ("interbus", re.compile(r"\binterbus\b", re.I)),
    ("asi", re.compile(r"\bas-i\b|\bactuator[- ]sensor[- ]interface\b", re.I)),
    ("ff", re.compile(r"\bfoundation\s+fieldbus\b|\bff\s+h1\b|\bhse\b", re.I)),
    ("ethernet", re.compile(r"\bethernet\b|\b10base[-a-z0-9]*\b|\b100base[-a-z0-9]*\b|\b802\.3\b", re.I)),
    ("hart", re.compile(r"\bhart\b", re.I)),
    ("opc", re.compile(r"\bopc\b", re.I)),
    ("mbp", re.compile(r"\bmbp\b|\biec\s*1158-2\b", re.I)),
    ("hdlc", re.compile(r"\bhdlc\b", re.I)),
    ("rs232", re.compile(r"\brs-?232\b|\beia(?:/tia)?-?232\b", re.I)),
    ("rs422", re.compile(r"\brs-?422\b", re.I)),
    ("rs485", re.compile(r"\brs-?485\b", re.I)),
]


def detect_protocols(text):
    found = {name for name, pat in PROTOCOL_FAMILIES if pat.search(text)}
    if "devicenet" in found or "canopen" in found:
        found.discard("can")
    return found


def needs_option_queries(question):
    if question.get("question_type") == "multiple_choice":
        return True
    stem_f = fold_vi(question["question"])
    return bool(NEGATIVE_QUERY_RE.search(stem_f) or COMPARE_QUERY_RE.search(stem_f))


def parse_cards(raw):
    chunks = []
    seen = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            card = json.loads(line)
            if (not isinstance(card, dict) or not CARD_FIELDS <= card.keys()
                    or card.keys() - CARD_FIELDS - {"group_id"}
                    or any(not isinstance(card[key], str) or not card[key].strip()
                           for key in card.keys() - {"pdf_page"})
                    or type(card["pdf_page"]) is not int or not 1 <= card["pdf_page"] <= 271
                    or card["kind"] not in CARD_KINDS or card["id"] in seen):
                raise ValueError("invalid fields or duplicate id")
        except ValueError as exc:
            raise ValueError(f"Structured card line {line_number}: {exc}") from exc
        seen.add(card["id"])
        text = f"{card['title']} ({card['anchor']})\n{card['text'].strip()}"
        chunks.append(Chunk(key=f"structured:{card['id']}", pdf=card["pdf_page"], kind=card["kind"], text=text))
    if not chunks:
        raise ValueError("Structured cards file contains no cards")
    return chunks


def signature(pages, model, embedding, *, cards_digest=None):
    from importlib.metadata import version
    import torch

    # Kaggle mounts model datasets immutably. Include location and file modification
    # metadata so local replacements invalidate the cache without re-reading weights.
    files = [
        [str(path.relative_to(model)), path.stat().st_size, path.stat().st_mtime_ns]
        for path in sorted(model.rglob("*")) if path.is_file()
    ]
    if not files:
        raise ValueError(f"Embedding model directory is empty: {model}")
    manifest = {
        "schema": SCHEMA_VERSION,
        "ocr_sha256": hashlib.sha256(pages.read_bytes()).hexdigest(),
        "pipeline_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("rag_cache_index.py", "ocr_rag_ab.py")
        },
        "embedding_path": str(model.resolve()),
        "embedding_files": files,
        "embedding_dimension": embedding.get_sentence_embedding_dimension(),
        "embedding_dtype": str(embedding.dtype),
        "runtime": {package: version(package) for package in ("sentence-transformers", "transformers", "torch", "numpy")},
        "device": str(embedding.device),
        "gpu": torch.cuda.get_device_name(embedding.device) if embedding.device.type == "cuda" else None,
    }
    if cards_digest is not None:
        manifest["structured_cards"] = {"schema": CARD_SCHEMA_VERSION, "sha256": cards_digest}
    return manifest


class RetrievalIndex:
    def __init__(self, chunks, lexical, vectors):
        self.chunks = chunks
        self.lexical = lexical
        self.vectors = vectors
        self.corpus = [chunk.render(True) for chunk in chunks]
        self._chunk_protos = [detect_protocols(text) for text in self.corpus]
        self._proto_masks = None

    @classmethod
    def build(cls, pages, embedding, *, extra_chunks=()):
        chunks = make_chunks(read_jsonl(pages))
        chunks.extend(extra_chunks)
        corpus = [chunk.render(True) for chunk in chunks]
        vectors = embedding.encode(corpus, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        return cls(chunks, DualTechBM25.build(corpus), vectors)

    def _rrf_single(self, query_text, embedding, np, top_n=50):
        lex = self.lexical.score(query_text, np)
        qvec = embedding.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
        dense = self.vectors @ qvec
        fused = np.zeros(len(self.corpus), dtype=np.float32)
        for scores in (lex, dense):
            order = (-scores).argsort()[:top_n]
            fused[order] += 1.0 / (60.0 + np.arange(len(order), dtype=np.float32))
        return fused

    def _ensure_proto_masks(self, np):
        if self._proto_masks is None:
            self._proto_masks = {
                name: np.array([1.0 if name in ps else 0.0 for ps in self._chunk_protos], dtype=np.float32)
                for name, _ in PROTOCOL_FAMILIES
            }
        return self._proto_masks

    def query(self, question, embedding, np, limit=4):
        query = question["question"] + " " + " ".join(question["options"].values())
        indices = rank_query(query, self.lexical.score(query, np), self.vectors, embedding, np, limit=limit)
        return [
            dict(key=self.chunks[idx].key, pdf=self.chunks[idx].pdf, kind=self.chunks[idx].kind, text=self.corpus[idx])
            for idx in indices
        ]

    def query_v2(self, question, embedding, np, *, limit=6, char_cap=12000):
        stem = question["question"]
        opts = question["options"]
        full_q = stem + " " + " ".join(opts.values())
        fused = 1.0 * self._rrf_single(full_q, embedding, np) + 0.55 * self._rrf_single(stem, embedding, np)

        stem_protos = detect_protocols(stem)
        if len(stem_protos) == 1:
            proto = next(iter(stem_protos))
            masks = self._ensure_proto_masks(np)
            fused += np.where(fused > 0, 0.006 * masks[proto], 0.0)

        per_opt_top = {}
        if needs_option_queries(question):
            for letter, text in opts.items():
                if len(text.strip()) >= 3:
                    opt_fused = self._rrf_single(f"{stem} {text}", embedding, np)
                    fused += 0.30 * opt_fused
                    per_opt_top[letter] = int(opt_fused.argmax())

        ranked = list((-fused).argsort()[:max(limit, 12)])
        selected = ranked[:limit]
        if per_opt_top:
            for best_idx in per_opt_top.values():
                if best_idx not in selected and len(selected) < limit + 2:
                    selected.append(best_idx)

        out = []
        total_chars = 0
        for idx in selected[:limit]:
            chunk = self.chunks[idx]
            text = self.corpus[idx]
            if len(out) >= 4 and total_chars + len(text) > char_cap:
                break
            out.append(dict(key=chunk.key, pdf=chunk.pdf, kind=chunk.kind, text=text))
            total_chars += len(text)
        return out

    @classmethod
    def load(cls, path, expected, np):
        with zipfile.ZipFile(path) as bundle:
            if json.loads(bundle.read("manifest.json")) != expected:
                raise ValueError("Corpus index signature has changed")
            chunks = [Chunk(**{**row, "facts": tuple(row["facts"])}) for row in json.loads(bundle.read("chunks.json"))]
            records = json.loads(bundle.read("lexical.json"))
            lexical = DualTechBM25(
                records["acc_lengths"],
                {term: [tuple(p) for p in postings] for term, postings in records["acc_postings"].items()},
                records["fld_lengths"],
                {term: [tuple(p) for p in postings] for term, postings in records["fld_postings"].items()},
            )
            vectors = np.load(io.BytesIO(bundle.read("vectors.npy")), allow_pickle=False)
        if len(chunks) != len(lexical.acc_lengths) or (len(chunks), expected["embedding_dimension"]) != vectors.shape:
            raise ValueError("Invalid index dimensions")
        return cls(chunks, lexical, vectors)

    def save(self, path, manifest, np):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, filename = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
        os.close(fd)
        try:
            with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
                bundle.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
                bundle.writestr("chunks.json", json.dumps([asdict(chunk) for chunk in self.chunks], ensure_ascii=False))
                bundle.writestr("lexical.json", json.dumps(asdict(self.lexical), ensure_ascii=False))
                with bundle.open("vectors.npy", "w") as stream:
                    np.save(stream, self.vectors, allow_pickle=False)
            os.replace(filename, path)
        finally:
            Path(filename).unlink(missing_ok=True)


def prepare_index(pages, model, embedding, path, np, *, structured_cards=None):
    raw_cards = structured_cards.read_bytes() if structured_cards is not None else None
    digest = hashlib.sha256(raw_cards).hexdigest() if raw_cards is not None else None
    manifest = signature(pages, model, embedding, cards_digest=digest)
    try:
        return RetrievalIndex.load(path, manifest, np), "hit"
    except (FileNotFoundError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        cards = parse_cards(raw_cards) if raw_cards is not None else ()
        index = RetrievalIndex.build(pages, embedding, extra_chunks=cards)
        index.save(path, manifest, np)
        return index, "rebuilt"
