"""Persist the corpus-only BM25 and normalized vector index used by the RAG."""

from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

from ocr_rag_ab import BM25Index, Chunk, make_chunks, rank_query, read_jsonl


SCHEMA_VERSION = 1
CARD_SCHEMA_VERSION = 1
CARD_FIELDS = {"id", "pdf_page", "anchor", "kind", "title", "text"}
CARD_KINDS = {"table", "figure", "frame", "formula"}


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

    @classmethod
    def build(cls, pages, embedding, *, extra_chunks=()):
        chunks = make_chunks(read_jsonl(pages))
        chunks.extend(extra_chunks)
        corpus = [chunk.render(True) for chunk in chunks]
        vectors = embedding.encode(corpus, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        return cls(chunks, BM25Index.build(corpus), vectors)

    def query(self, question, embedding, np, limit=4):
        query = question["question"] + " " + " ".join(question["options"].values())
        indices = rank_query(query, self.lexical.score(query, np), self.vectors, embedding, np, limit=limit)
        return [
            dict(key=chunk.key, pdf=chunk.pdf, kind=chunk.kind, text=chunk.render(True))
            for chunk in (self.chunks[index] for index in indices)
        ]

    @classmethod
    def load(cls, path, expected, np):
        with zipfile.ZipFile(path) as bundle:
            if json.loads(bundle.read("manifest.json")) != expected:
                raise ValueError("Corpus index signature has changed")
            chunks = [Chunk(**{**row, "facts": tuple(row["facts"])}) for row in json.loads(bundle.read("chunks.json"))]
            records = json.loads(bundle.read("lexical.json"))
            lexical = BM25Index(records["lengths"], {
                term: [tuple(posting) for posting in postings] for term, postings in records["postings"].items()
            })
            vectors = np.load(io.BytesIO(bundle.read("vectors.npy")), allow_pickle=False)
        if len(chunks) != len(lexical.lengths) or (len(chunks), expected["embedding_dimension"]) != vectors.shape:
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
