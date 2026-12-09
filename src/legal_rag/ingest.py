"""Ingestion: official PDFs -> clean lines -> legal structure -> khoản-level chunks (JSONL).

Run: uv run python -m legal_rag.ingest
"""

from __future__ import annotations

import json
import re
import tomllib
import unicodedata
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CHUNKS_PATH = DATA / "processed" / "chunks.jsonl"

# Body text is 14pt. Footnotes (12pt), footnote markers (9pt) and the e-signature stamp (8pt) are dropped.
BODY_MIN_SIZE = 13

NOISE = re.compile(r"^(CÔNG BÁO/Số .*|\d+|\(Xem tiếp Công báo.*\))$")
CONTINUED = re.compile(r"^\(Tiếp theo Công báo")
END = re.compile(r"^(TM\. |VĂN PHÒNG QUỐC HỘI$|XÁC THỰC VĂN BẢN HỢP NHẤT)")
CHUONG = re.compile(r"^Chương [IVXLC]+\b")
MUC = re.compile(r"^Mục \d+\b")
DIEU = re.compile(r"^Điều (\d+)([a-z]?)\.\s*(.*)")
KHOAN = re.compile(r"^(\d+)([a-z]?)\.\s")
DIEM = re.compile(r"^[a-zđ]\)\s")
REF_DIEU = re.compile(r"Điều (\d+[a-z]?)")
REPEALED = re.compile(r"^(\d+[a-z]?\.\s*)?\(được bãi bỏ\)\.?$")

Line = tuple[str, bool]  # (text, is_bold)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_short: str
    chuong: str
    muc: str
    dieu: str
    dieu_title: str
    khoan: str | None
    text: str
    # For amending documents: the articles (Điều) of the amended document this chunk changes.
    amends_dieu: list[str] = field(default_factory=list)


def load_sources() -> list[dict]:
    return tomllib.loads((DATA / "sources.toml").read_text(encoding="utf-8"))["doc"]


def fetch(sources: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for doc in sources:
        for f in doc["files"]:
            dest = RAW / f["name"]
            if not dest.exists():
                print(f"downloading {f['name']}")
                urllib.request.urlretrieve(f["url"], dest)


def pdf_lines(path: Path, continued: bool = False) -> list[Line]:
    """Body-text lines of a PDF with a bold flag. `continued`: skip the gazette preamble of a part 2+ file."""
    out: list[Line] = []
    skipping = continued
    for page in pymupdf.open(path):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["size"] >= BODY_MIN_SIZE]
                text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", "".join(s["text"] for s in spans)))
                text = text.strip()
                if not text or NOISE.match(text):
                    continue
                if skipping:
                    skipping = not CONTINUED.match(text)
                    continue
                bold = sum(len(s["text"].strip()) for s in spans if "Bold" in s["font"] or s["flags"] & 16)
                out.append((text, bold * 2 > len(text.replace(" ", ""))))
    return out


def _join(lines: list[str]) -> str:
    """Join wrapped PDF lines; keep a line break before each điểm."""
    out = ""
    for ln in lines:
        out += ("\n" if out and DIEM.match(ln) else " " if out else "") + ln
    return out


def _is_next(num: str, suffix: str, last: tuple[int, str]) -> bool:
    """Numbering must advance by one (5 -> 6) or add a letter suffix (5 -> 5a): rejects wrapped lines
    that happen to start with a number and quoted articles inside amending documents."""
    n = int(num)
    return (n == last[0] + 1 and not suffix) or (n == last[0] and suffix > last[1])


def parse(lines: list[Line], doc: dict) -> list[Chunk]:
    split_khoan = "amends" not in doc
    chunks: list[Chunk] = []
    chuong = muc = ""
    heading = None  # which title the following bold lines continue: "chuong" | "muc" | "dieu"
    art: dict | None = None
    last_dieu = (0, "")

    def close() -> None:
        if art:
            chunks.extend(_article_chunks(art, doc, split_khoan))

    for text, bold in lines:
        if END.match(text):
            break
        m = DIEU.match(text)
        if bold and CHUONG.match(text):
            close()
            art, chuong, muc, heading = None, text, "", "chuong"
        elif bold and MUC.match(text):
            close()
            art, muc, heading = None, text, "muc"
        elif bold and m and _is_next(m[1], m[2], last_dieu):
            close()
            last_dieu = (int(m[1]), m[2])
            art = {
                "num": m[1] + m[2],
                "title": m[3],
                "chuong": chuong,
                "muc": muc,
                "parts": [[None, []]],
                "last_k": (0, ""),
            }
            heading = "dieu"
        elif bold and heading == "chuong":
            chuong += " " + text
        elif bold and heading == "muc":
            muc += " " + text
        elif bold and heading == "dieu" and not text.startswith(('"', "“")):  # quoted = amendment body
            art["title"] += " " + text
        elif art:
            heading = None
            k = KHOAN.match(text)
            if split_khoan and k and _is_next(k[1], k[2], art["last_k"]):
                art["last_k"] = (int(k[1]), k[2])
                art["parts"].append([k[1] + k[2], [text]])
            else:
                art["parts"][-1][1].append(text)
    close()
    return chunks


def _article_chunks(art: dict, doc: dict, split_khoan: bool) -> list[Chunk]:
    parts = [(k, _join(lines)) for k, lines in art["parts"] if lines]
    if len(parts) > 1 and parts[0][0] is None:  # lead-in ("Trong Luật này, ... như sau:") goes with khoản 1
        (_, intro), (k1, text1), *rest = parts
        parts = [(k1, f"{intro}\n{text1}"), *rest]
    base = f"{doc['id']}/d{art['num']}"
    amends: list[str] = []
    if "amends" in doc:
        # ponytail: whole-article granularity for amending docs; per-khoản split needs quote-aware parsing.
        body = " ".join(text for _, text in parts)
        amends = list(dict.fromkeys(REF_DIEU.findall(art["title"]) or REF_DIEU.findall(body)))
    return [
        Chunk(
            id=f"{base}/k{k}" if k else base,
            doc_id=doc["id"],
            doc_short=doc["short"],
            chuong=art["chuong"],
            muc=art["muc"],
            dieu=art["num"],
            dieu_title=art["title"].strip(),
            khoan=k,
            text=text,
            amends_dieu=amends,
        )
        for k, text in parts
        if not REPEALED.match(text)
    ]


def build_chunks(sources: list[dict]) -> list[Chunk]:
    chunks = []
    for doc in sources:
        lines = [ln for i, f in enumerate(doc["files"]) for ln in pdf_lines(RAW / f["name"], continued=i > 0)]
        chunks += parse(lines, doc)
    return chunks


def main() -> None:
    sources = load_sources()
    fetch(sources)
    chunks = build_chunks(sources)
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    for doc in sources:
        cs = [c for c in chunks if c.doc_id == doc["id"]]
        print(f"{doc['id']}: {len({c.dieu for c in cs})} điều, {len(cs)} chunks")
    print(f"-> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
