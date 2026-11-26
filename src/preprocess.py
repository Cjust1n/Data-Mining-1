"""Task 1 (preprocessing) and Task 3 (transactional databases).

Each function returns its result plus a log of what it removed or changed, so
the notebook can report every preprocessing step with its effect.
"""
from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict

import numpy as np
import pandas as pd

YEAR_MIN, YEAR_MAX = 2015, 2025
AUTHOR_SEP = " | "

# Renamed or co-located editions of the same conference (regex on the start of
# the name -> replacement). DBLP keeps the old name on old volumes.
VENUE_ALIASES = [
    (re.compile(r"^NIPS\b"), "NeurIPS"),
    (re.compile(r"^NAACL-HLT\b"), "NAACL"),
    (re.compile(r"^(ACL|EMNLP)/IJCNLP\b"), r"\1"),
    (re.compile(r"^VISIGRAPP\b.*$"), "VISIGRAPP"),
]

_WS = re.compile(r"\s+")
# Volume / part markers that split one conference over several books,
# e.g. "ECCV (12)", "HCI (35)", "MICCAI (5)", "ICIC (II)", "ACIIDS (Part 1)".
_VOLUME = re.compile(
    r"\s*\((?:\d+|[IVXL]+|Part\s*[\dIVX]+|Vol(?:ume)?\.?\s*[\dIVX]+)\)", re.I)
# Main-track volumes of one conference: "NAACL (Long Papers)", "ICLR (Poster)".
# Separate tracks (Findings, Workshops, Companion, Demos, ...) stay separate venues.
_MAIN_TRACK = re.compile(
    r"\s*\((?:(?:long|short|full|regular)\s+papers?|posters?|oral|main(?:\s+(?:conference|track))?)\)",
    re.I)
_WORKSHOP_N = re.compile(r"\((Workshops?)\s+\d+\)", re.I)  # "(Workshops 3)" -> "(Workshops)"
_YEAR_TOKEN = re.compile(r"\s*['’]?(?:19|20)\d{2}\b")


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return _WS.sub(" ", s).strip()


def normalize_author(name: str) -> str:
    """Unicode NFC + whitespace cleanup.

    DBLP already resolves name variants to one canonical person name, and adds
    a 4-digit suffix ("Wei Wang 0001") to tell homonymous people apart. That
    suffix is kept on purpose: removing it would merge different researchers.
    """
    return normalize_text(name)


def normalize_venue_base(booktitle: str) -> str:
    """Strip volume/part markers and year tokens from a DBLP booktitle."""
    s = normalize_text(booktitle)
    s = _VOLUME.sub("", s)
    s = _MAIN_TRACK.sub("", s)
    s = _WORKSHOP_N.sub(r"(\1)", s)
    s = _YEAR_TOKEN.sub("", s)
    s = _WS.sub(" ", s).strip(" ,;:-")
    for pattern, repl in VENUE_ALIASES:
        s = pattern.sub(repl, s)
    return s


def normalize_title(title: str) -> str:
    s = unicodedata.normalize("NFKC", title or "").casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return _WS.sub(" ", s).strip()


def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Clean raw <inproceedings> records. Returns (publications, step_log)."""
    log: list[dict] = []
    df = raw.copy()

    def step(name, reason, before, after, **extra):
        log.append(OrderedDict(step=name, reason=reason, rows_before=before,
                               rows_after=after, removed=before - after, **extra))

    # 1. publication type: the raw file already holds only <inproceedings>
    #    (conference and workshop papers); drop records DBLP marks withdrawn.
    n0 = len(df)
    withdrawn = df["publtype"].fillna("").str.contains("withdrawn")
    df = df[~withdrawn]
    step("Pilih inproceedings, buang record withdrawn",
         "Hanya paper konferensi/workshop yang relevan; paper yang ditarik bukan publikasi sah",
         n0, len(df))

    # 2. year consistency: numeric, within 2015-2025
    n0 = len(df)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    missing_year = int(df["year"].isna().sum())
    df = df[df["year"].between(YEAR_MIN, YEAR_MAX)].copy()
    df["year"] = df["year"].astype("int16")
    step("Konsistensi tahun + filter 2015-2025",
         "Tahun dikonversi ke integer; nilai non-numerik/kosong tidak bisa ditempatkan di periode",
         n0, len(df), missing_year=missing_year)

    # 3. missing values
    n0 = len(df)
    miss = {c: int(df[c].isna().sum()) for c in ("authors", "booktitle", "title")}
    df = df[df["authors"].notna() & df["booktitle"].notna()].copy()
    df["title"] = df["title"].fillna("")
    step("Tangani missing values",
         "Record tanpa author atau venue tidak dapat masuk transaksi (author = transaksi, "
         "venue = item); judul kosong diisi string kosong karena tidak dipakai dalam mining",
         n0, len(df), missing=miss)

    # 4. author normalisation
    authors = df["authors"].str.split(AUTHOR_SEP, regex=False)
    df["authors"] = authors.map(
        lambda xs: tuple(dict.fromkeys(normalize_author(a) for a in xs if a.strip())))
    df = df[df["authors"].map(len) > 0]

    # 5. venue normalisation: strip volume markers, apply aliases, then merge
    #    spellings that differ only in letter case (most frequent spelling wins)
    df["venue_raw"] = df["booktitle"].map(normalize_text)
    base = df["venue_raw"].map(normalize_venue_base)
    fold = base.str.casefold()
    canon = (pd.DataFrame({"fold": fold, "base": base})
             .value_counts().reset_index()
             .drop_duplicates("fold").set_index("fold")["base"])
    df["venue"] = fold.map(canon)
    step("Normalisasi nama venue", "Satu konferensi yang terbit dalam beberapa volume "
         "(mis. 'ECCV (12)'), beberapa volume track utama (mis. 'NAACL (Long Papers)') "
         "atau berganti nama (NIPS -> NeurIPS, NAACL-HLT -> NAACL) harus menjadi satu item",
         len(df), len(df),
         venues_before=int(df["venue_raw"].nunique()), venues_after=int(df["venue"].nunique()))

    # 6. duplicates
    n0 = len(df)
    df = df.drop_duplicates("key")
    n_key = len(df)
    df["title_norm"] = df["title"].map(normalize_title)
    dup = df.duplicated(["title_norm", "year", "venue", "authors"])
    df = df[~dup]
    step("Hapus duplikat", "Key DBLP ganda, serta record dengan judul (ternormalisasi), "
         "tahun, venue dan daftar author yang sama, dihitung sekali",
         n0, len(df), duplicate_keys=n0 - n_key, duplicate_content=int(dup.sum()))

    df = df[["key", "title", "year", "venue", "venue_raw", "authors", "crossref"]]
    return df.reset_index(drop=True), log


def explode_authors(pubs: pd.DataFrame) -> pd.DataFrame:
    """One row per (publication, author) with categorical codes."""
    ex = pubs[["year", "venue", "authors"]].explode("authors", ignore_index=False)
    ex = ex.rename(columns={"authors": "author"})
    ex["pub_id"] = ex.index.astype("int32")
    ex["author"] = ex["author"].astype("category")
    ex["venue"] = ex["venue"].astype("category")
    return ex.reset_index(drop=True)


def _group_to_tuples(keys: np.ndarray, items: np.ndarray) -> list[tuple]:
    """keys sorted; returns one tuple of items per distinct key."""
    if len(keys) == 0:
        return []
    cut = np.flatnonzero(np.diff(keys)) + 1
    return [tuple(sorted(chunk.tolist())) for chunk in np.split(items, cut)]


def author_transactions(ex: pd.DataFrame, venue_codes: pd.Series) -> tuple[list, np.ndarray]:
    """Author-based: one transaction per author = set of venues (2015-2025)."""
    a = ex["author"].cat.codes.to_numpy()
    v = venue_codes.to_numpy()
    pairs = np.unique(np.stack([a, v], axis=1), axis=0)  # sorted, distinct
    tx = _group_to_tuples(pairs[:, 0], pairs[:, 1])
    return tx, np.unique(pairs[:, 0])


def author_year_transactions(ex: pd.DataFrame, venue_codes: pd.Series,
                             years: tuple[int, int] | None = None) -> tuple[list, np.ndarray]:
    """Author-year-based: one transaction per (author, year) = set of venues."""
    sel = ex if years is None else ex[ex["year"].between(*years)]
    a = sel["author"].cat.codes.to_numpy().astype(np.int64)
    y = sel["year"].to_numpy().astype(np.int64)
    v = venue_codes.loc[sel.index].to_numpy().astype(np.int64)
    key = a * 100 + (y - 2000)  # unique per (author, year)
    triples = np.unique(np.stack([key, v], axis=1), axis=0)
    tx = _group_to_tuples(triples[:, 0], triples[:, 1])
    return tx, np.unique(triples[:, 0])
