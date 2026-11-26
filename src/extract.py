"""Task 1 (data extraction): stream-parse the DBLP XML dump.

Reads data/raw/dblp.xml.gz (with dblp.dtd beside it, needed to resolve the
character entities such as &uuml;) record by record, so memory stays flat even
though the dump is several GB uncompressed.

Outputs
-------
data/interim/inproceedings_raw.parquet : every <inproceedings> record (all years),
    columns key, mdate, publtype, title, year, booktitle, crossref, authors
    (authors joined with ' | ', in the order DBLP lists them).
data/interim/record_type_counts.json : number of records of each DBLP type, plus
    inproceedings counts per year, for the data-understanding section.

Usage:  python src/extract.py
"""
from __future__ import annotations

import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "dblp.xml.gz"
OUT_DIR = ROOT / "data" / "interim"

RECORD_TYPES = {
    "article", "inproceedings", "proceedings", "book", "incollection",
    "phdthesis", "mastersthesis", "www", "data",
}
AUTHOR_SEP = " | "


def text_of(elem) -> str:
    """Full text of an element, including nested markup such as <i> or <sub>."""
    return "".join(elem.itertext()).strip()


def extract(raw_path: Path = RAW, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    type_counts: Counter = Counter()
    rows = []
    t0 = time.time()

    # Decompress with Python's gzip (some libxml2 builds, e.g. on Windows, lack
    # zlib). The DOCTYPE's relative "dblp.dtd" is resolved against the working
    # directory for a stream, so we parse from inside the raw-data folder.
    prev_cwd = os.getcwd()
    os.chdir(raw_path.parent)
    stream = gzip.open(raw_path.name, "rb")
    context = etree.iterparse(
        stream, events=("start", "end"), load_dtd=True,
        resolve_entities=True, huge_tree=True, recover=False,
    )
    root = None
    for event, elem in context:
        if event == "start":
            if root is None:
                root = elem
            continue
        if elem.getparent() is not root:
            continue  # a field inside a record; handled with its record
        tag = elem.tag
        if tag in RECORD_TYPES:
            type_counts[tag] += 1
        if tag == "inproceedings":
            authors, title, year, booktitle, crossref = [], None, None, None, None
            for child in elem:
                c = child.tag
                if c == "author":
                    authors.append(text_of(child))
                elif c == "title":
                    title = text_of(child)
                elif c == "year":
                    year = text_of(child)
                elif c == "booktitle":
                    booktitle = text_of(child)
                elif c == "crossref":
                    crossref = text_of(child)
            rows.append((
                elem.get("key"), elem.get("mdate"), elem.get("publtype"),
                title, year, booktitle, crossref,
                AUTHOR_SEP.join(authors) if authors else None,
            ))
        # free memory: clear this record and drop already-processed siblings
        elem.clear()
        while elem.getprevious() is not None:
            del root[0]
        n = sum(type_counts.values())
        if n % 1_000_000 == 0 and n:
            print(f"  {n:,} records parsed, {len(rows):,} inproceedings "
                  f"({time.time() - t0:,.0f}s)", flush=True)
    stream.close()
    os.chdir(prev_cwd)

    df = pd.DataFrame(rows, columns=["key", "mdate", "publtype", "title", "year",
                                     "booktitle", "crossref", "authors"])
    df.to_parquet(out_dir / "inproceedings_raw.parquet", index=False)

    year_num = pd.to_numeric(df["year"], errors="coerce")
    summary = {
        "source_file": RAW.name,
        "source_file_bytes": RAW.stat().st_size,
        "source_file_modified": time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(RAW.stat().st_mtime)),
        "parse_seconds": round(time.time() - t0, 1),
        "record_type_counts": dict(type_counts.most_common()),
        "total_records": sum(type_counts.values()),
        "inproceedings_per_year": {
            str(int(k)): int(v)
            for k, v in year_num.value_counts().sort_index().items()
        },
    }
    with open(out_dir / "record_type_counts.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "inproceedings_per_year"}, indent=2))
    return df


if __name__ == "__main__":
    extract()
