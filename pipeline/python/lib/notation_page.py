"""
One notation page -> its music as an English table.

The book route (27 -> 20/21/22 -> 29_notation_parse.py) needs a manifest, a
rendered book, three OCR passes, the merge and the corpus before a single
grid is read. This module takes one page image and gives back what the
grid reader (lib/notation_grid) and the renderer (lib/notation_render)
already know how to produce, column by column: the swaras in the Latin
convention (S R G M P D N, komal lowercase, tivra m, taar S', mandra S,),
the sung syllables romanised by rule, the taal's markers, the matras.
Nothing is translated: a notation is transliterated, token for token.

  read_page(img, row_engine=..., page_engines=[...], style=...)   the record and what was found
  table_rows(record)                                              the record as rows of columns
  write_markdown / write_csv / write_html / write_json            the table in four forms
  debug_overlay(img, result)                                      the page with what was found drawn on it

The page is read the way the book route reads it, in miniature: Tesseract
at psm 3 and psm 4 (the second keeps the sparse grid rows the first drops),
the second pass's lines adopted where the first read nothing, zones so a
running header or a page number is not a heading, then
notation_layout.page_layout for the regions and the span the parser
reads, then notation_grid.read_region on every grid. Without the merge the
lines carry no corpus match, so the shabad block is weaker; the grids, the
heading and the section labels, which are all the table needs, do not
depend on it. A bare grid crop (whole=True, or a page on which no grid
region was found) is read as one grid: the ink's extent is the region.

The reader is not changed here. What it leaves unread stays "?" in the
table and red on the overlay: a cell nothing could read is a fact about
the page, never a silent Sa.
"""
from __future__ import annotations
import csv
import html as _html
import json
import os
import tempfile

from lib.notation import DEFAULT_STYLE, fill_defaults
from lib.notation_grid import read_region
from lib.notation_layout import _items, _span_from_items, classify_line, page_layout
from lib.notation_render import NOTATION_CSS, cells, format_line, html as render_html, roman_of
from lib.notation_vocab import LAYA, RAAGS, SECTIONS, TAALS, indel_ratio, section_label, taal_info
from lib.ocr_engines import number
from lib.ocr_grid import binarise
from lib.ocr_zones import classify_zones

VIBHAG_SEP = "\u2502"            # the bar between vibhags in the Markdown table: a box line, not Markdown's own pipe
OVERLAP = 0.5                    # a psm-4 line is adopted when no psm-3 line covers this much of it
GRID_OVERLAP = 0.1               # two grid regions sharing more than this of the shorter one's height overlap
MIN_GRID_H = 24                  # px: what is left of a clipped grid must be at least a row
NOISE_BEATS = 2                  # a row of this many cells or fewer, none read, is dropped as noise (flagged)
LABEL_MATCH = 0.65               # a row's text this close to a section label's spelling is the label (ਔਤਰਾ for ਅੰਤਰਾ)
LABEL_CELLS = 3                  # a label row has this many cells at most
MAX_SPLITS = 12                  # grids cut at labels found inside them, at most, per page
HEADER_WORDS = 6                 # 22_ocr_merge.py: a header-band line of this many words, or with a verse mark, is body
VERSE_MARK = "\u0965"            # ॥
LABEL_TRIM = "\u201c\u201d\"'*\u2022\u00b7()[] \t"      # what a book sets round a section label ("*ਸਥਾਈ*", “ਅੰਤਰਾ”)


# ---- the page ----------------------------------------------------------------

def _overlap(a: list, b: list) -> float:
    """The share of b's box that a covers."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / float(area)


def adopt_orphans(first: list[dict], second: list[dict], keep=None) -> list[dict]:
    """
    The first pass's lines, and those of the second that no first-pass line
    covers (and that `keep`, when given, says yes to): the merge's orphan
    adoption without its vote.
    """
    out = [dict(ln) for ln in first]
    for ln in second:
        if not any(_overlap(f["bbox"], ln["bbox"]) >= OVERLAP for f in first) and (keep is None or keep(ln)):
            out.append(dict(ln))
    return out


def strip_label(ln: dict) -> dict:
    """"*ਸਥਾਈ*", “ਅੰਤਰਾ”: the label without the book's ornament round it, so the classifier knows it."""
    t = ln.get("text") or ""
    bare = t.strip(LABEL_TRIM)
    if bare != t.strip() and section_label(bare):
        ln["text"] = bare
    return ln


def _names_something(ln: dict) -> bool:
    """A sparse-pass line worth keeping: a heading, a section label, a reference -- never a fragment of a grid."""
    return classify_line(ln) in ("heading", "section", "ref")


def page_lines(img, page_engines: list, page_w: int, page_h: int) -> list[dict]:
    """
    The page's OCR lines, zoned and numbered, from every page engine in
    turn (the first is the reading, the rest fill its gaps). Each engine
    reads a temporary PNG, as the book route's engines do.
    """
    import cv2
    if not page_engines:
        return []
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)
        lines: list[dict] = []
        for k, engine in enumerate(page_engines):
            got = [strip_label(ln) for ln in engine.recognise(path, "pa")]
            # the first pass is the reading; the second (psm 4) fills what it dropped; a sparse pass (psm 11) finds a
            # lone heading or label the block passes skipped, and nothing else -- its grid fragments are noise
            sparse = getattr(engine, "psm", 3) >= 11
            lines = got if k == 0 else adopt_orphans(lines, got, keep=_names_something if sparse else None)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    lines = classify_zones(lines, page_w, page_h)
    for ln in lines:
        t = ln.get("text") or ""
        if ln["zone"] == "header" and (VERSE_MARK in t or len(t.split()) >= HEADER_WORDS):
            ln["zone"] = "body"               # the shabad's first line, or a heading, may sit in the header band
    return number(lines)


def ink_extent(ink, pad: int = 8) -> list[int] | None:
    """[x0, y0, x1, y1] around every inked pixel, or None for a blank image."""
    import numpy as np
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return None
    h, w = ink.shape[:2]
    return [max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)]


def merge_overlapping(grids: list[tuple]) -> list[tuple]:
    """
    Grid regions that overlap on the page (a fragment of a row read as a
    grid of its own, each grown to the ink it touches) would read every row
    between them twice. Two of one section are one grid, their union; the
    later one of another section begins where the earlier ends.
    """
    out: list[tuple] = []
    for sec, bbox, taal in grids:
        bbox = list(bbox)
        for i, (osec, obox, otaal) in enumerate(out):
            iy = min(bbox[3], obox[3]) - max(bbox[1], obox[1])
            ix = min(bbox[2], obox[2]) - max(bbox[0], obox[0])
            if iy <= GRID_OVERLAP * min(bbox[3] - bbox[1], obox[3] - obox[1]) or ix <= 0:
                continue
            if sec is osec:
                out[i] = (osec, [min(bbox[0], obox[0]), min(bbox[1], obox[1]), max(bbox[2], obox[2]), max(bbox[3], obox[3])], otaal)
                bbox = None
                break
            bbox[1] = max(bbox[1], obox[3])
            if bbox[3] - bbox[1] < MIN_GRID_H:
                bbox = None
                break
        if bbox is not None:
            out.append((sec, bbox, taal))
    return out


def _is_noise(line: dict) -> bool:
    """A row of one or two cells, none read: a label or a footer the layout took for a grid row, not music."""
    beats = line.get("beats") or []
    return 0 < len(beats) <= NOISE_BEATS and all(b.get("notes", 0) is None and not b.get("ext") and not b.get("rest") for b in beats)


def label_row(row: dict) -> tuple[str, int | None] | None:
    """
    (kind, n) when a grid row the reader saw is a section label the page OCR
    missed ("*ਅੰਤਰਾ*" set between the grids, read into the grid's rows): a
    row of a few cells whose text, bare of ornament, is a label's spelling
    or within LABEL_MATCH of one.
    """
    if row.get("cells", 0) > LABEL_CELLS or row.get("role") in ("marker", "matra", "empty"):
        return None
    bare = (row.get("text") or "").strip(LABEL_TRIM + "-—–:")
    if not bare or len(bare) > 14:
        return None
    got = section_label(bare)
    if got:
        return got
    for kind, spellings in SECTIONS.items():
        for sp in spellings:
            if len(bare) >= 4 and indel_ratio(bare.replace(" ", ""), sp.replace(" ", "")) >= LABEL_MATCH:
                return kind, None
    return None


def split_at_label(got: dict, bbox: list[int]) -> tuple[tuple[str, int | None], list[int] | None, list[int] | None] | None:
    """
    The first label row inside a grid's reading -> ((kind, n), the box above
    it or None, the box below it or None); None when no row is a label.
    """
    for row in got.get("rows") or []:
        lab = label_row(row)
        if not lab:
            continue
        above = [bbox[0], bbox[1], bbox[2], int(row["y0"]) - 1]
        below = [bbox[0], int(row["y1"]) + 1, bbox[2], bbox[3]]
        return (lab, above if above[3] - above[1] >= MIN_GRID_H else None, below if below[3] - below[1] >= MIN_GRID_H else None)
    return None


def _heading_of(span: dict | None, taal_key: str | None) -> dict | None:
    """The record's heading from the span's, with a taal given on the command line taking precedence."""
    heading = None
    if span and span.get("heading"):
        h = span["heading"].get("parsed") or {}
        heading = {"raw": span["heading"].get("text") or "", "number": h.get("number"),
                   "raag": h.get("raag"), "taal": h.get("taal"), "reet_of": h.get("reet_of")}
    if taal_key:
        info = taal_info(taal_key)
        if info is None:
            raise ValueError("unknown taal key %r" % taal_key)
        if heading is None:
            heading = {"raw": "", "number": None, "raag": None, "taal": None, "reet_of": None}
        laya = (heading.get("taal") or {}).get("laya")
        heading["taal"] = {"printed": (heading.get("taal") or {}).get("printed"), "key": taal_key,
                           "matras": info.get("matras"), "laya": laya, "confidence": 1.0}
    return heading


def read_page(img, *, row_engine=None, page_engines: list | None = None, style: dict | None = None,
              taal_key: str | None = None, page: int = 1, whole: bool = False, deskew: bool = False) -> dict:
    """
    One page image (grayscale numpy array) -> {"record", "layout", "span",
    "regions", "grids", "lines", "image", "ink"}: the record the renderer
    reads (heading, sections of lines of beats, quality, flags), the layout
    and span the parser would have read, and every grid's reading with its
    debug columns, bars and rows. `row_engine` reads the cells (None leaves
    every cell unread, which the tests use); `page_engines` read the page
    for the layout; `whole` skips the layout and reads the image as one grid;
    `deskew` straightens a raw scan first (a page the book route rendered is
    already straight, and a second pass moves its lines).
    """
    import cv2
    style = dict(DEFAULT_STYLE, **(style or {}))
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if deskew:
        from lib.ocr_pages import process
        img, _ = process(img, do_crop=False, do_deskew=True, do_bleed=False)
    page_h, page_w = img.shape[:2]
    ink = binarise(img)
    flags: list[str] = []
    layout = None
    span = None
    lines: list[dict] = []
    grids: list[tuple[dict, list[int], str | None]] = []      # (section, bbox, section taal key)
    if not whole:
        lines = page_lines(img, page_engines or [], page_w, page_h)
        layout = page_layout(lines, page_w, page_h, style, page, ink=ink)
        layout["page_w"], layout["page_h"] = page_w, page_h
        items = [it for it in _items([layout], style, prose_breaks=False) if it["role"] != "break"]
        for it in items:
            # one page has no running header to tell from a heading: "ਰਾਗ :--ਪਹਾੜੀ" alone at the top of the frame names
            # the page's raag (the page cut of 29_notation_parse.py reads it so for Sangeet Sagar), so a raag at the top is
            # the heading unless another heading below it names one
            if it["role"] == "runhead" and ((it["region"].get("parsed") or {}).get("raag")) \
                    and not any(j["role"] == "heading" and ((j["region"].get("parsed") or {}).get("raag")) for j in items):
                it["role"] = "heading"
        if items:
            span = _span_from_items({"items": items})
            for sec in span["sections"]:
                sec_taal = ((sec.get("taal") or {}).get("key"))
                for p, r in sec["grids"]:
                    bbox = list(r["bbox"])
                    # a marker row printed against the grid's top edge is read with the grid, whole (29_notation_parse.py)
                    for mp, mr in sec["markers"]:
                        if mp == p and mr["bbox"][3] >= bbox[1] - 40 and mr["bbox"][1] <= bbox[1]:
                            bbox = [min(bbox[0], mr["bbox"][0]), min(bbox[1], mr["bbox"][1]), max(bbox[2], mr["bbox"][2]), bbox[3]]
                    grids.append((sec, bbox, sec_taal))
    grids = merge_overlapping(grids)
    if not grids:
        extent = ink_extent(ink)
        if extent is not None:
            flags.append("whole-image")
            grids = [({"kind": "sthai", "n": 1, "label": None, "taal": None, "assumed": True}, extent, None)]
    heading = _heading_of(span, taal_key)
    top_taal = ((heading or {}).get("taal") or {}).get("key")

    sections_out: list[dict] = []
    readings: list[dict] = []
    quality = {"cells": 0, "unknown": 0, "conf_sum": 0.0, "conf_n": 0, "marks": {}}
    counts_by_kind: dict[str, int] = {}
    body_h = (layout or {}).get("body_h")
    queue = list(grids)
    splits = 0
    while queue:
        sec, bbox, sec_taal = queue.pop(0)
        got = read_region(ink, img, bbox, style, sec_taal or top_taal, row_engine, page,
                          body_h=body_h, script=style.get("script", "gurmukhi"))
        got["region"] = bbox
        # a section label the page OCR missed stands inside the grid's rows ("*ਅੰਤਰਾ*" between the grids): what is above
        # it is this section's, what is below is the labelled section's, each read on its own so the swar/bol
        # alternation starts afresh under the label
        cut = split_at_label(got, bbox) if splits < MAX_SPLITS else None
        if cut:
            (kind, n), above, below = cut
            splits += 1
            if below:
                queue.insert(0, ({"kind": kind, "n": n, "label": None, "taal": None}, below, None))
            if above:
                queue.insert(0, (sec, above, sec_taal))
            elif not below:
                readings.append(got)
            if "label-in-grid" not in flags:
                flags.append("label-in-grid")
            continue
        readings.append(got)
        for f in got["flags"]:
            if f not in flags:
                flags.append(f)
        q = got["quality"]
        quality["cells"] += q["cells"]
        quality["unknown"] += q["unknown"]
        if q["cells"]:
            quality["conf_sum"] += q["conf_mean"] * q["cells"]
            quality["conf_n"] += q["cells"]
        for k, v in q["marks"].items():
            quality["marks"][k] = quality["marks"].get(k, 0) + v
        if got.get("taal_inferred") and not sec_taal and not top_taal:
            # the marker row named the taal the heading did not: every grid after this one is read against it
            if heading is None:
                heading = {"raw": "", "number": None, "raag": None, "taal": None, "reet_of": None}
            heading["taal"] = {"printed": None, "key": got["taal_inferred"], "confidence": 0.5,
                               "matras": (taal_info(got["taal_inferred"]) or {}).get("matras"), "laya": None}
            top_taal = got["taal_inferred"]
        noise = [ln for ln in got["lines"] if _is_noise(ln)]
        if noise:
            got["noise_rows"] = len(noise)
            quality["unknown"] -= sum(len(ln["beats"]) for ln in noise)
            quality["cells"] -= sum(len(ln["beats"]) for ln in noise)
            if "noise-rows" not in flags:
                flags.append("noise-rows")
            got["lines"] = [ln for ln in got["lines"] if not _is_noise(ln)]
        if not got["lines"]:
            continue
        skind = sec.get("kind") or "other"
        if sections_out and sections_out[-1].get("_sec") is sec:
            sections_out[-1]["lines"].extend(got["lines"])
            continue
        counts_by_kind[skind] = counts_by_kind.get(skind, 0) + 1
        used = [s["n"] for s in sections_out if s["kind"] == skind and s.get("n") is not None]
        out_sec = {"kind": skind, "n": sec.get("n") or max([counts_by_kind[skind]] + [u + 1 for u in used]),
                   "lines": got["lines"], "_sec": sec}
        label = sec.get("label")
        if isinstance(label, dict) and label.get("text"):
            out_sec["label"] = label["text"]
        if sec_taal:
            out_sec["taal"] = sec_taal
        sections_out.append(out_sec)
    for s in sections_out:
        s.pop("_sec", None)
    if not sections_out:
        flags.append("partial-grid")
    shabad_printed = [r.get("text") or "" for _, r in (span or {}).get("shabad", [])] if span else []
    record = fill_defaults({
        "schema_version": 1, "page": page, "kind": "notation" if sections_out else "partial",
        "script": style.get("script", "gurmukhi"),
        "heading": heading, "shabad": {"printed": shabad_printed, "shabad_id": None},
        "sections": sections_out,
        "quality": {"cells": quality["cells"], "unknown": quality["unknown"],
                    "conf_mean": round(quality["conf_sum"] / quality["conf_n"], 3) if quality["conf_n"] else 0.0,
                    "marks": quality["marks"]},
        "flags": flags, "verified": False,
    })
    regions = [{"role": r["role"], "bbox": r["bbox"], "text": r.get("text") or ""} for r in (layout or {}).get("regions", [])]
    return {"record": record, "layout": layout, "span": span, "regions": regions, "grids": readings,
            "lines": lines, "image": img, "ink": ink}


# ---- the table -----------------------------------------------------------------

def section_title(kind: str | None, n: int | None, label: str | None = None) -> str:
    """'Sthai 1', 'Antara 2' -- the section's kind in English, with its number; the printed label never (it is Gurmukhi)."""
    name = (kind or "section").capitalize()
    return "%s %d" % (name, n) if n else name


def header_facts(record: dict) -> list[tuple[str, str]]:
    """[("Raag", "Pahadi"), ("Taal", "Keharwa (8 matras)"), ("Laya", "drut"), ("Shabad", "...")] -- what the page says, in English."""
    out: list[tuple[str, str]] = []
    h = record.get("heading") or {}
    if h.get("number") is not None:
        out.append(("Number", str(h["number"])))
    raag = h.get("raag") or {}
    if raag.get("key"):
        name = (RAAGS.get(raag["key"]) or {}).get("en") or raag["key"]
        out.append(("Raag", name))
    elif raag.get("printed"):
        out.append(("Raag", roman_of(raag["printed"]) + " (unknown to the vocabulary)"))
    taal = h.get("taal") or {}
    if taal.get("key"):
        info = TAALS.get(taal["key"]) or {}
        name = info.get("en") or taal["key"]
        if info.get("matras"):
            name += " (%d matras, vibhag %s)" % (info["matras"], "+".join(str(v) for v in info.get("vibhag") or []))
        out.append(("Taal", name))
    elif taal.get("printed"):
        out.append(("Taal", roman_of(taal["printed"]) + " (unknown to the vocabulary)"))
    if taal.get("laya"):
        names = next((l["en"] for l in LAYA if l["key"] == taal["laya"]), None)
        out.append(("Laya", names[0] if names else taal["laya"]))
    printed = (record.get("shabad") or {}).get("printed") or []
    if printed:
        out.append(("Shabad", " / ".join(" ".join(roman_of(w) for w in t.split()) for t in printed if t.strip())))
    return out


def table_rows(record: dict) -> list[dict]:
    """
    The renderer's cells, one entry per printed line:
    {"section", "kind", "avartan", "matra_from", "continues", "columns": [
        {"m", "mark", "vibhag", "swar", "bol", "swar_pa", "bol_pa", "unknown", "raw", "conf"}]}
    """
    out = []
    for row in cells(record):
        beats = row["beats"]
        columns = []
        for i in range(len(beats)):
            columns.append({"m": row["matras"][i], "mark": row["marks"][i], "vibhag": bool(row["vibhag"][i]),
                            "swar": row["swar_en"][i], "bol": row["bol_en"][i],
                            "swar_pa": row["swar_pa"][i], "bol_pa": row["bol_pa"][i],
                            "unknown": bool(row["unknown"][i]), "raw": beats[i].get("raw"), "conf": beats[i].get("c")})
        out.append({"section": section_title(row["section"], row["n"], row["label"]), "kind": row["kind"],
                    "avartan": row["avartan"], "matra_from": row["matra_from"], "continues": row["continues"],
                    "has_bol": row["has_bol"], "columns": columns})
    return out


def _md_cell(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def write_markdown(result: dict, fh, gurmukhi: bool = False) -> None:
    """
    The header facts, then one table per printed line: matras, markers,
    swaras, syllables (and the Gurmukhi rows when asked). A vibhag's first
    column is preceded by a bar column so the eye finds the sam and the
    khali as it does on the page.
    """
    record = result["record"]
    for k, v in header_facts(record):
        fh.write("**%s:** %s  \n" % (k, _md_cell(v)))
    q = record.get("quality") or {}
    fh.write("**Cells:** %d read, %d unread%s  \n" % (q.get("cells", 0) - q.get("unknown", 0), q.get("unknown", 0),
                                                     ("; flags: " + ", ".join(record.get("flags") or [])) if record.get("flags") else ""))
    fh.write("\n")
    last = None
    for row in table_rows(record):
        if row["section"] != last:
            fh.write("## %s\n\n" % row["section"])
            last = row["section"]
        cols = row["columns"]
        heads, marks, swar, bol, swar_pa, bol_pa = [], [], [], [], [], []
        for i, c in enumerate(cols):
            if c["vibhag"] and i > 0:
                for lst in (heads, marks, swar, bol, swar_pa, bol_pa):
                    lst.append(VIBHAG_SEP)
            heads.append("" if c["m"] is None else str(c["m"]))
            marks.append(c["mark"] or "")
            swar.append(c["swar"])
            bol.append(c["bol"])
            swar_pa.append(c["swar_pa"])
            bol_pa.append(c["bol_pa"])
        title = "free" if row["kind"] == "free" else "avartan %d" % row["avartan"]
        if row["matra_from"] != 1:
            title += " from matra %d" % row["matra_from"]
        fh.write("| %s | %s |\n" % (_md_cell(title), " | ".join(_md_cell(h) or " " for h in heads)))
        fh.write("|---|%s|\n" % "|".join(":-:" for _ in heads))
        if any(marks):
            fh.write("| mark | %s |\n" % " | ".join(_md_cell(m) or " " for m in marks))
        fh.write("| swar | %s |\n" % " | ".join(_md_cell(s) or " " for s in swar))
        if row["has_bol"]:
            fh.write("| bol | %s |\n" % " | ".join(_md_cell(b) or " " for b in bol))
        if gurmukhi:
            fh.write("| ਸਰਗਮ | %s |\n" % " | ".join(_md_cell(s) or " " for s in swar_pa))
            if row["has_bol"]:
                fh.write("| ਬੋਲ | %s |\n" % " | ".join(_md_cell(b) or " " for b in bol_pa))
        fh.write("\n")


CSV_COLUMNS = ("section", "line", "avartan", "matra", "mark", "vibhag", "swar", "bol", "swar_gurmukhi", "bol_gurmukhi",
               "unread", "raw", "conf")


def write_csv(result: dict, fh) -> None:
    """Long form: one row per beat, the columns of CSV_COLUMNS."""
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for k, row in enumerate(table_rows(result["record"]), start=1):
        for c in row["columns"]:
            w.writerow([row["section"], k, row["avartan"] if row["kind"] != "free" else "",
                        "" if c["m"] is None else c["m"], c["mark"] or "", 1 if c["vibhag"] else 0,
                        c["swar"], c["bol"], c["swar_pa"], c["bol_pa"], 1 if c["unknown"] else 0,
                        c["raw"] or "", "" if c["conf"] is None else c["conf"]])


def write_html(result: dict, fh) -> None:
    """The renderer's own table (lib/notation_render.html) under the header facts, as one page."""
    record = result["record"]
    e = _html.escape
    fh.write("<!doctype html><meta charset=\"utf-8\"><title>notation</title><style>%s\nbody{font-family:sans-serif;margin:1.5em}"
             "dl{display:grid;grid-template-columns:max-content auto;gap:.2em 1em}dt{font-weight:600}</style>\n" % NOTATION_CSS)
    fh.write("<dl>" + "".join("<dt>%s</dt><dd>%s</dd>" % (e(k), e(v)) for k, v in header_facts(record)) + "</dl>\n")
    fh.write(render_html(record, "english") + "\n")


def write_json(result: dict, fh) -> None:
    """The record, the table, the regions and the readings' debug columns -- everything but the images."""
    grids = [{k: v for k, v in g.items() if k in ("region", "bbox", "flags", "quality", "taal_inferred", "columns_dbg", "bars_dbg", "rows", "marker_rows")}
             for g in result.get("grids", [])]
    json.dump({"record": result["record"], "table": table_rows(result["record"]), "header": header_facts(result["record"]),
               "regions": result.get("regions", []), "grids": grids}, fh, ensure_ascii=False, indent=1)
    fh.write("\n")


def text_lines(result: dict) -> list[str]:
    """One Latin line per printed row, the renderer's text form -- what 32_build_notations_db.py stores as sargam_en."""
    out = []
    for row in cells(result["record"]):
        out.append(format_line(row, "english"))
        if row["has_bol"]:
            out.append("  " + " ".join(b if b else "." for b in row["bol_en"]))
    return out


# ---- the overlay -------------------------------------------------------------

ROLE_COLOURS = {"heading": (200, 120, 0), "section": (160, 0, 160), "shabad": (0, 140, 0), "ref": (0, 140, 140),
                "marker": (0, 90, 200), "grid": (220, 0, 0), "note": (120, 120, 120), "text": (170, 170, 170)}
ROW_COLOURS = {"swar": (220, 0, 0), "bol": (0, 140, 0), "marker": (0, 90, 200), "matra": (0, 140, 140), "kan": (200, 120, 0),
               "text": (170, 170, 170), "empty": (200, 200, 200)}


def _bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


def debug_overlay(img, result: dict):
    """
    The page in colour with what was found drawn on it: the layout's regions
    by role, each grid's bars and column centres, its row bands by role, and
    every line's Latin reading written at its left edge -- in red where a
    beat was unread. Returns a BGR image of the page's size.
    """
    import cv2
    import numpy as np
    base = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    for r in result.get("regions", []):
        x0, y0, x1, y1 = [int(v) for v in r["bbox"]]
        col = _bgr(ROLE_COLOURS.get(r["role"], (120, 120, 120)))
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 1)
        cv2.putText(out, r["role"], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    for g in result.get("grids", []):
        x0, y0, x1, y1 = [int(v) for v in g.get("region") or g["bbox"]]
        cv2.rectangle(out, (x0, y0), (x1, y1), _bgr((220, 0, 0)), 2)
        for x in g.get("bars_dbg") or []:
            cv2.line(out, (int(x), y0), (int(x), y1), _bgr((0, 0, 0)), 2)
        for seg in g.get("columns_dbg") or []:
            for cx in seg:
                cv2.line(out, (int(cx), y0), (int(cx), y1), _bgr((0, 160, 220)), 1)
        for row in g.get("rows") or []:
            col = _bgr(ROW_COLOURS.get(row.get("role") or "empty", (120, 120, 120)))
            cv2.rectangle(out, (x0 + 2, int(row["y0"])), (x1 - 2, int(row["y1"])), col, 1)
            cv2.putText(out, str(row.get("role") or "?"), (max(0, x0 - 46), int(row["y1"])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    rows = cells(result["record"]) if result.get("record") else []
    lines = [ln for sec in (result["record"].get("sections") or []) for ln in sec.get("lines") or []] if result.get("record") else []
    for row, line in zip(rows, lines):
        bx0, by0 = int(line["bbox"][0]), int(line["bbox"][1])
        text = format_line(row, "english")
        colour = _bgr((200, 0, 0)) if any(row["unknown"]) else _bgr((0, 110, 0))
        cv2.putText(out, text[:120], (bx0, max(12, by0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out
