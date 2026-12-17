#!/usr/bin/env python3
"""
The Gurbani line on the screen of a recording: which line, of which shabad, when.

  40_frame_match.py recording.mp4                    every second of the video; one row per line shown
  40_frame_match.py recording.mp4 --every 0.5        twice a second
  40_frame_match.py shots/                           every image in a folder, in name order (a sequence)
  40_frame_match.py a.png b.jpg --format json        single screenshots

A video gives one row per run of the same line (start, end, frames); an image
gives one row. Each row carries the corpus line_id, shabad_id, ang, its text
and the match score, and the OCR reading it was found from. `shabads` is how
many shabads hold that exact text: 1 places the line; more (a heading, the
invocation) is placed only inside the shabad already on screen, and is
otherwise reported by its text alone, with the ids left empty. The line is found
in CORPUS_DB (or --corpus), never taken from the OCR (lib/frame_match.py says
how). `--all` adds a row for every frame or image on which no line was found,
with what the OCR read, to see why.

Needs Tesseract with the `pan` model, OpenCV for video (requirements-ocr.txt),
and a corpus database (README, "Scripture").
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.paths import CORPUS_DB                                         # noqa: E402
from lib import frame_match as fm                                       # noqa: E402

COLUMNS = ["source", "start", "end", "frames", "line_id", "shabad_id", "ang", "score", "method", "shabads", "text", "ocr"]


def inputs(paths: list[str]) -> list[tuple[str, str]]:
    """(kind, path) for each file given, a folder's images in name order."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                q = os.path.join(p, name)
                if fm.kind_of(q) == "image":
                    out.append(("image", q))
        elif not os.path.exists(p):
            raise SystemExit("no such file: %s" % p)
        elif fm.kind_of(p) is None:
            raise SystemExit("not an image or a video: %s" % p)
        else:
            out.append((fm.kind_of(p), p))
    return out


def fmt_t(t) -> str:
    if t is None:
        return ""
    m, s = divmod(float(t), 60)
    h, m = divmod(int(m), 60)
    return "%d:%02d:%04.1f" % (h, m, s)


def row(source: str, m: dict | None, texts: list[str], start=None, end=None, frames=1) -> dict:
    r = {"source": source, "start": fmt_t(start), "end": fmt_t(end), "frames": frames}
    if m is None:
        r.update({"line_id": "", "shabad_id": "", "ang": "", "score": "", "method": "", "shabads": "", "text": "",
                  "ocr": " | ".join(texts)})
    else:
        r.update({k: m[k] for k in ("line_id", "shabad_id", "ang", "score", "method", "text")})
        r["shabads"] = m.get("shabads", 1)
        r["ocr"] = m.get("ocr", "")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="videos, images, or folders of images")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between the video frames read (default 1)")
    ap.add_argument("--band", type=float, default=fm.BAND,
                    help="bottom fraction of the frame that holds the line (default %.2f)" % fm.BAND)
    ap.add_argument("--corpus", default=CORPUS_DB, help="database with lines(line_id, shabad_id, ang, gurmukhi_uni)")
    ap.add_argument("--tess-lang", default="pan",
                    help="Tesseract model (default pan; pan+eng turns Gurmukhi letters Latin)")
    ap.add_argument("--format", choices=["csv", "json"], default="csv")
    ap.add_argument("--out", help="write here instead of stdout")
    ap.add_argument("--all", action="store_true", help="also a row for every frame or image with no line found")
    args = ap.parse_args()
    if not 0.05 <= args.band <= 1.0:
        raise SystemExit("--band is a fraction of the frame height, 0.05 to 1")
    if args.every <= 0:
        raise SystemExit("--every must be above 0")

    files = inputs(args.paths)
    if not files:
        raise SystemExit("no images or videos in: %s" % " ".join(args.paths))
    if not os.path.exists(args.corpus):
        raise SystemExit("no corpus database at %s: set CORPUS_DB or --corpus (README, \"Scripture\")" % args.corpus)
    from lib.ocr_engines import TesseractEngine
    from lib.ocr_match import CorpusIndex
    with sqlite3.connect(args.corpus) as con:
        index = CorpusIndex.from_sqlite(con)
    engine = TesseractEngine(tess_lang=args.tess_lang)
    matcher = fm.FrameMatcher(index, fm.tesseract_reader(engine, args.band), args.band)

    rows, read, found = [], 0, 0
    t0 = time.time()
    for kind, path in files:
        name = os.path.basename(path)
        if kind == "image":
            from PIL import Image
            with Image.open(path) as im:
                m, texts = matcher.frame(im.convert("RGB"))
            read += 1
            found += m is not None
            if m is not None or args.all:
                rows.append(row(name, m, texts))
            continue
        hits = []
        for t, frame in fm.video_frames(path, args.every):
            m, texts = matcher.frame(frame)
            hits.append((t, m, texts))
            read += 1
            found += m is not None
            if m is None and args.all:
                rows.append(row(name, None, texts, t, t))
        for s in fm.segments(hits):
            rows.append(row(name, s, [], s["start"], s["end"], s["frames"]))
        if args.all:
            rows.sort(key=lambda r: (r["source"], r["start"]))

    out = open(args.out, "w", encoding="utf-8", newline="") if args.out else sys.stdout
    try:
        if args.format == "json":
            json.dump(rows, out, ensure_ascii=False, indent=1)
            out.write("\n")
        else:
            w = csv.DictWriter(out, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    finally:
        if args.out:
            out.close()
    shabads = sorted({r["shabad_id"] for r in rows if r["shabad_id"] not in ("", None)})
    print("%d frames read (%d by OCR), a line found on %d; %d rows; shabads %s; %.1fs"
          % (read, matcher.ocr_calls, found, len(rows), ",".join(map(str, shabads)) or "none", time.time() - t0),
          file=sys.stderr)
    return 0 if found else 2


if __name__ == "__main__":
    sys.exit(main())
