"""
One notation page -> an English table of its music.

  39_notation_read.py page.png                                   # a Markdown table on stdout
  39_notation_read.py page.png --taal teentaal --format csv --out page.csv
  39_notation_read.py book.pdf --page 83 --format html --out p83.html
  39_notation_read.py grid-crop.png --whole --taal keharwa       # a bare grid crop: the image is the grid
  39_notation_read.py page.png --debug out/                      # out/page.overlay.png, .layout.json, .md

Reads a page image (PNG, JPG, TIFF) or one page of a PDF with the grid
reader the book route uses (lib/notation_grid, through lib/notation_page),
and writes what it read as a table: the swaras in the Latin convention
(S R G M P D N; komal lowercase; tivra m; taar S'; mandra S,; a held beat
-; a rest *; an unread cell ?), the sung syllables romanised by rule, the
taal's markers (x 2 0 3) and the matras. Nothing is translated; a notation
is transliterated, token for token, column by column.

The heading names the taal when the OCR reads it; --taal supplies or
overrides it (a crop has no heading), and without one the rows are free
(no matras, no markers). --style sets what a manifest's `style` would for
the book (swar_row=below, marker_row=above, table=ruled ...). --deskew
straightens a raw scan first; a PDF page is always deskewed, as the book
route renders it.

Needs Tesseract with `pan` (and `script/Gurmukhi` for the second reading of
the swar rows) under TESSDATA_PREFIX. Exit 2 when no grid was read.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.notation import merge_style
from lib.notation_page import debug_overlay, read_page, write_csv, write_html, write_json, write_markdown
from lib.notation_vocab import TAALS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE_PSMS = (3, 4, 11)          # the block reading, the one that keeps sparse grid rows, the sparse one that finds a lone heading
FORMATS = ("md", "csv", "html", "json")


def row_engine():
    """The cell reader of 29_notation_parse.py (Tesseract pan psm 7, script/Gurmukhi as the second reading)."""
    spec = importlib.util.spec_from_file_location("parse29", os.path.join(HERE, "29_notation_parse.py"))
    p29 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p29)
    return p29.make_engine()


def page_engines():
    from lib.ocr_engines import TesseractEngine
    return [TesseractEngine(psm=psm, tess_lang="pan") for psm in PAGE_PSMS]


def load_image(path: str, page: int, dpi: int, deskew: bool):
    """A grayscale page: the image file as it is, or one page of a PDF rendered and straightened as the book route does."""
    import cv2
    if path.lower().endswith(".pdf"):
        import pymupdf
        from lib.ocr_pages import process, render
        doc = pymupdf.open(path)
        if not 1 <= page <= len(doc):
            raise SystemExit("%s has %d pages; --page %d is not one of them" % (path, len(doc), page))
        img = render(doc[page - 1], dpi)
        doc.close()
        img, _ = process(img, do_crop=True, do_deskew=True, do_bleed=False)
        return img, False
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("cannot read %s" % path)
    return img, deskew


def parse_style(pairs: list[str]) -> dict:
    style = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit("--style takes key=value, not %r" % pair)
        k, v = pair.split("=", 1)
        style[k.strip()] = {"true": True, "false": False, "none": None}.get(v.strip().lower(), v.strip())
    try:
        return merge_style(style)
    except ValueError as e:
        raise SystemExit("--style: %s" % e)


def main() -> int:
    ap = argparse.ArgumentParser(description="One notation page -> an English table of its music.")
    ap.add_argument("image", help="a page image (png, jpg, tif) or a PDF")
    ap.add_argument("--page", type=int, default=1, help="the page of a PDF, 1-based (default 1)")
    ap.add_argument("--dpi", type=int, default=300, help="render a PDF page at this resolution (default 300)")
    ap.add_argument("--taal", help="the taal's key (teentaal, keharwa, dadra ...): supplies or overrides the heading's")
    ap.add_argument("--style", action="append", metavar="KEY=VALUE", help="a manifest style setting, repeatable")
    ap.add_argument("--whole", action="store_true", help="the image is one grid: no page layout, no heading")
    ap.add_argument("--deskew", action="store_true", help="straighten a raw scan before reading (a PDF page always is)")
    ap.add_argument("--format", choices=FORMATS, default="md", help="md (default), csv, html or json")
    ap.add_argument("--out", help="write here instead of stdout")
    ap.add_argument("--gurmukhi", action="store_true", help="add the Gurmukhi rows to the Markdown table")
    ap.add_argument("--debug", metavar="DIR", help="also write <stem>.overlay.png, .layout.json and .md into DIR")
    ap.add_argument("--no-ocr", action="store_true", help="no Tesseract: the layout and the cells stay unread (a dry look at the ink)")
    args = ap.parse_args()

    if args.taal and args.taal not in TAALS:
        raise SystemExit("--taal %r is not a key of the vocabulary; one of: %s" % (args.taal, ", ".join(sorted(TAALS))))
    style = parse_style(args.style)
    img, deskew = load_image(args.image, args.page, args.dpi, args.deskew)
    rows = pages = None
    if not args.no_ocr:
        try:
            rows, pages = row_engine(), page_engines()
        except SystemExit as e:
            raise SystemExit("Tesseract is needed to read the page: %s (or --no-ocr for the ink alone)" % e)
    result = read_page(img, row_engine=rows, page_engines=pages, style=style, taal_key=args.taal,
                       page=args.page, whole=args.whole, deskew=deskew)
    rec = result["record"]
    q = rec["quality"]
    n_lines = sum(len(s.get("lines") or []) for s in rec["sections"])
    print("grids %d, lines %d, cells %d, unread %d, conf %.2f%s" % (
        len(result["grids"]), n_lines, q["cells"], q["unknown"], q["conf_mean"],
        (", flags: " + ", ".join(rec["flags"])) if rec["flags"] else ""), file=sys.stderr)

    writer = {"md": lambda fh: write_markdown(result, fh, args.gurmukhi), "csv": lambda fh: write_csv(result, fh),
              "html": lambda fh: write_html(result, fh), "json": lambda fh: write_json(result, fh)}[args.format]
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            writer(fh)
    else:
        writer(sys.stdout)
    if args.debug:
        import cv2
        os.makedirs(args.debug, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.image))[0]
        if args.image.lower().endswith(".pdf"):
            stem += "-p%d" % args.page
        cv2.imwrite(os.path.join(args.debug, stem + ".overlay.png"), debug_overlay(result["image"], result))
        with open(os.path.join(args.debug, stem + ".layout.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"regions": result["regions"], "lines": [{k: v for k, v in ln.items() if k != "words"} for ln in result["lines"]],
                       "grids": [{k: v for k, v in g.items() if k in ("region", "bbox", "flags", "quality", "taal_inferred",
                                                                        "columns_dbg", "bars_dbg", "rows", "marker_rows")}
                                 for g in result["grids"]]}, fh, ensure_ascii=False, indent=1)
        with open(os.path.join(args.debug, stem + ".md"), "w", encoding="utf-8", newline="\n") as fh:
            write_markdown(result, fh, True)
        print("debug: %s" % os.path.join(args.debug, stem + ".overlay.png"), file=sys.stderr)
    return 0 if n_lines else 2


if __name__ == "__main__":
    sys.exit(main())
