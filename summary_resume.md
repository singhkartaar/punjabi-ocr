# Notation page reader: where it stands, and how to resume

Branch `notation-page-reader`, cut from `music-notations-second-cut` at `5129f94`,
with that branch merged in again at `f8dbdcb`.
This file is a working note for picking the branch up again; delete it before
the branch is merged or exported.

## What the branch adds

One notation page on its own -- an image, a page of a PDF, or a bare crop of a
grid -- read into an English table of its music. Nothing is translated: the
swaras are transliterated in the Latin convention the renderer already uses
(S R G M P D N; komal lowercase; tivra `m`; taar `S'`; mandra `S,`; held `-`;
rest `*`; unread `?`), the sung syllables are romanised by rule
(`notation_render.roman_of`), and both are laid out column by column, a beat a
column, with the taal's markers and matras.

| file | what |
|---|---|
| `pipeline/python/39_notation_read.py` | the command: `page.png`, or `book.pdf --page N`, or `crop.png --whole`; `--taal`, `--style key=value`, `--format md\|csv\|html\|json`, `--out`, `--gurmukhi`, `--deskew`, `--debug DIR`, `--no-ocr` |
| `pipeline/python/lib/notation_page.py` | NEW MODULE (the export's file list must learn it): `read_page`, `table_rows`, the four writers, `debug_overlay` |
| `pipeline/python/test_notation.py` | `PageReadTests` (synthetic, no Tesseract); `renderings()` gains `table.md` and `table.csv` |
| `pipeline/python/fixtures/notations/*.expected.table.md`, `.table.csv` | the pinned table renderings of the two fixtures |
| `docs/runbook.md` §5c, `README.md`, `CHANGELOG.md`, `GEMINI.md` (one comment) | the documentation |

The reader itself is untouched: `lib/notation_grid.py`, `lib/notation_layout.py`,
the schema, the vocabulary and the database columns are as they were.

## How a page is read (`lib/notation_page.read_page`)

1. Three Tesseract passes over the page, `pan` at psm 3, 4 and 11. Psm 3 is the
   reading; psm 4 fills what it dropped (the sparse grid rows); psm 11 is kept
   only where a line names a heading, a section label or a reference (it finds
   "ਰਾਗ :--ਪਹਾੜੀ" alone at the head of a framed page, which 3 and 4 skip).
2. `ocr_zones.classify_zones`, the merge's header-band rule, `ocr_engines.number`.
3. `notation_layout.page_layout`, then `_items` and `_span_from_items` for the
   heading and the sections with their grids and markers.
4. `notation_grid.read_region` on every grid, with the row engine of
   `29_notation_parse.make_engine()`.
5. A minimal record (heading, sections, quality, flags) through
   `notation_render.cells` into the table.

Rules one page needs that the book route gets elsewhere, each flagged:

- a raag alone at the top of the page is the heading, not a running header;
- a section label the page OCR missed but the grid reader saw as a row
  ("*ਅੰਤਰਾ*" between the grids) cuts the grid there, so the swar/bol
  alternation starts afresh under it -- flag `label-in-grid`;
- overlapping grid regions are one grid (same section) or clipped (another);
- a row of one or two cells, none read, is dropped -- flag `noise-rows`;
- no grid region found, or `--whole`: the image's ink extent is the grid --
  flag `whole-image`.

A page the book route already rendered is already deskewed; deskewing it again
moves the OCR's lines, so `--deskew` is off by default for an image and always
on for a PDF page.

## Measured when the branch was cut (6 November 2026)

`python -m unittest test_ocr test_writings test_notation`: 373 tests, OK.

| page | result |
|---|---|
| Sangeet Sagar p. 83 (image, and the same page from the PDF) | 96 cells, 0 unread; line for line the stored `sargam_en` of `sangeet-sagar:0083:1`; Sthai 1 and Antara 1 |
| Sangeet Sagar p. 75 | 48 cells, 0 unread; both sections (the stored record has the antara only) |
| Guru Nanak Sangeet Padhti Granth 1, p. 149 | 130 cells, 9 unread; both sections, no row read twice |
| a GurShabdSangeet grid crop, `--whole --taal dadra` | the rows of the stored record |

`34_notation_review.py check --strict`: gurshabdsangeet ok (13 of 13);
sangeet-sagar 13 passed, 3 lost (pp. 292-293, 351, 398) with the reader
unchanged -- read as the cross-machine OCR difference GEMINI.md describes, not
confirmed against the private repository's report.

## To resume

```
git fetch origin
git worktree add ../punjabi-ocr-notation-reader notation-page-reader   # or: git switch notation-page-reader
cd ../punjabi-ocr-notation-reader/pipeline/python
# a Python with requirements-ocr.txt installed (cv2, pytesseract, pymupdf), and
# TESSDATA_PREFIX at a folder holding pan.traineddata and script/Gurmukhi.traineddata
python -m unittest test_ocr test_writings test_notation
python 39_notation_read.py $OCR_DIR/sangeet-sagar/pages/0083.png --style shabad_position=after --style cut=page --debug /tmp/ntn
```

**The base is in, as of 5 December 2026.** `music-notations-second-cut` at
`f8dbdcb` (the marks: `lib/notation_marks.py`, `38_notation_marks.py`) is
merged into the branch. The one conflict was `pipeline/python/test_notation.py`,
where both sides append test classes at the end of the file: both are kept,
`MarksTests` as the base has it, then `PageReadTests`. After the merge: 380
tests, OK; Sangeet Sagar p. 83 still reads 96 cells with none unread, its swar
and bol tokens equal to the stored `sargam_en`. If the base moves again, the
same file is where it will meet this branch. Script number 39 is still free.

## Open questions

1. "ਔਤਰਾ" (the OCR's ਔ for ਅੰ) is matched to ਅੰਤਰਾ by edit distance in
   `notation_page.label_row` (`LABEL_MATCH` 0.65, four letters at least).
   Should it be an alias in `lib/notation_vocab.json` instead? That file has a
   byte-identical JavaScript mirror in the private repository.
2. Psm 11 reads headings the book route's psm 3 and 4 miss (Sangeet Sagar's
   framed pages). Worth a fourth engine in `DEFAULT_ENGINES["pa-notation"]`
   (`27_ingest_book.py`)? A merge-side change, to be measured there.
3. The three lost cards of sangeet-sagar under `34 check --strict`: confirm
   against the private repository's report table.
4. The table's `Shabad` header romanises the whole printed shabad block. Keep
   it, or only the first line?
5. The export: `lib/notation_page.py`, `39_notation_read.py` and the four new
   fixtures have to be added to the private repository's export list, or the
   next export drops them.

## Not done, on purpose

- The unread cells (about 37% of stored beats across the books): reader work in
  `lib/notation_grid.py`, gated by `34 check --strict` on every ledgered book.
  Known small ones: the avagraha read as a leading "5" in a bol cell
  (`clean_bol` strips only a trailing one); octave marks lost on some faces.
  The overlay (`--debug`) is the tool for looking at a page before changing it.
- Corpus-backed romanisation of the bol (`roman_for_line` with `CORPUS_DB`) and
  naming the shabad of a single page.
- Paluskar-style notation and Latin-script ruled tables (Sikh Musicology).
- A pull request: the branch is pushed, none is open.
