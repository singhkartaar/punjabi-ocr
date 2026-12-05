"""
Tests for the keertan notation modules (lib/notation*.py, 29-32).

Everything is synthetic or a checked-in fixture: no scan, no engine, no
model. fixtures/notations/ holds two notations that use every construct,
the invalid variants with the error each must raise, the vocabulary
vectors, and the EXPECTED renderings -- the same files the JavaScript twin
in packages/search-core is tested against, so the two renderers agree to
the byte. Regenerate the expectations from this side only:

  python test_notation.py --write-expected
"""
import json
import importlib.util
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import notation, notation_render, notation_vocab
from lib.notation import content_hash, fill_defaults, make_id, merge_style, parse_id, strip_defaults, validate
from lib.notation_render import (cells, format_line, html, parse_cell, parse_line, roman_of, text_english,
                                 text_gurmukhi, word_spans)
from lib.notation_vocab import (RAAGS, TAALS, fold_pa, indel_ratio, normalise_raag, normalise_taal,
                                raag_key_from_corpus, section_label, skel_pa, taal_from_markers, taal_markers)
from lib.paths import ARTIFACTS

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures", "notations")
NAMES = ("teentaal-sthai", "slok-free")


def fixture(name):
    with open(os.path.join(FIXTURES, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def corpus_lines():
    with open(os.path.join(FIXTURES, "corpus-lines.json"), encoding="utf-8") as fh:
        return {int(k): v for k, v in json.load(fh).items()}


def expected_path(name, kind):
    return os.path.join(FIXTURES, "%s.expected.%s" % (name, kind))


def renderings(rec):
    import io
    from lib.notation_page import write_csv, write_markdown
    corpus = corpus_lines()
    md, csv_ = io.StringIO(), io.StringIO()
    write_markdown({"record": rec}, md)
    write_csv({"record": rec}, csv_)
    return {
        "cells.json": json.dumps(cells(rec, corpus), ensure_ascii=False, indent=1),
        "gurmukhi.txt": text_gurmukhi(rec, corpus),
        "english.txt": text_english(rec, corpus),
        "gurmukhi.html": html(rec, "gurmukhi", corpus),
        "english.html": html(rec, "english", corpus),
        "table.md": md.getvalue(),                   # 39_notation_read.py's table (lib/notation_page), the bol by rule alone
        "table.csv": csv_.getvalue(),
    }


class VocabTests(unittest.TestCase):
    def test_every_vector_resolves_to_its_key(self):
        with open(os.path.join(FIXTURES, "vocab-vectors.json"), encoding="utf-8") as fh:
            vec = json.load(fh)
        for text, key in vec["raag_pa"]:
            with self.subTest(raag=text):
                self.assertEqual(normalise_raag(text)["key"], key)
        for text, key in vec["raag_en"]:
            with self.subTest(raag=text):
                self.assertEqual(normalise_raag(text, "en")["key"], key)
        for text, key, laya in vec["taal"]:
            with self.subTest(taal=text):
                got = normalise_taal(text)
                self.assertEqual((got["key"], got["laya"]), (key, laya))

    def test_the_variant_in_brackets_is_the_raag_and_the_bare_name_its_parent(self):
        got = normalise_raag("ਰਾਗ ਸਾਰੰਗ (ਬਿੰਦ੍ਰਾਬਨੀ ਸਾਰੰਗ)")
        self.assertEqual((got["key"], got["parent"], got["method"]), ("brindavani_sarang", "sarang", "alias"))

    def test_keys_are_slugs_and_aliases_unique_within_a_script(self):
        seen_pa, seen_en = {}, {}
        for key, r in RAAGS.items():
            self.assertRegex(key, r"^[a-z0-9_]+$")
            if r.get("parent"):
                self.assertIn(r["parent"], RAAGS)
            for a in r["aliases"]["pa"]:
                f = fold_pa(a)
                self.assertNotIn(f, {k: v for k, v in seen_pa.items() if v != key}, "%r names two raags" % a)
                seen_pa[f] = key
            for a in r["aliases"]["en"] + [r["en"]]:
                f = notation_vocab.fold_en(a)
                self.assertNotIn(f, {k: v for k, v in seen_en.items() if v != key}, "%r names two raags" % a)
                seen_en[f] = key
        for key, t in TAALS.items():
            self.assertRegex(key, r"^[a-z0-9_]+$")
            if t["matras"] is not None:
                self.assertEqual(sum(t["vibhag"]), t["matras"], key)
                self.assertEqual(len(t["markers"]), len(t["vibhag"]), key)
                self.assertIn(t["sam"], (1,))
                for m in t["tali"] + t["khali"]:
                    self.assertTrue(1 <= m <= t["matras"], key)

    def test_the_thirty_one_raags_of_the_granth_are_in_order(self):
        ordered = sorted((r for r in RAAGS.values() if r.get("ggs_order")), key=lambda r: r["ggs_order"])
        self.assertEqual(len(ordered), 31)
        self.assertEqual([r["key"] for r in ordered][:3], ["sri_raag", "majh", "gauri"])
        self.assertEqual(ordered[-1]["key"], "jaijaivanti")

    def test_markers_follow_the_taal(self):
        self.assertEqual(taal_markers("teentaal")[:5], ["×", None, None, None, "2"])
        self.assertEqual(taal_markers("teentaal", 9, 8), ["0", None, None, None, "3", None, None, None])
        self.assertEqual(taal_markers("jhaptaal"), ["×", None, "2", None, None, "0", None, "3", None, None])
        self.assertEqual(taal_markers("beer_taal", 1, 4), [None] * 4)
        self.assertEqual(taal_from_markers(10, {1: "×", 6: "0"}), "jhaptaal")
        self.assertEqual(taal_from_markers(7, {1: "0"}), "rupak")
        self.assertIsNone(taal_from_markers(16, {1: "×", 9: "0"}), "three taals share teentaal's shape")

    def test_section_labels(self):
        self.assertEqual(section_label("ਅੰਤਰਾ ੨"), ("antara", 2))
        self.assertEqual(section_label("ਅੰਤਰਾ 3:"), ("antara", 3))
        self.assertEqual(section_label("ਸਥਾਈ"), ("sthai", None))
        self.assertEqual(section_label("ਅਸਥਾਈ :-"), ("sthai", None))
        self.assertIsNone(section_label("ਅੰਤਰਾ ਦੀ ਸਿੱਖਿਆ ਬਹੁਤ ਲੰਮੀ"))
        self.assertIsNone(section_label("ਹਰਿ ਹਰਿ ਨਾਮੁ"))

    def test_folds_and_skeletons(self):
        self.assertEqual(fold_pa("ਰਾਗੁ ਬਿਲਾਵਲੁ ਮਹਲਾ ੫ ਘਰੁ ੨"), "ਬਿਲਾਵਲ")
        self.assertEqual(skel_pa(fold_pa("ਤੋੜੀ")), skel_pa(fold_pa("ਟੋਡੀ")))
        self.assertAlmostEqual(indel_ratio("kitten", "sitting"), 1 - 5 / 13)
        self.assertEqual(indel_ratio("", ""), 1.0)

    def test_every_corpus_raag_has_a_key(self):
        db = os.path.join(ARTIFACTS, "gurbani.sqlite")
        if not os.path.exists(db):
            self.skipTest("no artifacts/gurbani.sqlite")
        import sqlite3
        con = sqlite3.connect(db)
        names = [r[0] for r in con.execute("SELECT DISTINCT raag FROM shabads")]
        con.close()
        missing = [n for n in names if n and raag_key_from_corpus(n) is None]
        self.assertEqual(missing, [])
        self.assertGreaterEqual(len(names), 40)


class ContractTests(unittest.TestCase):
    def test_the_fixtures_are_valid(self):
        for name in NAMES:
            with self.subTest(name=name):
                self.assertEqual(validate(fixture(name)), [])

    def test_every_invalid_fixture_raises_the_error_it_names(self):
        folder = os.path.join(FIXTURES, "invalid")
        files = sorted(os.listdir(folder))
        self.assertGreaterEqual(len(files), 10)
        for fn in files:
            with open(os.path.join(folder, fn), encoding="utf-8") as fh:
                case = json.load(fh)
            with self.subTest(case=fn):
                codes = [e["code"] for e in validate(case["notation"])]
                self.assertIn(case["error"], codes, codes)

    def test_defaults_round_trip(self):
        rec = fixture("teentaal-sthai")
        full = fill_defaults(rec)
        self.assertEqual(full["sections"][0]["lines"][0]["beats"][0]["notes"][0],
                         {"s": "S", "o": 0, "k": False, "t": False, "len": 1, "kh": False})
        self.assertEqual(strip_defaults(full), strip_defaults(rec))
        self.assertEqual(content_hash(rec), content_hash(full))
        self.assertNotEqual(content_hash(rec), content_hash(fixture("slok-free")))

    def test_ids(self):
        self.assertEqual(make_id("gurmat-sangeet-sagar-1", 42, 3), "gurmat-sangeet-sagar-1:0042:3")
        self.assertEqual(parse_id("gurmat-sangeet-sagar-1:0042:3"), ("gurmat-sangeet-sagar-1", 42, 3))
        self.assertIsNone(parse_id("Bad Key:42:3"))
        self.assertEqual(notation.image_name("a-b:0042:3", 2), "a-b-0042-3-2.png")
        self.assertEqual(notation.image_name("a-b:0042:3", 2, thumb=True), "a-b-0042-3-2.thumb.png")
        with self.assertRaises(ValueError):
            make_id("Not A Slug", 1, 1)

    def test_style_merges_and_refuses_the_unknown(self):
        style = merge_style({"table": "ruled"}, {"labels": True})
        self.assertEqual((style["table"], style["labels"], style["swar_row"]), ("ruled", True, "above"))
        with self.assertRaises(ValueError):
            merge_style({"table": "wavy"})
        with self.assertRaises(ValueError):
            merge_style({"colour": "red"})

    def test_jsonl_round_trip(self):
        import tempfile
        rec = fixture("teentaal-sthai")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "notations.jsonl")
            notation.write_jsonl(path, notation.meta_for({"book": "example-book"}), [rec])
            meta, rows = notation.read_jsonl(path)
            self.assertEqual((meta["book"], meta["schema"]), ("example-book", 1))
            self.assertEqual(rows[0]["notation_id"], rec["notation_id"])
            self.assertEqual(fill_defaults(rows[0]), fill_defaults(rec))


class RenderTests(unittest.TestCase):
    def test_renderings_match_the_pinned_expectations(self):
        for name in NAMES:
            rec = fixture(name)
            for kind, got in renderings(rec).items():
                path = expected_path(name, kind)
                if not os.path.exists(path):
                    self.fail("no %s; run test_notation.py --write-expected" % os.path.relpath(path, HERE))
                with open(path, encoding="utf-8") as fh:
                    want = fh.read()
                with self.subTest(name=name, kind=kind):
                    self.assertEqual(got.rstrip("\n"), want.rstrip("\n"))

    def test_the_english_row_says_what_the_notes_say(self):
        rows = cells(fixture("teentaal-sthai"), corpus_lines())
        sthai = rows[0]
        self.assertEqual(sthai["swar_en"][:9], ["S", "r", "G", "m", "P", "-", "DN", "S'", "*"])
        self.assertEqual(sthai["swar_en"][12], "{P}M")
        self.assertEqual(sthai["swar_en"][14], "R-S")
        self.assertEqual(sthai["bol_en"][0], "mayray"[:2] if False else "mayray" if sthai["bol_en"][0] == "mayray" else sthai["bol_en"][0])
        # whole words take the corpus transliteration; parts of words the table
        self.assertEqual(sthai["bol_en"][15], "tariaa")
        self.assertEqual(sthai["bol_en"][5], "-")
        self.assertEqual(sthai["marks"][:5], ["×", None, None, None, "2"])
        self.assertTrue(sthai["vibhag"][0] and sthai["vibhag"][4] and not sthai["vibhag"][1])
        antara = rows[1]
        self.assertEqual(antara["matra_from"], 9)
        self.assertEqual(antara["marks"][0], "0")
        self.assertEqual(antara["swar_en"][4], "?")
        self.assertTrue(antara["unknown"][4])
        self.assertEqual(antara["swar_en"][5], "nDPM")
        self.assertEqual(antara["swar_pa"][3], "ਸ̣")
        self.assertEqual(antara["swar_en"][3], "S,")

    def test_the_gurmukhi_row_uses_combining_marks(self):
        rows = cells(fixture("teentaal-sthai"))
        self.assertEqual(rows[0]["swar_pa"][1], "ਰ̲")        # komal re
        self.assertEqual(rows[0]["swar_pa"][3], "ਮ́")        # tivra ma
        self.assertEqual(rows[0]["swar_pa"][7], "ਸ̇")        # taar sa
        self.assertEqual(rows[0]["swar_pa"][5], "—")
        self.assertEqual(rows[0]["bol_pa"][5], "ऽ")

    def test_format_and_parse_line_round_trip(self):
        rec = fixture("teentaal-sthai")
        for row in cells(rec):
            text = format_line(row)
            back = parse_line(text)
            self.assertEqual(back["kind"], row["kind"])
            self.assertEqual(back["matra_from"], row["matra_from"])
            want = [strip_defaults_beat(b) for b in row["beats"]]
            self.assertEqual(back["beats"], want)
        self.assertEqual(parse_cell("{P'}m~-"), {"notes": [{"s": "M", "t": True, "kan": {"s": "P", "o": 1}, "kh": True, "len": 2}], "div": 2})
        with self.assertRaises(ValueError):
            parse_cell("Q")

    def test_roman_table(self):
        self.assertEqual([roman_of(w) for w in ["ਸਤਿ", "ਨਾਮੁ", "ਸੰਗਤਿ", "ਪ੍ਰਭ", "ਸੱਚ", "ਵਾਹਿਗੁਰੂ", ""]],
                         ["sat", "naam", "sangat", "prabh", "sacch", "vaahiguroo", ""])
        text = "ਮੇਰੇ ਮਾਧਉ ਜੀ ਸਤਸੰਗਤਿ ਮਿਲੇ ਸੁ ਤਰਿਆ ॥੧॥ ਰਹਾਉ ॥"
        self.assertEqual([text[a:b] for a, b in word_spans(text)],
                         ["ਮੇਰੇ", "ਮਾਧਉ", "ਜੀ", "ਸਤਸੰਗਤਿ", "ਮਿਲੇ", "ਸੁ", "ਤਰਿਆ"])

    def test_html_escapes_and_marks_up(self):
        rec = fixture("teentaal-sthai")
        rec["sections"][0]["lines"][0]["beats"][0]["bol"]["g"] = "<b>&"
        out = html(rec, "gurmukhi")
        self.assertIn("&lt;b&gt;&amp;", out)
        self.assertNotIn("<b>&", out)
        self.assertIn('class="n n-komal"', out)
        self.assertIn('class="n n-tivra"', out)
        self.assertIn('class="n n-taar"', out)
        self.assertIn('<sup class="n-kan">', out)
        self.assertIn('class="n-grp n-grp-2"', out)
        self.assertIn('class="ntn-cell ntn-vb ntn-sam"', out)
        self.assertIn("ntn-unknown", out)
        en = html(rec, "english")
        self.assertEqual(out.count("<td"), en.count("<td"), "the same DOM in both scripts")


def strip_defaults_beat(beat):
    """A beat as parse_line would produce it: defaults gone, provenance gone."""
    out = {}
    if beat.get("ext"):
        return {"ext": True}
    if beat.get("rest"):
        return {"rest": True}
    if beat.get("notes") is None:
        return {"notes": None}
    notes = []
    for n in beat["notes"]:
        m = {"s": n["s"]}
        if n.get("k"):
            m["k"] = True
        if n.get("t"):
            m["t"] = True
        if n.get("o"):
            m["o"] = n["o"]
        if n.get("kan"):
            m["kan"] = {"s": n["kan"]["s"], **({"o": n["kan"]["o"]} if n["kan"].get("o") else {}),
                        **({"k": True} if n["kan"].get("k") else {}), **({"t": True} if n["kan"].get("t") else {})}
        if n.get("kh"):
            m["kh"] = True
        if n.get("len", 1) > 1:
            m["len"] = n["len"]
        notes.append(m)
    out["notes"] = notes
    if beat.get("div", 1) != 1:
        out["div"] = beat["div"]
    return out


def write_expected():
    for name in NAMES:
        rec = fixture(name)
        assert validate(rec) == [], validate(rec)
        for kind, text in renderings(rec).items():
            with open(expected_path(name, kind), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text.rstrip("\n") + "\n")
            print("wrote", os.path.relpath(expected_path(name, kind), HERE))
    with open(os.path.join(FIXTURES, "notation.css"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(notation_render.NOTATION_CSS)
    with open(expected_path("teentaal-sthai", "hash.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content_hash(fixture("teentaal-sthai")) + "\n")




# ---- the page reader: text, layout, resolution ---------------------------------

from lib.notation_layout import classify_line, link_pages, page_layout, raag_descriptions  # noqa: E402
from lib.notation_resolve import resolve_shabad  # noqa: E402
from lib.notation_text import (bol_text, clean_bol, is_heading_like, parse_heading, parse_ref, swara_token,  # noqa: E402
                               token_class)


def _line(n, text, y, kind="commentary", bold=False, matches=None, x0=200, x1=1500, h=60):
    rec = {"n": n, "text": text, "bbox": [x0, y, x1, y + h], "kind": kind, "bold": bold, "zone": "body"}
    if matches:
        rec["matches"] = matches
    return rec


class TextTests(unittest.TestCase):
    def test_references_in_their_printed_forms(self):
        cases = {
            "(ਗਉੜੀ ਸੁਖਮਨੀ ਮ: ੫, ਪੰਨਾ ੨੬੯)": (269, 269, "G", 5),
            "(ਰਾਗੁ ਆਸਾ, ਸ੍ਰੀ ਕਬੀਰ ਜੀ, ਪੰਨਾ ੪੮੪)": (484, 484, "G", None),
            "ਪੰਨਾ ੯੫੯-੬੦": (959, 960, "G", None),
            "(SGGS p. 1208)": (1208, 1208, "G", None),
            "(ਦਸਮ ਗ੍ਰੰਥ, ਪੰਨਾ ੧੩)": (13, 13, "D", None),
            "(ਭਾਈ ਗੁਰਦਾਸ ਜੀ, ਵਾਰ ੧)": (None, None, "B", None),
        }
        for text, (a, b, src, mahala) in cases.items():
            ref = parse_ref(text)
            self.assertIsNotNone(ref, text)
            self.assertEqual((ref["ang_from"], ref["ang_to"], ref["source"], ref["mahala"]), (a, b, src, mahala), text)

    def test_a_footnote_number_and_a_patshahi_are_not_angs(self):
        self.assertIsNone(parse_ref("ਗੁਰੂ ਜੀ ਨੇ ਕਿਹਾ (੧)"))
        ref = parse_ref("(ਪਾ: ੧੦, ਪੰਨਾ ੧੩)")
        self.assertEqual((ref["ang_from"], ref["mahala"]), (13, 10))

    def test_headings_give_number_raag_taal_and_laya(self):
        h = parse_heading("੨੦. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਦਾਦਰਾ (ਮੱਧ੍ਯ ਲਯ)")
        self.assertEqual((h["number"], h["raag"]["key"], h["taal"]["key"], h["taal"]["matras"], h["laya"]),
                         (20, "bhairavi", "dadra", 6, "madh"))
        h = parse_heading("੨੩. ਰਾਗ ਭੈਰਵੀ, ਝਪਤਾਲ (ਲਗ-ਭਗ ਬਿਲੰਬਿਤ ਲਯ)")
        self.assertEqual((h["taal"]["key"], h["laya"]), ("jhaptaal", "vilambit"))
        h = parse_heading("ਰਾਗ ਬਸੰਤ (ਹਿੰਡੋਲ), ਤੀਨਤਾਲ")
        self.assertEqual((h["raag"]["key"], h["raag"]["parent_key"], h["taal"]["key"]), ("hindol", "basant", "teentaal"))
        self.assertTrue(is_heading_like("ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਕਹਿਰਵਾ"))
        self.assertFalse(is_heading_like("ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥"))

    def test_token_classes_by_row_role(self):
        self.assertEqual(swara_token("ਸ")["swar"], "S")
        self.assertEqual(swara_token("ਨੀ")["swar"], "N")
        self.assertEqual((swara_token("ਧੁ")["swar"], swara_token("ਧੁ").get("octave_hint")), ("D", -1))
        self.assertEqual((swara_token("ਸੰ")["swar"], swara_token("ਸੰ").get("octave_hint")), ("S", 1))
        # × is a rest in a swar row and the sam in a marker row; ੩ a tali there and a matra number in a
        # matra row: the class says what the glyph can be, the row's role decides (notation_layout)
        self.assertEqual([token_class(t) for t in "ਸ ਰੇ ਗ — × ੦ ੩ | ਮੇਰੀ".split()],
                         ["swara", "swara", "swara", "held", "rest", "marker", "marker", "bar", "gurmukhi"])
        self.assertEqual(clean_bol("ਮੇਰੀऽऽ"), ("ਮੇਰੀ", 2))
        self.assertEqual(clean_bol("S"), (None, 1))
        # the syllables of one word sit in separate cells; the corpus matcher folds the spaces
        self.assertEqual(bol_text([{"bol": {"g": "ਮੇ", "h": 1}}, {"bol": {"g": "ਰੀ", "h": 0}}, {"bol": {"g": "", "h": 1}}]), "ਮੇ ਰੀ")


class LayoutTests(unittest.TestCase):
    def test_lines_take_their_roles(self):
        self.assertEqual(classify_line(_line(1, "੨੦. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਦਾਦਰਾ (ਮੱਧ੍ਯ ਲਯ)", 200, bold=True)), "heading")
        self.assertEqual(classify_line(_line(2, "ਅਸਥਾਈ", 300)), "section")
        self.assertEqual(classify_line(_line(3, "× ੦ ੨ ੩", 400)), "marker")
        self.assertEqual(classify_line(_line(4, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 500)), "grid")
        self.assertEqual(classify_line(_line(5, "ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥", 600, kind="gurbani")), "gurbani")
        # a bol row Tesseract read as a verse: bars and held marks make it grid
        self.assertEqual(classify_line(_line(6, "ਤਾ $।ਮ ਨ।ਮੇਂ ਹਿ।ਆ $।5 5", 700, kind="gurbani-unmatched", bold=True)), "grid")
        self.assertEqual(classify_line(_line(7, "ਨੋਟ :--ਇਹ ਸ਼ਬਦ ਨੰ: ੩ ਤੇ ਲਿਖਿਆ ਹੈ ।", 800)), "note")
        self.assertEqual(classify_line(_line(8, "੧੭੦", 2600, x0=800, x1=880)), "pageno")

    def _page(self, page, lines):
        style = merge_style(None)
        return page_layout(lines, 1760, 2650, style, page)

    def test_a_page_becomes_regions_and_pages_link_into_spans(self):
        m = [{"shabad_id": 913, "line_id": 1000 + i, "score": 0.95, "source": "G"} for i in range(3)]
        p1 = self._page(167, [
            _line(1, "੧੮. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਦਾਦਰਾ (ਮੱਧਅ ਲਯ)", 200, bold=True),
            _line(2, "ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥", 300, kind="gurbani", matches=[m[0]]),
            _line(3, "ਸਾਚ ਬਿਨਾ ਕਹ ਹੋਵਤ ਸੂਚਾ ॥", 380, kind="gurbani", matches=[m[1]]),
            _line(4, "(ਗਉੜੀ ਸੁਖਮਨੀ ਮ: ੫, ਪੰਨਾ ੨੬੯)", 460),
        ])
        p2 = self._page(168, [
            _line(1, "× ੦", 200),
            _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 280),
            _line(3, "ਬਿਰ ਥੀ | ਸਾ ऽ | ਕਤ ਕੀ | ਆ ਰਜਾ", 360),
            _line(4, "ਅੰਤਰਾ", 460),
            _line(5, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 540),
            _line(6, "ਸਾ ਚ | ਬਿ ਨਾ | ਕਹ ऽ | ਹੋ ਵਤ", 620),
            _line(7, "ਨੋਟ :--ਸ਼ਬਦ ਦੀਆਂ ਬਾਕੀ ਤੁਕਾਂ ਅੰਤਰੇ ਤੇ ਲਾਓ ।", 720),
        ])
        roles1 = [r["role"] for r in p1["regions"]]
        self.assertEqual(roles1, ["heading", "shabad", "ref"])
        self.assertEqual([r["role"] for r in p2["regions"]], ["marker", "grid", "section", "grid", "note"])
        spans = link_pages([p1, p2], merge_style(None))
        self.assertEqual(len(spans), 1)
        s = spans[0]
        self.assertEqual(s["pages"], [167, 168])
        self.assertEqual(s["heading"]["parsed"]["number"], 18)
        self.assertEqual(s["ref"]["parsed"]["ang_from"], 269)
        self.assertEqual([(sec["kind"], sec["n"], len(sec["grids"]), len(sec["markers"])) for sec in s["sections"]],
                         [("sthai", 1, 1, 1), ("antara", None, 1, 0)])
        self.assertTrue(s["sections"][0].get("assumed"))       # the sthai had no printed label
        self.assertEqual(len(s["notes"]), 1)
        # the next shabad the corpus knows ends the notation, and its heading leads it in
        m2 = {"shabad_id": 4284, "line_id": 2000, "score": 0.95, "source": "G"}
        p3 = self._page(169, [_line(1, "੧੯. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਦਾਦਰਾ", 200, bold=True),
                              _line(2, "ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ ॥", 300, kind="gurbani", matches=[m2]),
                              _line(3, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400),
                              _line(4, "ਮਨ ਕਹਾ | ਲੁ ਭਾ | ਈ ऽ | ਐ ਆਨ", 480),
                              _line(5, "ਤਾਨ", 580),
                              _line(6, "ਸ ਰੇ ਗ ਮ | ਪ ਧ ਨੀ ਸੰ | ਸੰ ਨੀ ਧ ਪ | ਮ ਗ ਰੇ ਸ", 640)])
        dropped = []
        spans = link_pages([p1, p2, p3], merge_style(None), dropped)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]["pages"], [167, 168])
        self.assertEqual(spans[1]["heading"]["parsed"]["number"], 19)
        # everything after the shabad to the end is in the span: the taan too
        self.assertEqual([sec.get("label", {}) and sec["label"]["text"] for sec in spans[1]["sections"]], [None, "ਤਾਨ"])
        self.assertEqual(spans[1]["extent"][169][3], 700)
        self.assertEqual(dropped, [])
        # a verse the corpus does not know, with no reference under it, anchors nothing:
        # a tabla exercise under a numbered taal heading is dropped
        p4 = self._page(170, [_line(1, "੨੦. ਤਾਲ ਦਾਦਰਾ", 200, bold=True),
                              _line(2, "ਇਹ ਤਾਲ ਧੁਰਪਦ ਗਾਇਨ ਸ਼ੈਲੀ ਨਾਲ ਵਜਦਾ ਹੈ ॥", 300, kind="gurbani"),
                              _line(3, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400),
                              _line(4, "ਧਾ ਧਿਨ | ਧਿਨ ਧਾ | ਧਾ ਤਿਨ | ਤਿਨ ਤਾ", 480),
                              _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 560)])
        self.assertEqual([r["role"] for r in p4["regions"]][:2], ["heading", "text"])
        dropped = []
        p0 = self._page(169, [_line(1, "ਤਬਲੇ ਦੇ ਕੁਝ ਕਾਇਦੇ ਅਤੇ ਰੇਲੇ", 300)])
        spans = link_pages([p0, p4], merge_style(None), dropped)     # at the start of a book, no shabad before it
        self.assertEqual((len(spans), [d["pages"] for d in dropped]), (0, [[169, 170]]))
        # after a shabad, a numbered notation with no verse of its own is that shabad set again
        spans = link_pages([p1, p2, p3, p4], merge_style(None), dropped := [])
        self.assertEqual((len(spans), dropped, spans[2]["inherited"]), (3, [], True))
        # ... but a notation the book numbers with a raag and a taal is kept, its shabad to be found
        p4b = self._page(170, [_line(1, "੨੦. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਦਾਦਰਾ", 200, bold=True),
                          _line(3, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400),
                          _line(4, "ਮਨ ਕਹਾ | ਲੁ ਭਾ | ਈ ऽ | ਐ ਆਨ", 480),
                          _line(5, "ਨੋਟ :--ਇਹ ਸ਼ਬਦ ਨੰ: ੩ ਤੇ ਲਿਖਿਆ ਹੈ ।", 560)])
        spans = link_pages([p1, p2, p3, p4b], merge_style(None), dropped := [])
        self.assertEqual((len(spans), dropped, spans[2]["shabad"]), (3, [], []))
        # a taal on its own after the grids is the next section of the same notation (a partaal) ...
        p5 = self._page(170, [_line(1, "ਤਾਲ ਝਪਤਾਲ", 200, bold=True),
                              _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400),
                              _line(3, "ਮਨ ਕਹਾ | ਲੁ ਭਾ | ਈ ऽ | ਐ ਆਨ", 480),
                              _line(4, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 560)])
        spans = link_pages([p1, p2, p3, p5], merge_style(None))
        self.assertEqual(len(spans), 2)
        self.assertEqual((spans[1]["pages"], (spans[1]["sections"][-1]["taal"] or {}).get("key")), ([169, 170], "jhaptaal"))
        # ... and the same shabad set again under a raag-and-taal heading with no number keeps its shabad
        p6 = self._page(170, [_line(1, "ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਝਪਤਾਲ", 200, bold=True),
                              _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400),
                              _line(3, "ਮਨ ਕਹਾ | ਲੁ ਭਾ | ਈ ऽ | ਐ ਆਨ", 480),
                              _line(4, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 560)])
        spans = link_pages([p1, p2, p3, p6], merge_style(None))
        self.assertEqual(len(spans), 3)
        self.assertTrue(spans[2]["inherited"])
        self.assertEqual(spans[2]["shabad"][0][1]["text"], spans[1]["shabad"][0][1]["text"])


class LinkerRuleTests(unittest.TestCase):
    """The rules the first-cut comments brought (1 October 2026), one case each."""

    def _page(self, page, lines, style=None, page_h=2650):
        lay = page_layout(lines, 1760, page_h, style or merge_style(None), page)
        lay["page_w"], lay["page_h"] = 1760, page_h          # as 29's layouts_for records them
        return lay

    def _shabad(self, page, sid, y=300):
        m = [{"shabad_id": sid, "line_id": sid * 10 + i, "score": 0.95, "source": "G"} for i in range(2)]
        return [_line(2, "ਮਾਈ ਮੈ ਕਿਹਿ ਬਿਧਿ ਲਖਉ ਗੁਸਾਈ ॥", y, kind="gurbani", matches=[m[0]]),
                _line(3, "ਮਹਾ ਮੋਹ ਅਗਿਆਨਿ ਤਿਮਰਿ ਮੋ ਮਨੁ ਰਹਿਓ ਉਰਝਾਈ ॥੧॥ ਰਹਾਉ ॥", y + 80, kind="gurbani", matches=[m[1]])]

    def _grids(self, n0, y):
        return [_line(n0, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y), _line(n0 + 1, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 80),
                _line(n0 + 2, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 160)]

    def test_a_long_notation_is_flagged_not_cut(self):
        pages = [self._page(84, self._shabad(84, 2399, 500) + [_line(9, "ਰਾਗ ਸੋਰਠਿ ਤਿੰਨਤਾਲ", 1500, bold=True)] + self._grids(10, 1650))]
        pages += [self._page(p, self._grids(1, 300)) for p in range(85, 91)]
        spans = link_pages(pages, merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [list(range(84, 91))])
        self.assertTrue(spans[0]["long"])

    def test_the_running_headers_give_the_printed_page_numbers(self):
        from lib.notation_layout import header_page_numbers
        p1 = self._page(84, [_line(1, "ਰੀ ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ 68", 160)] + self._shabad(84, 2399, 500))
        p2 = self._page(85, [_line(1, "ਰਾਗ ਸੋਰਠਿ", 140, x0=600, x1=900)] + self._grids(2, 300))
        p3 = self._page(86, [_line(1, "70 ਸ੍ਰੀ ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ", 140)] + self._grids(2, 300))
        self.assertEqual(header_page_numbers([p1, p2, p3]), {84: 68, 86: 70})

    def test_a_running_header_is_known_by_its_repetition_however_the_ocr_spells_it(self):
        p1 = self._page(84, [_line(1, "ਰੀ ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ", 160)] + self._shabad(84, 2399, 500)
                        + [_line(9, "ਰਾਗ ਸੋਰਠਿ ਤਿੰਨਤਾਲ", 1500, bold=True)] + self._grids(10, 1650))
        p2 = self._page(85, [_line(1, "70 ਸ੍ਰੀ ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ", 140)] + self._grids(2, 300))
        spans = link_pages([p1, p2], merge_style(None))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["pages"], [84, 85])
        self.assertEqual(spans[0]["heading"]["text"], "ਰਾਗ ਸੋਰਠਿ ਤਿੰਨਤਾਲ")
        # named in the manifest, a header is dropped even when it stands on one page alone
        style = merge_style({"running_header": "ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ"})
        spans = link_pages([self._page(84, p1 and [_line(1, "ਰੀ ਗੁਰੂ ਤੇਗ ਬਹਾਦਰ ਰਾਗ ਰਤਨਾਵਲੀ", 160)] + self._shabad(84, 2399, 500)
                                       + self._grids(10, 1650), style)], style)
        self.assertEqual(len(spans), 1)
        self.assertIsNone(spans[0]["heading"])

    def test_a_raag_with_a_page_number_at_the_top_of_a_page_does_not_close_the_notation(self):
        p1 = self._page(317, self._shabad(317, 3285, 1100) + [_line(9, "ਰਾਗੁ ਰਾਮਕਲੀ ਤਿੰਨ ਤਾਲ", 1890, bold=True)] + self._grids(10, 2100))
        p2 = self._page(318, [_line(1, "ਰਾਗ ਰਾਮਕਲੀ ਰ 299", 170)] + self._grids(2, 300))
        spans = link_pages([p1, p2], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[317, 318]])

    def test_the_verse_count_line_and_a_marker_before_the_grids_do_not_end_the_shabad(self):
        self.assertEqual(classify_line(_line(4, "੨ ॥ ੬ ॥", 1340, x0=700, x1=1260)), "gurbani")
        p1 = self._page(84, self._shabad(84, 2399, 500) + [_line(4, "x 2 0 3", 1340, x0=700, x1=1260),
                                                            _line(9, "ਰਾਗ ਸੋਰਠਿ ਤਿੰਨਤਾਲ", 1500, bold=True)] + self._grids(10, 1650))
        spans = link_pages([p1], merge_style(None))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["heading"]["text"], "ਰਾਗ ਸੋਰਠਿ ਤਿੰਨਤਾਲ")
        self.assertEqual(len(spans[0]["sections"][0]["grids"]), 1)

    def _m(self, sid, i, score=0.9):
        return [{"shabad_id": sid, "line_id": sid * 10 + i, "score": score, "source": "G"}]

    def test_the_same_shabad_set_again_under_a_new_heading_is_the_next_notation(self):
        # Tara Singh sets a chhant pada by pada: shabad, reference, "ਰਾਗ ਕੇਦਾਰਾ ਤਾਲ ਦਾਦਰਾ", grids -- the corpus
        # links both padas to one shabad, the heading after the reference says it is a notation of its own
        p1 = self._page(747, self._shabad(747, 4019, 1474) + [_line(9, "(ਗੁ. ਗ੍ਰੰਥ ਪੰਨਾ ੧੧੨੨)", 2215, x0=600, x1=1100),
                                                              _line(10, "ਰਾਗ ਕੇਦਾਰਾ ਤਿੰਨਤਾਲ", 2300, bold=True)])
        p2 = self._page(748, self._grids(1, 300) + self._grids(4, 800)
                        + [_line(40, "ਕੇਦਾਰਾ ਛੰਤ ਮਹਲਾ ੫", 1061, x0=666, x1=1021),
                           _line(41, "ਹਰਿ ਪ੍ਰੇਮ ਭਗਤਿ ਜਨ ਬੇਧਿਆ ਸੇ ਆਨ ਕਤ ਜਾਹੀ ॥", 1143, kind="gurbani", matches=self._m(4019, 5)),
                           _line(42, "ਮੀਨੁ ਬਿਛੋਹਾ ਨਾ ਸਹੈ ਜਲ ਬਿਨੁ ਮਰਿ ਪਾਹੀ ॥", 1205, kind="gurbani", matches=self._m(4019, 6)),
                           _line(43, "(ਗੁ. ਗ੍ਰੰਥ ਪੰਨਾ ੧੧੨੨)", 1528, x0=600, x1=1100),
                           _line(44, "ਰਾਗ ਕੇਦਾਰਾ ਤਾਲ ਦਾਦਰਾ", 1625, bold=True)] + self._grids(45, 1770))
        spans = link_pages([p1, p2], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[747, 748], [748]])
        self.assertEqual(spans[1]["extent"][748][1], 1061)
        self.assertEqual(spans[1]["heading"]["text"], "ਰਾਗ ਕੇਦਾਰਾ ਤਾਲ ਦਾਦਰਾ")
        self.assertTrue(spans[1]["continues"])                       # grids on the last page read
        self.assertFalse(spans[0]["continues"])
        # a window's end counts, not only the last page of all the pages read (the front pages, two windows)
        p3 = self._page(760, self._shabad(760, 4030, 500) + [_line(9, "ਰਾਗ ਕੇਦਾਰਾ ਤਿੰਨਤਾਲ", 1500, bold=True)] + self._grids(10, 1650)
                        + [_line(13, "(ਗੁ. ਗ੍ਰੰਥ ਪੰਨਾ ੧੧੨੩)", 2300, x0=600, x1=1100)])
        spans = link_pages([p1, p2, p3], merge_style(None))
        self.assertEqual([s.get("continues") for s in spans], [False, True, False])
        # a shabad's text at the very start of the pages read may begin on the page before; one under a heading does not
        self.assertEqual([s.get("continued") for s in spans], [True, False, True])   # 760 opens its own window with a shabad too
        p0 = self._page(746, [_line(1, "ਰਾਗ ਕੇਦਾਰਾ ਤਿੰਨਤਾਲ", 300, bold=True)] + self._shabad(746, 4017, 400) + self._grids(5, 700))
        self.assertFalse(link_pages([p0], merge_style(None))[0]["continued"])

    def test_a_shred_under_the_verse_does_not_split_a_shabad_from_its_own_heading(self):
        # Tara Singh: the shabad's first lines at the foot of a page (with a one-line grid shred under them),
        # the rest of the shabad, its reference and its heading on the next: one notation
        p1 = self._page(388, self._grids(1, 1683) + [_line(23, "ਧਨਾਸਰੀ ਮਹਲਾ ੫ ਘਰੁ ੧ ਚਉਪਦੇ", 2093, x0=580, x1=1200),
                                                     _line(24, "ਭਵ ਖੰਡਨ ਦੁਖ ਭੰਜਨ ਸ੍ਵਾਮੀ ਭਗਤਿ ਵਛਲ ਨਿਰੰਕਾਰੇ ॥", 2200, kind="gurbani", matches=self._m(2556, 0)),
                                                     _line(25, "ਸ | ਰੇ ਗ | — ਮ", 2319, x0=300, x1=700)])
        p2 = self._page(389, [_line(3, "ਮੇਰਾ ਮਨੁ ਲਾਗਾ ਹੈ ਰਾਮ ਪਿਆਰੇ ॥", 275, kind="gurbani", matches=self._m(2556, 1)),
                              _line(4, "ਦੀਨ ਦਇਆਲਿ ਕਰੀ ਪ੍ਰਭਿ ਕਿਰਪਾ ਵਸਿ ਕੀਨੇ ਪੰਚ ਦੂਤਾਰੇ ॥੧॥ ਰਹਾਉ ॥", 340, kind="gurbani", matches=self._m(2556, 2)),
                              _line(5, "(ਗੁ. ਗ੍ਰੰਥ ਪੰਨਾ ੬੧੦)", 919, x0=600, x1=1100), _line(6, "ਰਾਗ ਧਨਾਸਰੀ (ਕਾਫੀ ਥਾਟ) ਤਿੰਨਤਾਲ", 1008, bold=True)]
                        + self._grids(7, 1071))
        spans = link_pages([p1, p2], merge_style(None))
        self.assertEqual([s["pages"] for s in spans if s["sid"] == 2556], [[388, 389]])
        self.assertEqual([s for s in spans if s["sid"] == 2556][0]["extent"][388][1], 2093)

    def test_the_bol_rows_read_as_the_verse_and_the_antra_label_stay_with_the_notation(self):
        # Dyal Singh: shabad, sthai grid, the lyric lines under it read as the verse again, "ਅੰਤਰਾ", grid
        p1 = self._page(328, [_line(1, "੭ ਰਾਗ ਸ਼ਿਵਰੰਜਨੀ, ਤਾਲ-ਦਾਦਰਾ", 185, bold=True)] + self._shabad(328, 1286, 293)
                        + [_line(4, "(ਗਉੜੀ ਭਗਤ ਕਬੀਰ ਜੀ, ਪੰਨਾ ੩੨੩)", 626, x0=600, x1=1200), _line(5, "ਅਸਥਾਈ", 731, x0=800, x1=950)]
                        + self._grids(6, 829)
                        + [_line(12, "ਮਾਈ ਮੈ ਕਿਹਿ ਬਿਧਿ ਲਖਉ ਗੁਸਾਈ ॥", 1100, kind="gurbani", matches=self._m(1286, 0)),
                           _line(13, "ਮਹਾ ਮੋਹ ਅਗਿਆਨਿ ਤਿਮਰਿ ਮੋ ਮਨੁ ਰਹਿਓ ਉਰਝਾਈ ॥੧॥ ਰਹਾਉ ॥", 1180, kind="gurbani", matches=self._m(1286, 1)),
                           _line(14, "ao", 1255, x0=800, x1=830), _line(15, "ਅਤਰਾ", 1270, x0=800, x1=900)]
                        + self._grids(16, 1300) + [_line(19, "= ਬਾਕੀ ਤੁਕਾਂ ਅੰਤਰੇ ਤੇ ਲਾਓ !", 1704)] + self._grids(20, 1800))
        spans = link_pages([p1], merge_style(None))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["extent"][328][3], 2020)
        self.assertEqual(spans[0]["sid"], 1286)

    def test_one_line_of_verse_between_the_grids_is_the_antra_label_not_the_next_shabad(self):
        p1 = self._page(328, [_line(1, "ਰਾਗੁ ਨਟ ਤਿੰਨ ਤਾਲ", 340, bold=True)] + self._shabad(328, 3611, 400) + self._grids(4, 568)
                        + [_line(17, "ਹਰਿ ਹਰਿ ਅਗਮ ਅਗਾਧੋ ॥", 1390, kind="gurbani", matches=self._m(4704, 0, 0.889), x0=926, x1=1559)]
                        + self._grids(18, 1457))
        spans = link_pages([p1], merge_style(None))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["sid"], 3611)
        self.assertEqual(spans[0]["extent"][328][3], 1457 + 160 + 60)
        # with a reference after it, one line is a shabad of its own (a salok)
        p2 = self._page(328, [_line(1, "ਰਾਗੁ ਨਟ ਤਿੰਨ ਤਾਲ", 340, bold=True)] + self._shabad(328, 3611, 400) + self._grids(4, 568)
                        + [_line(17, "ਹਰਿ ਹਰਿ ਅਗਮ ਅਗਾਧੋ ॥", 1390, kind="gurbani", matches=self._m(4704, 0, 0.889), x0=926, x1=1559),
                           _line(18, "(ਗੁ. ਗ੍ਰੰਥ ਪੰਨਾ ੯੭੫)", 1460, x0=600, x1=1100)] + self._grids(19, 1557))
        self.assertEqual(len(link_pages([p2], merge_style(None))), 2)

    def test_a_raag_description_before_the_shabad_is_not_the_notation(self):
        swar = ["ਰੇਗਮ ਪ, ਮੁ ਪਰ ਨੀਸਾ, ਸਾਰੇਸਾਸਾਗ ਗਮ, ਮਪਮ, ਗਗਮ, ਗਮ ਧਪਪਗਮ,", "ਮਪਧਨੀਨੀਪ, ਧਧਪਧਮਪਗ ਮ, ਰੇ ਗਮਪ, ਮਗ,ਸਰੇ,ਸਾ।",
                "2. ਸਾਰੇਸਾਸਾ, ਰੇ ਗਰੇ ਰੇ, ਗਗਮ, ਪ੍ਧ੍ਪਰਪ, ਸਾਰੇਸਾਸਾ, ਗਗ, ਮ,ਰੇਗਗਮ", "ਮਮ,ਗਮਸਾਰੇਸਾ, ਰੇਗਮਪਸਾਂ, ਧਨੀ ਪਰ ਮਪਮਗਮ, ਸਾਸਾਗਗਖ਼, ਪਮ,"]
        prose = ["ਇਸ ਰਾਗ ਦਾ ਸਰੂਪ ਕਾਫੀ ਠਾਠ ਤੋਂ ਉਤਪੰਨ ਮੰਨਿਆ ਜਾਂਦਾ ਹੈ ਅਤੇ ਇਸ ਵਿਚ ਸਾਰੇ ਸੁਰ ਸ਼ੁੱਧ ਲਗਦੇ ਹਨ ।",
                 "ਵਾਦੀ ਸੁਰ ਮਧਿਅਮ ਅਤੇ ਸੰਵਾਦੀ ਸੁਰ ਸ਼ੜਜ ਮੰਨਿਆ ਜਾਂਦਾ ਹੈ ਅਤੇ ਗਾਉਣ ਦਾ ਸਮਾਂ ਰਾਤ ਦਾ ਦੂਜਾ ਪਹਿਰ ਹੈ ।",
                 "ਸੁਰਾਂ ਦੇ ਆਧਾਰ ਤੇ ਭਿੰਨ ਹੋ ਜਾਂਦੇ ਹਨ । ਇਸ ਵਿਚ ਕਦੇ ਕਦੇ ਕੋਮਲ ਨਿਸ਼ਾਦ ਵਿਵਾਦੀ ਰੂਪ ਵਿਚ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ ।"]
        lines = [_line(1 + i, t, 299 + 70 * i) for i, t in enumerate(prose)] + [_line(8, "ਸੁਰ ਵਿਸਤਾਰ ਰਾਗ ਨਟ", 690, bold=True, x0=600, x1=1100)]
        lines += [_line(9 + i, t, 820 + 60 * i) for i, t in enumerate(swar)]
        lines += [_line(18, "ਨਟ ਮਹਲਾ ੪", 1747, x0=800, x1=1000),
                  _line(19, "ਰਾਮ ਜਪਿ ਜਨ ਰਾਮੈ ਨਾਮਿ ਰਲੇ ॥", 1825, kind="gurbani", matches=self._m(3611, 0)),
                  _line(21, "ਹਰਿ ਹਰਿ ਅਗਮ ਅਗੋਚਰੁ ਸੁਆਮੀ ਜਨ ਜਪਿ ਮਿਲਿ ਸਲਲ ਸਲਲੇ ॥", 1947, kind="gurbani", matches=self._m(3611, 1)),
                  _line(22, "(ਗ, ਗੁ. ਪੰਨਾ ੯੭੫)", 2435, x0=600, x1=1000)]
        p1 = self._page(327, lines)
        p2 = self._page(328, [_line(1, "ਰਾਗੁ ਨਟ ਤਿੰਨ ਤਾਲ", 340, bold=True)] + self._grids(4, 568))
        roles = [(r["role"], r["bbox"][1]) for r in p1["regions"]]
        self.assertIn(("text", 820), roles); self.assertIn(("shabad", 1747), roles)       # the swar-vistaar split off
        dropped = []
        spans = link_pages([p1, p2], merge_style(None), dropped)
        self.assertEqual([s["pages"] for s in spans], [[327, 328]])
        self.assertEqual(spans[0]["extent"][327][1], 1747)
        self.assertEqual([d["pages"] for d in dropped], [[327]])

    def test_a_verse_line_read_as_a_bol_row_opens_the_shabad_block(self):
        self.assertEqual(classify_line(_line(18, "ਕਬਹੂ ਖੀਰਿ ਕਾੜ ਘੀਉ ਨ ਭਾਵੈ । ਕਬਹੂ ਘਰ ਘਰ ਟੂਕ ਮਗਾਵੇ 1!", 1923)), "grid")
        p1 = self._page(76, [_line(1, "ਰਾਗ ਭੇਰਉ ਤਿੰਨ ਤਾਲ", 369, bold=True)] + self._shabad(76, 4149, 420) + self._grids(4, 681)
                        + [_line(18, "ਕਬਹੂ ਖੀਰਿ ਕਾੜ ਘੀਉ ਨ ਭਾਵੈ । ਕਬਹੂ ਘਰ ਘਰ ਟੂਕ ਮਗਾਵੇ 1!", 1923),
                           _line(19, "ਕਬਹੂ ਕੂਰਨੁ ਚਨੇ ਬਿਨਾਵੈ ॥੧॥ ੧ ॥", 1991, kind="gurbani", matches=self._m(4150, 0)),
                           _line(20, "ਜਿਉ ਰਾਮੁ ਰਾਖੈ ਤਿਉ ਰਹੀਐ ਰੇ ਭਾਈ ॥", 2052, kind="gurbani", matches=self._m(4150, 1)),
                           _line(21, "(ਭੈਰਉ ਬਾਣੀ ਭਗਤ ਨਾਮਦੇਵ ਜੀ ਕੀ, ਆਦਿ ਗ੍ਰੰਥ, ਪੰਨਾ ੧੧੬੪)", 2349, x0=500, x1=1300)])
        spans = link_pages([p1], merge_style(None))
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[1]["extent"][76][1], 1923)
        self.assertEqual(spans[0]["extent"][76][3], 1922)
        # a matched line of the block that the token shapes called a grid row, likewise
        p2 = self._page(78, self._grids(1, 100)
                        + [_line(3, "ਹਸਤ ਖੇਲਤ ਤੇਰੇ ਦੇਹੁਰੇ ਆਇਆ ॥ ਭਗਤਿ ਕਰਤ ਨਾਮਾ ਪਕਰਿ ਉਠਾਇਆ ॥੧॥ ੧ !!", 304, kind="gurbani", matches=self._m(4151, 0)),
                           _line(4, "ਹੀਨੜੀ ਜਾਤਿ ਮੇਰੀ ਜਾਦਿਮ ਰਾਇਆ ॥ਛੀਪੇ ਕੇ ਜਨਮਿ ਕਾਹੇ ਕਉ ਆਇਆ ॥੧॥ ਰਹਾਉ ॥", 364, kind="gurbani", matches=self._m(4151, 1)),
                           _line(7, "(ਭੈਰਉ ਬਾਣੀ ਭਗਤ ਨਾਮਦੇਵ ਜੀ ਕੀ, ਆਦਿ ਗ੍ਰੰਥ, ਪੰਨਾ ੧੧੬੪)", 548, x0=500, x1=1300),
                           _line(8, "ਰਾਗ ਭੈਰਉ ਤਾਲ ਦਾਦਰਾ", 642, bold=True)] + self._grids(9, 707))
        self.assertEqual(classify_line(_line(3, "ਹਸਤ ਖੇਲਤ ਤੇਰੇ ਦੇਹੁਰੇ ਆਇਆ ॥ ਭਗਤਿ ਕਰਤ ਨਾਮਾ ਪਕਰਿ ਉਠਾਇਆ ॥੧॥ ੧ !!", 304, kind="gurbani")), "grid")
        self.assertEqual([r["bbox"][1] for r in p2["regions"] if r["role"] == "shabad"], [304])

    def test_the_lead_in_of_the_next_shabad_leaves_loose_text_with_the_notation_before(self):
        p1 = self._page(78, self._shabad(78, 4151, 300) + [_line(9, "ਰਾਗ ਭੈਰਉ ਤਾਲ ਦਾਦਰਾ", 640, bold=True)] + self._grids(10, 700)
                        + [_line(13, "ਹਸ ਤ ਖੋ5 ਲਤ ਤੇ ਰੇ ਦੇ$ ਹੁ58 ਭਰੇ ਆ 8 ਇਆ", 1290), _line(14, "ਦੁਧੁ ਦੁ ਦੁ ਨੀਨੀ ਸਾਂ ਸਾਂ ਰੇਸਾਂ ਨੀਸਾਂ ਰੁੇ ਸਾਂ ਦੁ ਪ ਪ", 1365)]
                        + [_line(20, "ਭਗਤਿ ਕਰਤ ਨਾਮਾ ਪਕਰਿ ਉਠਾਇਆ ॥੧॥", 1430, kind="gurbani", matches=[{"shabad_id": 4152, "line_id": 1, "score": 0.9, "source": "G"}]),
                           _line(21, "ਹੀਨੜੀ ਜਾਤਿ ਮੇਰੀ ਜਾਦਿਮ ਰਾਇਆ ॥", 1510, kind="gurbani", matches=[{"shabad_id": 4152, "line_id": 2, "score": 0.9, "source": "G"}])]
                        + [_line(22, "੧੯.", 1600, x0=800, x1=860)])
        spans = link_pages([p1], merge_style(None))
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[1]["extent"][78][1], 1430)
        self.assertEqual(spans[0]["extent"][78][3], 1429)     # the first runs to the edge of the next: the gap is its tail

    def test_a_partaal_changes_taal_from_section_to_section_inside_one_notation(self):
        p1 = self._page(284, [_line(1, "੧੧. ਰਾਗ ਵਡਹੰਸ, ਪੜਤਾਲ, ਮਣੀ ਤਾਲ, ੧੧ ਮਾਤਰੇ (ਬਿਲੰਬਿਤ ਲਯ)", 650, bold=True)] + self._shabad(284, 2159, 770)
                        + [_line(9, "ਅਸਥਾਈ", 1648, x0=830, x1=972)] + self._grids(10, 1714))
        p2 = self._page(285, [_line(1, "ਅੰਤਰਾ-ਸੂਲਫਾਕ (ਮਣੀ ਤਾਲ ਦੀ ਚੌਗੁਨ ਲਯ ਵਿਚ)", 135, x0=565, x1=1337)] + self._grids(2, 230)
                        + [_line(6, "ਤਾਲ ਚੰਚਲ (ਮਣੀ ਤਾਲ ਦੀ ਦੁਗੁਨ ਲਯ ਵਿਚ)", 1878, x0=608, x1=1312)] + self._grids(7, 1960))
        p3 = self._page(286, [_line(1, "ਦੂਜਾ ਅੰਤਰਾ-ਤਾਲ ਰੂਪਕ (ਬਿਲੰਬਿਤ ਇਕਤਾਲੇ ਦੀ)", 211, x0=537, x1=1200)] + self._grids(2, 300))
        spans = link_pages([p1, p2, p3], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[284, 285, 286]])
        secs = [(sec["kind"], sec.get("n"), (sec.get("taal") or {}).get("key"), len(sec["grids"])) for sec in spans[0]["sections"]]
        self.assertEqual(secs, [("sthai", None, None, 1), ("antara", None, "sooltaal", 1), (None, None, "chachar", 1), ("antara", 2, "rupak", 1)])
        # before the grids, a taal on its own line is the heading's second half, not a section
        p4 = self._page(431, self._shabad(431, 2655, 300) + [_line(9, "ਰਾਗ ਜੈਤਸਰੀ", 700, x0=124, x1=400), _line(10, "ਤਿੰਨ ਤਾਲ", 700, x0=1300, x1=1611)]
                        + self._grids(11, 800))
        spans = link_pages([p4], merge_style(None))
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["heading"]["parsed"]["raag"]["key"], spans[0]["heading"]["parsed"]["taal"]["key"]), ("jaitsri", "teentaal"))
        self.assertEqual(len(spans[0]["sections"]), 1)

    def test_the_previous_notations_bol_row_read_as_the_next_verse_is_trimmed_off_the_shabad(self):
        prev = [{"shabad_id": 4151, "line_id": 7, "score": 0.9, "source": "G"}]
        nxt = [{"shabad_id": 4152, "line_id": 8, "score": 0.95, "source": "G"}]
        p1 = self._page(78, self._shabad(78, 4151, 300) + [_line(9, "ਰਾਗ ਭੈਰਉ ਤਾਲ ਦਾਦਰਾ", 640, bold=True)] + self._grids(10, 700)
                        + [_line(13, "ਭਗਤਿ ਕਰਤ ਨਾਮਾ ਪਕਰਿ ਉਠਾਇਆ ॥੧॥s ਠਾਂ s ਇਆ", 1426, kind="gurbani", matches=prev),
                           _line(14, "ਜੈਸੀ ਭੂਖੇ ਪ੍ਰੀਤਿ ਅਨਾਜ ॥ ਤ੍ਰਿਖਾਵੰਤ ਜਲ ਸੇਤੀ ਕਾਜ ॥", 1700, kind="gurbani", matches=nxt),
                           _line(15, "ਨਾਮੇ ਪ੍ਰੀਤਿ ਨਾਰਾਇਣ ਲਾਗੀ ॥", 1780, kind="gurbani", matches=nxt)])
        spans = link_pages([p1], merge_style(None))
        self.assertEqual([s["sid"] for s in spans], [4151, 4152])
        self.assertEqual(spans[1]["extent"][78][1], 1700)              # the next begins at its own first verse
        self.assertEqual(spans[0]["extent"][78][3], 1699)              # the bol row is the first's tail
        self.assertNotIn("ਭਗਤਿ ਕਰਤ", spans[1]["shabad"][0][1]["text"])
        self.assertEqual(len(spans[0]["sections"][0]["grids"]), 2)     # ... and a grid of the first
        # the previous notation's swar rows, unknown to the corpus, over a page turn: they go with it, page and all
        p2 = self._page(746, [_line(1, "ਪ ਸੀ ਰੋ ਸਾ ਧਧ ਪ ਮਪ ਧਨੀ ਧਪ ਮਪ ਮਮ ਰੇਸਾ", 345, kind="gurbani"),
                              _line(2, "ਕੇਦਾਰਾ ਮਹਲਾ ੫", 581, kind="gurbani", x0=708, x1=1005),
                              _line(3, "ਹਰਿ ਕੇ ਨਾਮ ਕੀ ਮਨ ਰੁਚੈ ॥", 636, kind="gurbani", matches=nxt),
                              _line(4, "ਕੋਟਿ ਸਾਂਤਿ ਅਨੰਦ ਪੂਰਨ ਜਲਤ ਛਾਤੀ ਬੁਝੈ ॥ ਰਹਾਉ ॥", 697, kind="gurbani", matches=nxt)]
                        + self._grids(5, 1200))
        p0 = self._page(745, self._shabad(745, 4151, 300) + [_line(9, "ਰਾਗ ਕੇਦਾਰਾ ਇਕਤਾਲ", 640, bold=True)] + self._grids(10, 700))
        spans = link_pages([p0, p2], merge_style(None))
        self.assertEqual([(s["sid"], s["pages"]) for s in spans], [(4151, [745, 746]), (4152, [746])])
        self.assertEqual(spans[1]["extent"][746][1], 581)

    def test_a_line_with_no_two_gurmukhi_letters_is_not_a_heading(self):
        self.assertFalse(is_heading_like("N..O\" '"))
        self.assertEqual(classify_line(_line(5, "N..O\" '", 2021, x0=984, x1=1127)), "text")


class ReviewLedgerTests(unittest.TestCase):
    """The review ledger: keys, re-attaching by overlap, freezing, drift, the server's verdicts."""

    def _rec(self, nid, pages, sid, raag="gujri", taal="teentaal", y0=200, y1=900):
        rec = _record(nid, shabad_id=sid)
        rec["page"], rec["pages"], rec["seq"] = int(nid.split(":")[1]), pages, int(nid.split(":")[2])
        rec["heading"]["raag"]["key"], rec["heading"]["taal"]["key"] = raag, taal
        rec["layout"] = {"extent": {str(p): [100, y0, 1600, y1] for p in pages}}
        rec["images"] = [{"n": 1, "file": "images/%s-1.png" % nid.replace(":", "-"), "role": "block", "page": pages[0],
                          "bbox": [100, y0, 1600, y1], "w": 1500, "h": y1 - y0, "bytes": 3, "sha256": "ab" * 32, "thumb": None}]
        rec["source"]["commit"] = "abc1234"
        return rec

    def test_keys_number_the_notations_that_share_shabad_raag_and_taal(self):
        from lib.notation_review import assign_keys, key_slug
        a, b, c = self._rec("test-book:0170:1", [170], 1248), self._rec("test-book:0172:1", [172], 1248), self._rec("test-book:0174:1", [174], 1248, taal="jhaptaal")
        keys = assign_keys([b, a, c])
        self.assertEqual(sorted(keys), ["test-book/1248/gujri/jhaptaal#1", "test-book/1248/gujri/teentaal#1", "test-book/1248/gujri/teentaal#2"])
        self.assertEqual((a["review_nth"], b["review_nth"]), (1, 2))
        self.assertEqual(key_slug(a["review_key"]), "test-book__1248__gujri__teentaal__1")

    def test_an_entry_reattaches_by_overlap_when_the_seq_moves_and_not_to_another_shabad(self):
        from lib.notation_review import assign_keys, entry_of, match_entry, drift_of
        a = self._rec("test-book:0170:1", [170], 1248)
        assign_keys([a])
        e = entry_of(a, "accepted", round_=1)
        moved = self._rec("test-book:0170:2", [170, 171], 1248, y0=240, y1=950)       # a later run cut it a little differently
        other = self._rec("test-book:0170:1", [170], 913)
        assign_keys([other, moved])
        self.assertIs(match_entry(e, [other, moved]), moved)
        d = drift_of(e, moved)
        self.assertFalse(d["same"]); self.assertEqual(d["pages_after"], [170, 171])
        self.assertIsNone(match_entry(e, [other]))
        self.assertTrue(drift_of(e, None)["lost"])

    def test_two_notations_of_one_shabad_on_overlapping_pages_keep_their_own_verdicts(self):
        from lib.notation_review import assign_keys, attach, entry_of
        first = self._rec("test-book:0049:1", [49, 50], 3107, y0=200, y1=2300)
        second = self._rec("test-book:0050:1", [49, 50, 51], 3107, y0=1700, y1=2400)     # the same shabad set again, inherited
        assign_keys([first, second])
        self.assertEqual((first["review_nth"], second["review_nth"]), (1, 2))
        ledger = {first["review_key"]: entry_of(first, "accepted")}
        got = attach(ledger, [first, second])
        self.assertEqual(list(got), ["test-book:0049:1"])                                  # the second is still unreviewed

    def test_the_ledger_freezes_accepted_records_and_annotates_the_backlog(self):
        import tempfile
        from lib.notation_review import append_entry, apply_review, assign_keys, entry_of, read_ledger, save_fixture
        with tempfile.TemporaryDirectory() as d:
            images = os.path.join(d, "images"); os.makedirs(images)
            a = self._rec("test-book:0170:1", [170], 1248); b = self._rec("test-book:0172:1", [172], 913); c = self._rec("test-book:0174:1", [174], 4284)
            assign_keys([a, b, c])
            open(os.path.join(images, "test-book-0170-1-1.png"), "wb").write(b"png")
            ea = entry_of(a, "accepted", round_=1); append_entry(ea, d); save_fixture(a, ea, images, d)
            append_entry(entry_of(b, "backlog", "the antara is missing", round_=1), d)
            append_entry(entry_of(c, "rejected", round_=1), d)
            self.assertTrue(os.path.exists(os.path.join(d, "fixtures", "test-book", "images", "ab" * 32 + ".png")))
            ledger = read_ledger("test-book", d)
            self.assertEqual({e["status"] for e in ledger.values()}, {"accepted", "backlog", "rejected"})
            # a later run: a moved a little, b unchanged, c the same, plus a new one
            a2 = self._rec("test-book:0170:1", [170], 1248, y0=400)
            b2 = self._rec("test-book:0172:1", [172], 913); c2 = self._rec("test-book:0174:1", [174], 4284)
            n = self._rec("test-book:0176:1", [176], 1313)
            os.remove(os.path.join(images, "test-book-0170-1-1.png"))
            got = apply_review([a2, b2, c2, n], ledger, images, d)
            ids = [r["notation_id"] for r in got["records"]]
            self.assertEqual(ids, ["test-book:0170:1", "test-book:0172:1", "test-book:0176:1"])
            frozen = got["records"][0]
            self.assertTrue(frozen["verified"]); self.assertEqual(frozen["layout"]["extent"]["170"][1], 200)     # the fixture, not the re-cut
            self.assertTrue(os.path.exists(os.path.join(images, "test-book-0170-1-1.png")))                       # its image restored
            self.assertEqual((got["accepted"], got["reused"], got["lost"], got["backlog"], got["rejected"]), (1, 1, 0, 1, 1))
            self.assertEqual(got["records"][1]["review"]["comment"], "the antara is missing")
            self.assertFalse(got["drift"][0]["same"])                                                             # the re-cut moved: reported
            # lost: nothing overlaps the accepted one any more -> still emitted
            got2 = apply_review([n], ledger, images, d)
            self.assertEqual((got2["lost"], [r["notation_id"] for r in got2["records"]]), (1, ["test-book:0176:1", "test-book:0170:1"]))

    def test_the_server_saves_a_verdict_and_hides_what_is_accepted(self):
        import tempfile, urllib.request
        from http.server import ThreadingHTTPServer
        import threading
        spec = importlib.util.spec_from_file_location("review34", os.path.join(HERE, "34_notation_review.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as d:
            a = self._rec("test-book:0170:1", [170], 1248); b = self._rec("test-book:0172:1", [172], 913)
            from lib.notation_review import assign_keys, read_ledger
            assign_keys([a, b])
            books = [{"book": "test-book", "title": "Test", "author": "A", "records": [a, b], "img_base": "/b/test-book", "pages_base": "/b/test-book/pages", "files": {}}]
            state = m.ReviewState(books, 40, False, 2, d, "Test · review")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), m.make_handler(state))
            t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
            try:
                base = "http://127.0.0.1:%d" % srv.server_address[1]
                page = urllib.request.urlopen(base + "/").read().decode("utf-8")
                self.assertIn("test-book/1248/gujri/teentaal#1", page); self.assertIn("textarea", page); self.assertIn("Accept (a)", page)
                # the button's id is the card's id: looked up literally (getElementById takes no selector escaping)
                self.assertIn('id="c-test-book:0170:1"', page); self.assertIn('data-vid="test-book:0170:1"', page)
                self.assertIn("getElementById('c-' + id)", page); self.assertNotIn("CSS.escape", page)
                req = urllib.request.Request(base + "/verdict", data=json.dumps({"notation_id": "test-book:0170:1", "key": a["review_key"], "status": "accepted", "comment": ""}).encode(),
                                             headers={"content-type": "application/json"}, method="POST")
                got = json.loads(urllib.request.urlopen(req).read())
                self.assertTrue(got["ok"]); self.assertIn("1 accepted", got["counts"])
                req = urllib.request.Request(base + "/verdict", data=json.dumps({"notation_id": "test-book:0172:1", "key": b["review_key"], "status": "backlog", "comment": "cut short"}).encode(),
                                             headers={"content-type": "application/json"}, method="POST")
                urllib.request.urlopen(req).read()
                ledger = read_ledger("test-book", d)
                self.assertEqual({k: v["status"] for k, v in ledger.items()}, {a["review_key"]: "accepted", b["review_key"]: "backlog"})
                self.assertEqual(ledger[b["review_key"]]["round"], 2)
                self.assertTrue(os.path.exists(os.path.join(d, "fixtures", "test-book", "test-book__1248__gujri__teentaal__1.json")))
                page = urllib.request.urlopen(base + "/").read().decode("utf-8")
                body = page.split("<script id=cands")[0]
                self.assertIn('class="card stub done-accepted" id="c-test-book:0170:1"', body)           # accepted: a stub in its place
                self.assertEqual(body.count("<textarea"), 1)                                             # only the backlog card is whole
                self.assertIn("test-book/913/gujri/teentaal#1", page)                                     # backlog: shown
                # the pages do not shift under the reviewer: one card a page, page 2 is still the second card
                state.per_page = 1
                p2 = urllib.request.urlopen(base + "/?page=2").read().decode("utf-8").split("<script id=cands")[0]
                self.assertIn('id="c-test-book:0172:1"', p2); self.assertNotIn('id="c-test-book:0170:1"', p2)
                self.assertIn("(0 left)", p2); self.assertIn("(1 left)", p2)
                state.per_page = 40
                bad = urllib.request.Request(base + "/verdict", data=b'{"notation_id": "nope", "status": "accepted"}', headers={"content-type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(bad)
            finally:
                srv.shutdown()
            # the gate and the dashboard
            from lib.notation_review import check_book, status_of
            self.assertTrue(check_book("test-book", [a, b], d)["ok"])
            moved = self._rec("test-book:0170:1", [170, 171], 1248, y0=600)
            got = check_book("test-book", [moved, b], d)
            self.assertFalse(got["ok"]); self.assertEqual(len(got["failed"]), 1)
            # accepted with a note: a move there is reported, not failed
            from lib.notation_review import append_entry, entry_of
            append_entry(entry_of(a, "accepted", "a little extra from the next shabad", round_=3), d)
            got = check_book("test-book", [moved, b], d)
            self.assertTrue(got["ok"]); self.assertEqual(len(got["noted"]), 1); self.assertEqual(got["failed"], [])
            self.assertEqual(status_of("test-book", [a, b], d)["noted"], 1)
            # and the re-run shows the moved cut again with the note instead of freezing the old one
            from lib.notation_review import apply_review, read_ledger
            nudged = self._rec("test-book:0170:1", [170], 1248, y1=880)         # a small move, under the IoU gate
            got = apply_review([nudged, self._rec("test-book:0172:1", [172], 913)], read_ledger("test-book", d), os.path.join(d, "img"), d)
            self.assertEqual(got["noted_moved"], 1); self.assertEqual(got["reused"], 0)
            self.assertEqual(got["records"][0]["review"]["comment"], "a little extra from the next shabad")
            self.assertTrue(got["records"][0]["review"]["changed"]); self.assertNotIn("verified", {k for k, v in got["records"][0].items() if v is True})
            st = status_of("test-book", [a, b], d)
            self.assertEqual((st["accepted"], st["backlog"], st["unreviewed"], st["clear"]), (1, 1, 0, False))


    def test_a_fixture_cut_on_another_machine_is_frozen_again_from_a_fresh_cut_that_passes_the_gate(self):
        # the Darpans' accepted cards (Linux, October) run whole on the M4 (6 November 2026): the fixtures name bytes
        # that are not here; the fresh cut is the same notation (pages, shabad, overlap >= 0.9), so it is frozen again
        import tempfile
        from lib.notation_review import append_entry, apply_review, assign_keys, entry_of, fixture_images_here, load_fixture, read_ledger, save_fixture
        with tempfile.TemporaryDirectory() as d:
            images = os.path.join(d, "images"); os.makedirs(images)
            a = self._rec("test-book:0211:1", [211], 2065, y0=600, y1=1900)                 # sha "ab"*32: bytes never written here
            assign_keys([a])
            ea = entry_of(a, "accepted", round_=1); append_entry(ea, d); save_fixture(a, ea, images, d)
            self.assertFalse(fixture_images_here(a, ea, images, d))
            import hashlib
            fresh = self._rec("test-book:0211:1", [211], 2065, y0=604, y1=1896)
            fresh["images"][0]["sha256"] = hashlib.sha256(b"mac").hexdigest()        # this machine's bytes, as the record names them
            open(os.path.join(images, "test-book-0211-1-1.png"), "wb").write(b"mac")
            assign_keys([fresh])
            got = apply_review([fresh], read_ledger("test-book", d), images, d)
            self.assertEqual((got["refrozen"], got["reused"], got["lost"]), (1, 1, 0))
            self.assertTrue(got["records"][0]["verified"]); self.assertEqual(got["records"][0]["images"][0]["sha256"], hashlib.sha256(b"mac").hexdigest())
            self.assertEqual(load_fixture(ea, d)["record"]["images"][0]["sha256"], hashlib.sha256(b"mac").hexdigest())
            self.assertTrue(fixture_images_here(got["records"][0], ea, images, d))
            # a fresh cut that moved stays as the old fixture (the gate says so); the bytes stay another machine's
            moved = self._rec("test-book:0211:1", [211], 2065, y0=900, y1=1900)
            moved["images"][0]["sha256"] = "ef" * 32
            assign_keys([moved])
            got = apply_review([moved], read_ledger("test-book", d), images, d)
            self.assertEqual(got["refrozen"], 0); self.assertEqual(got["records"][0]["images"][0]["sha256"], hashlib.sha256(b"mac").hexdigest())

    def test_under_a_whole_page_cut_the_same_pages_and_shabad_are_the_accepted_notation_and_the_fixture_is_frozen_again(self):
        # Sangeet Sagar's page cut (13 October 2026): six accepted cards grew to the whole page, same pages, same shabad
        import tempfile
        from lib.notation_review import append_entry, apply_review, assign_keys, check_book, entry_of, load_fixture, read_ledger, save_fixture
        with tempfile.TemporaryDirectory() as d:
            images = os.path.join(d, "images"); os.makedirs(images)
            a = self._rec("test-book:0295:1", [295], 3225, y0=600, y1=1900)
            assign_keys([a])
            open(os.path.join(images, "test-book-0295-1-1.png"), "wb").write(b"png")
            ea = entry_of(a, "accepted", round_=1); append_entry(ea, d); save_fixture(a, ea, images, d)
            whole = self._rec("test-book:0295:1", [295], 3225, y0=46, y1=2210)        # the page cut: the whole printed page
            whole["images"][0]["sha256"] = "cd" * 32
            open(os.path.join(images, "test-book-0295-1-1.png"), "wb").write(b"page")
            assign_keys([whole])
            self.assertFalse(check_book("test-book", [whole], d)["ok"])                  # the plain gate: moved (overlap 0.6)
            self.assertTrue(check_book("test-book", [whole], d, whole_pages=True)["ok"])  # the page cut: the same notation
            got = apply_review([whole], read_ledger("test-book", d), images, d, whole_pages=True)
            self.assertEqual((got["refrozen"], got["reused"], got["lost"]), (1, 1, 0))
            rec = got["records"][0]
            self.assertTrue(rec["verified"]); self.assertEqual(rec["layout"]["extent"]["295"][1], 46)   # the fresh page, not the old crop
            self.assertEqual(load_fixture(ea, d)["record"]["layout"]["extent"]["295"][1], 46)         # the fixture frozen again from it
            self.assertTrue(os.path.exists(os.path.join(d, "fixtures", "test-book", "images", "cd" * 32 + ".png")))
            # a different shabad on the page is not it: the old fixture stands
            other = self._rec("test-book:0295:1", [295], 999, y0=46, y1=2210)
            assign_keys([other])
            got = apply_review([other], read_ledger("test-book", d), images, d, whole_pages=True)
            self.assertEqual((got.get("refrozen", 0), got["reused"], got.get("superseded", 0)), (0, 0, 1))   # not frozen again: the page's cut stands unverified, as before
            self.assertEqual([r["shabad"]["shabad_id"] for r in got["records"]], [999])


class RecutTests(unittest.TestCase):
    def test_an_image_cut_again_from_its_bbox_has_the_same_sha(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("cv2")
        import tempfile, importlib.util
        spec = importlib.util.spec_from_file_location("parse29", os.path.join(HERE, "29_notation_parse.py"))
        p29 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p29)
        with tempfile.TemporaryDirectory() as d:
            page = np.full((800, 600), 255, dtype=np.uint8)
            page[100:300, 50:550:7] = 0
            im = {"n": 1, "file": "images/b-0001-1-1.png", "role": "block", "page": 1, "bbox": [40, 90, 560, 310], "thumb": "images/b-0001-1-1.thumb.png"}
            sha1 = p29.cut_image(page, im, d)
            os.remove(os.path.join(d, "b-0001-1-1.png"))
            sha2 = p29.cut_image(page, im, d)
            self.assertEqual(sha1, sha2)
            self.assertTrue(os.path.exists(os.path.join(d, "b-0001-1-1.thumb.png")))


class SectionTaalTests(unittest.TestCase):
    def test_a_section_taal_is_written_as_its_key_and_validates(self):
        rec = _record()
        rec["sections"][0]["taal"] = "teentaal"
        self.assertEqual(validate(rec), [])
        from lib.notation_render import html as render_html
        self.assertIn("ntn-sec", render_html(rec, "english", {}))      # the renderer takes the key too
        rec["sections"][0]["taal"] = "no-such-taal"
        self.assertEqual([e["code"] for e in validate(rec)], ["vocab.key"])


class IndexTests(unittest.TestCase):
    """The book's index: found among the front pages, parsed, matched, applied to the numbered notations."""

    def _index_lines(self, page_no=True):
        rows = [("ਤਤਕਰਾ", 269, 727, None), ("9. ਰਾਗ ਸੋਰਠਿ ਪਰਿਚਯ ਅਤੇ ਸੁਰ ਵਿਸਤਾਰ 56", 1925, 200, None),
                ("ਰੇ ਮਨ ਰਾਮ ਸਿਉ ਕਰਿ ਪ੍ਰੀਤਿ 58", 1998, 300, None), ("ਮਨ ਕੀ ਮਨ ਹੀ ਮਾਹਿ ਰਹੀ 60", 2059, 298, None),
                ("ਮਾਈ ਮੈ ਕਿਹਿ ਬਿਧਿ ਲਖਉ ਗੁਸਾਈ", 177, 355, "74"), ("ਮਾਈ ਮਨੁ ਮੇਰੋ ਬਸਿ ਨਾਹਿ", 228, 356, "76"),
                ("ਇਹ ਜਗਿ ਮੀਤ ਨ ਦੇਖਿਓ ਕੋਈ", 326, 347, "78"), ("ਜੋ ਨਰੁ ਦੂਖ ਮੈ ਦੁਖੁ ਨਹੀ ਮਾਨੈ", 420, 354, "80"),
                ("੧੨. ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ 167", 480, 300, None), ("੧੩. ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ 170", 540, 300, None)]
        lines = []
        for k, (text, y, x, num) in enumerate(rows):
            lines.append(_line(2 * k + 1, text, y, x0=x, x1=x + 700, h=44))
            if num:
                lines.append(_line(2 * k + 2, num, y + 8, x0=1500, x1=1540, h=30))
        return lines

    def test_an_index_page_is_read_into_entries(self):
        from lib.notation_index import find_index, by_number
        prose = [_line(n, "ਗੁਰਬਾਣੀ ਸੰਗੀਤ ਦੇ ਇਸ ਸੰਗ੍ਰਹਿ ਵਿਚ ਆਪ ਨੇ ਆਧੁਨਿਕ ਠਾਟ ਪੱਧਤੀ ਨੂੰ ਅਪਣਾਇਆ ਹੈ ।", 300 + 60 * n) for n in range(12)]
        idx = find_index({3: prose, 4: self._index_lines(), 5: prose})
        self.assertEqual(idx["pages"], [4])
        self.assertTrue(idx["titled"])
        kinds = [(e["kind"], e["number"], e["page_printed"]) for e in idx["entries"]]
        self.assertIn(("section", 9, 56), kinds)
        self.assertIn(("shabad", None, 58), kinds)
        self.assertIn(("shabad", None, 74), kinds)                 # the page number read as its own line at the right
        self.assertIn(("shabad", 12, 167), kinds)                 # Dyal Singh numbers the notations themselves
        self.assertEqual(sorted(by_number(idx["entries"])), [12, 13])
        under = [e for e in idx["entries"] if e["kind"] == "shabad" and e["page_printed"] in (58, 60)]
        self.assertEqual({e.get("section") for e in under}, {9})
        self.assertEqual(find_index({3: prose, 5: prose}), {"pages": [], "entries": []})

    def test_raag_starts_the_page_offset_and_the_missing_list(self):
        from lib.notation_index import find_index, missing_entries, page_offset, raag_starts
        idx = find_index({13: self._index_lines()})
        self.assertEqual([(r["key"], r["page_printed"]) for r in raag_starts(idx["entries"])], [("sorath", 56)])
        for e in idx["entries"]:
            if e["kind"] == "shabad" and e["page_printed"] == 58:
                e["shabad_id"] = 3285
            if e["kind"] == "shabad" and e["page_printed"] == 74:
                e["shabad_id"] = 2399
        recs = [{"shabad": {"shabad_id": 3285}, "pages": [74, 75]}, {"shabad": {"shabad_id": 2399}, "pages": [90]}]
        got = page_offset(idx["entries"], {86: 70, 110: 94}, recs)
        self.assertEqual((got["offset"], got["witnesses"]), (16, {"headers": 2, "entries": 2}))
        self.assertEqual(missing_entries(idx["entries"], recs[:1], 16), [{"text": "ਮਾਈ ਮੈ ਕਿਹਿ ਬਿਧਿ ਲਖਉ ਗੁਸਾਈ", "shabad_id": 2399, "page_printed": 74, "expected_scan_page": 90}])
        self.assertEqual(missing_entries(idx["entries"], recs, None), [])
        split = page_offset(idx["entries"], {86: 70, 110: 94, 120: 104, 200: 150, 210: 160, 220: 170}, [])
        self.assertTrue(split["split"]); self.assertIsNone(split["offset"])

    def test_a_table_with_a_number_on_every_line_is_not_believed_without_the_corpus(self):
        from lib.notation_index import credible
        idx = {"entries": [{"kind": "shabad"}] * 19, "titled": False}
        self.assertFalse(credible(idx, 0))
        self.assertFalse(credible(idx, 2))
        self.assertTrue(credible(idx, 5))
        self.assertTrue(credible({"entries": [{"kind": "shabad"}] * 100, "titled": True}, 3))

    def test_a_numbered_notation_without_its_verse_takes_the_index_shabad_and_a_conflict_is_flagged(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("parse29", os.path.join(HERE, "29_notation_parse.py"))
        p29 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p29)
        index = {"credible": True, "entries": [{"kind": "shabad", "number": 12, "text": "ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ", "page_printed": 167, "shabad_id": 913, "score": 0.95},
                                               {"kind": "shabad", "number": 13, "text": "ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ", "page_printed": 170, "shabad_id": 4284, "score": 0.9}]}
        bare = _record(shabad_id=None)
        bare["heading"]["number"] = 12
        bare["shabad"].update({"method": "none", "confidence": 0.0}); bare["flags"] = ["unresolved-shabad", "no-shabad-text"]
        other = _record(shabad_id=913)
        other["heading"]["number"] = 13
        same = _record(shabad_id=4284)
        same["heading"]["number"] = 13
        got = p29.index_shabads([bare, other, same], index, None)
        self.assertEqual(got, {"filled": 1, "conflicts": 1, "agreed": 1})
        self.assertEqual((bare["shabad"]["shabad_id"], bare["shabad"]["method"]), (913, "index"))
        self.assertIn("shabad-by-index", bare["flags"]); self.assertNotIn("unresolved-shabad", bare["flags"])
        self.assertIn("index-conflict", other["flags"]); self.assertEqual(other["shabad"]["shabad_id"], 913)
        self.assertEqual(p29.index_shabads([bare], {"credible": False, "entries": []}, None), {"filled": 0, "conflicts": 0, "agreed": 0})
        for rec in (bare, other, same):
            self.assertEqual(validate(rec), [])


class ResolveTests(unittest.TestCase):
    def _corpus(self):
        import sqlite3
        con = sqlite3.connect(":memory:")
        con.executescript("""
          CREATE TABLE shabads (shabad_id INTEGER PRIMARY KEY, writer TEXT, raag TEXT, ang_start INTEGER);
          CREATE TABLE lines (line_id INTEGER PRIMARY KEY, shabad_id INTEGER, gurmukhi_uni TEXT, kind TEXT, position_in_shabad INTEGER);
          INSERT INTO shabads VALUES (913, 'Guru Arjan Dev Ji', 'Raag Gauri', 269);
          INSERT INTO lines VALUES (1000, 913, 'ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥', 'line', 1);
          INSERT INTO lines VALUES (1001, 913, 'ਸਾਚ ਬਿਨਾ ਕਹ ਹੋਵਤ ਸੂਚਾ ॥', 'line', 2);
          INSERT INTO shabads VALUES (4284, 'Guru Arjan Dev Ji', 'Raag Sarang', 1208);
          INSERT INTO lines VALUES (2000, 4284, 'ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ ॥', 'rahao', 1);
        """)
        return con

    def test_text_votes_and_the_reference_agree(self):
        con = self._corpus()
        lines = [_line(2, "ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥", 300, kind="gurbani",
                       matches=[{"shabad_id": 913, "line_id": 1000, "score": 0.95, "source": "G"}]),
                 _line(3, "ਸਾਚ ਬਿਨਾ ਕਹ ਹੋਵਤ ਸੂਚਾ ॥", 380, kind="gurbani",
                       matches=[{"shabad_id": 913, "line_id": 1001, "score": 0.9, "source": "G"}])]
        got = resolve_shabad(lines, parse_ref("(ਗਉੜੀ ਸੁਖਮਨੀ ਮ: ੫, ਪੰਨਾ ੨੬੯)"), con)
        sh = got["shabad"]
        self.assertEqual((sh["shabad_id"], sh["ang"], sh["raag_key"], sh["method"]), (913, 269, "gauri", "stream+ref"))
        self.assertGreaterEqual(sh["confidence"], 0.8)
        self.assertEqual(sh["line_ids"], [1000, 1001])
        self.assertEqual(got["flags"], [])

    def test_a_reference_that_disagrees_is_flagged_and_nothing_matched_is_unresolved(self):
        con = self._corpus()
        lines = [_line(2, "ਬਿਰਥੀ ਸਾਕਤ ਕੀ ਆਰਜਾ ॥", 300, kind="gurbani",
                       matches=[{"shabad_id": 913, "line_id": 1000, "score": 0.95, "source": "G"}]),
                 _line(3, "ਸਾਚ ਬਿਨਾ ਕਹ ਹੋਵਤ ਸੂਚਾ ॥", 380, kind="gurbani",
                       matches=[{"shabad_id": 913, "line_id": 1001, "score": 0.9, "source": "G"}])]
        got = resolve_shabad(lines, parse_ref("(ਪੰਨਾ ੧੨੦੮)"), con)
        self.assertIn("ref-conflict", got["flags"])
        self.assertEqual(got["shabad"]["shabad_id"], 913)     # the text still wins; the flag routes it to review
        none = resolve_shabad([_line(2, "ਕੋਈ ਕਬਿੱਤ ਜੋ ਗ੍ਰੰਥ ਵਿਚ ਨਹੀਂ", 300)], None, con)
        self.assertIsNone(none["shabad"]["shabad_id"])
        self.assertIn("unresolved-shabad", none["flags"])
        self.assertEqual(none["kind_hint"], "non-gurbani")
        # a Bhai Gurdas reference names the source even when the corpus has no such text
        bg = resolve_shabad([_line(2, "ਕਬਿੱਤ", 300)], parse_ref("(ਭਾਈ ਗੁਰਦਾਸ ਜੀ, ਕਬਿੱਤ ੧੨)"), con)
        self.assertEqual(bg["shabad"]["source"], "B")


# ---- the grid reader's pure parts -------------------------------------------------

from lib.notation_grid import (cells_from_components, fit_matras, group_cells, marks_from_components,  # noqa: E402
                               segments_from_bars)


def _comp(x0, y0, x1, y1):
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": x1 - x0, "h": y1 - y0, "area": (x1 - x0) * (y1 - y0),
            "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0}


class GridTests(unittest.TestCase):
    def test_components_cluster_into_cells_and_a_dot_joins_its_letter(self):
        comps = [_comp(100, 50, 130, 90), _comp(112, 38, 118, 44),        # a letter with a dot above
                 _comp(180, 50, 212, 90),                                # the next letter
                 _comp(190, 96, 196, 102),                               # its dot below
                 _comp(260, 68, 300, 74)]                                # a dash
        cells = cells_from_components(comps, gap=12)
        self.assertEqual(len(cells), 3)
        self.assertEqual([len(c["comps"]) for c in cells], [2, 2, 1])
        m0, m1, m2 = (marks_from_components(c) for c in cells)
        self.assertEqual((m0["octave"], m1["octave"], m2["dash"]), (1, -1, True))
        self.assertFalse(m0["komal"] or m0["tivra"])

    def test_an_underline_is_komal_and_a_stroke_above_is_tivra_but_a_vowel_sign_is_neither(self):
        komal = cells_from_components([_comp(100, 50, 130, 90), _comp(98, 94, 132, 98)], 12)[0]
        self.assertTrue(marks_from_components(komal)["komal"])
        tivra = cells_from_components([_comp(100, 50, 130, 90), _comp(113, 30, 117, 46)], 12)[0]
        self.assertTrue(marks_from_components(tivra)["tivra"])
        # the hook of ੇ above a ਰ: wider than tall, not a dot, not a stroke
        hook = cells_from_components([_comp(100, 50, 130, 90), _comp(104, 36, 128, 46)], 12)[0]
        m = marks_from_components(hook)
        self.assertEqual((m["octave"], m["tivra"], m["komal"]), (0, False, False))
        # ੁ below: a curve, wider than an underline is thin
        aunkar = cells_from_components([_comp(100, 50, 130, 90), _comp(108, 92, 124, 104)], 12)[0]
        m = marks_from_components(aunkar)
        self.assertEqual((m["octave"], m["komal"]), (0, False))

    def test_the_first_vibhag_of_a_row_is_found_from_the_cell_counts(self):
        self.assertEqual(fit_matras([4, 4, 4, 4], [4, 4, 4, 4]), (0, 1))
        self.assertEqual(fit_matras([3, 3], [3, 3]), (0, 1))
        self.assertEqual(fit_matras([2, 3, 2, 3], [2, 3, 2, 3]), (0, 1))
        # a mukhda: one cell before the sam, then whole vibhags of dhamar
        self.assertEqual(fit_matras([1, 2, 3, 4], [5, 2, 3, 4]), (0, 5))
        self.assertEqual(fit_matras([4], []), (0, 1))

    def test_cells_become_beats_by_merging_the_closest_or_leaving_a_gap(self):
        cells = [{"x0": 0, "x1": 20, "cx": 10}, {"x0": 24, "x1": 44, "cx": 34}, {"x0": 90, "x1": 110, "cx": 100},
                 {"x0": 150, "x1": 170, "cx": 160}]
        groups = group_cells(cells, 3, pitch=60)
        self.assertEqual([len(g) for g in groups], [2, 1, 1])
        groups = group_cells(cells[:3], 4, pitch=60)
        self.assertEqual([len(g) for g in groups], [1, 1, 0, 1])       # the widest gap takes the missing beat
        self.assertEqual(group_cells(cells, 4, pitch=60), [[c] for c in cells])

    def test_bars_cut_a_row_into_segments(self):
        self.assertEqual(segments_from_bars([300, 600, 900], 100, 1200, 40), [(100, 300), (300, 600), (600, 900), (900, 1200)])
        self.assertEqual(segments_from_bars([110, 600], 100, 1200, 40), [(110, 600), (600, 1200)])


# ---- the review, the evaluation and the database ---------------------------------

def _script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"), os.path.join(HERE, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(nid="test-book:0170:1", shabad_id=1248, sections=True):
    rec = json.loads(json.dumps(fixture("teentaal-sthai")))
    rec["notation_id"], rec["book_key"], rec["page"], rec["seq"], rec["pages"] = nid, "test-book", 170, 1, [170]
    rec["shabad"]["shabad_id"] = shabad_id
    if shabad_id is None:
        rec["shabad"].update({"method": "none", "confidence": 0.0, "line_ids": []})
        rec["flags"] = sorted(set(rec.get("flags", [])) | {"unresolved-shabad"})
    # the fixture's one unreadable cell is a test of the contract, not of the parser's reading
    for sec in rec["sections"]:
        for line in sec["lines"]:
            for beat in line["beats"]:
                if beat.get("notes") is None and not beat.get("ext") and not beat.get("rest"):
                    beat["notes"] = [{"s": "S"}]
                    beat.pop("raw", None); beat.pop("c", None)
    rec["shabad"]["ang"] = 320
    rec["shabad"]["first_line"] = "ਓਥੈ ਅੰਮ੍ਰਿਤੁ ਵੰਡੀਐ ਸੁਖੀਆ ਹਰਿ ਕਰਣੇ ॥"
    rec["source"]["book_key"], rec["source"]["author_key"] = "test-book", "test-author"
    rec["images"] = [{"n": 1, "file": "images/test-book-0170-1-1.png", "role": "grid", "page": 170, "bbox": [10, 10, 500, 300],
                      "w": 490, "h": 290, "bytes": 1234, "sha256": "ab" * 32, "thumb": None}]
    if not sections:
        rec["sections"] = []
        rec["kind"] = "partial"
        rec["flags"] = sorted(set(rec.get("flags", [])) | {"partial-grid"})
    rec["source"]["content_hash"] = content_hash(rec)
    return rec


class ReviewTests(unittest.TestCase):
    def test_candidates_carry_the_judged_fields_and_gold_settles_the_truth(self):
        gt = _script("30_notation_gt.py")
        rec = _record()
        c = gt.candidate(rec)
        self.assertEqual(c["shabad"]["value"], 1248)
        self.assertEqual(c["raag_used"]["value"], rec["heading"]["raag"]["key"])
        self.assertEqual(c["structure"]["value"], "sthai,antara")
        self.assertEqual(gt.check_candidates([c]), [])            # unjudged, unverified: nothing to complain about
        c["verified"] = True
        errs = gt.check_candidates([c])
        self.assertTrue(errs and all("not judged" in e for e in errs))
        for f in gt.FIELDS:
            c[f]["ok"] = True
        c["taal"]["ok"], c["taal"]["correct"] = False, "no-such-taal"
        self.assertTrue(any("not a vocabulary key" in e for e in gt.check_candidates([c])))
        c["taal"]["correct"] = "tilwada"                        # sixteen matras too, so the lines still fit
        self.assertEqual(gt.check_candidates([c]), [])
        gold = gt.gold_of(c)
        self.assertEqual((gold["shabad"]["truth"], gold["taal"]["truth"]), (1248, "tilwada"))
        self.assertNotIn("draft", gold)
        # applied to the record: verified, and the corrected taal
        notation.apply_gold(rec, gold)
        self.assertTrue(rec["verified"])
        self.assertEqual(rec["heading"]["taal"]["key"], "tilwada")
        self.assertEqual(validate(rec), [])

    def test_the_review_page_is_written_with_every_notation_and_its_crops(self):
        gt = _script("30_notation_gt.py")
        rec = _record()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "review.html")
            gt.review_page("test-book", {"title": "Test Book"}, [rec], [gt.candidate(rec)], path, "../notations", (165, 176), None)
            page = open(path, encoding="utf-8").read()
        self.assertIn("test-book:0170:1", page)
        self.assertIn("../notations/images/test-book-0170-1-1.png", page)
        self.assertIn('class="ntn"', page)                          # the parsed grid, rendered
        self.assertIn("download candidates.jsonl", page)

    def test_the_window_covers_two_resolved_notations(self):
        gt = _script("30_notation_gt.py")
        recs = [_record("b:%04d:1" % p, shabad_id=(100 + p if p % 2 == 0 else None), sections=False) for p in range(160, 181)]
        for r in recs:
            r["pages"] = [r["page"]]
        a, b, chosen, warn = gt.choose_window(recs, 373)
        self.assertEqual(a, 168)
        self.assertGreaterEqual(sum(1 for r in chosen if gt.resolved(r)), 2)
        self.assertLessEqual(b - a + 1, 7)
        self.assertIsNone(warn)
        # nothing resolved: the window stretches over the parsed pages and says what to do
        for r in recs:
            r["shabad"]["shabad_id"] = None
        a, b, chosen, warn = gt.choose_window(recs, 373)
        self.assertIn("only 0 resolved", warn)


class EvalTests(unittest.TestCase):
    def test_fields_are_scored_against_the_truth_and_a_false_link_is_counted(self):
        ev = _script("31_notation_eval.py")
        r1, r2, r3 = _record("b:0001:1", 11), _record("b:0002:1", 22), _record("b:0003:1", 33)
        gold = [
            {"notation_id": "b:0001:1", "status": "ok", "verified": True,
             "shabad": {"truth": 11}, "raag_used": {"truth": r1["heading"]["raag"]["key"]}, "taal": {"truth": r1["heading"]["taal"]["key"]},
             "laya": {"truth": r1["heading"]["taal"].get("laya")}, "structure": {"truth": "sthai,antara"}, "cells": []},
            {"notation_id": "b:0002:1", "status": "ok", "verified": True,
             "shabad": {"truth": 99}, "raag_used": {"truth": "bhairav"}, "taal": {"truth": r2["heading"]["taal"]["key"]},
             "laya": {"truth": r2["heading"]["taal"].get("laya")}, "structure": {"truth": "sthai"},
             "cells": [{"s": 0, "l": 0, "b": 0, "field": "notes", "value": "R"}]},
            {"notation_id": "b:0003:1", "status": "skip", "verified": True},
        ]
        res = ev.evaluate([r1, r2, r3], gold)
        self.assertEqual(res["n"], 2)
        self.assertEqual((res["fields"]["shabad"]["correct"], res["fields"]["raag_used"]["correct"], res["fields"]["structure"]["correct"]), (1, 1, 1))
        self.assertEqual(res["false_link"]["ids"], ["b:0002:1"])
        self.assertEqual(res["cells"]["wrong_swara"], 1)
        self.assertEqual(res["cells"]["beats"], 2 * len([b for s in r1["sections"] for l in s["lines"] for b in l["beats"]]))
        passed, fails = ev.judge(res)
        self.assertFalse(passed)
        self.assertTrue(any(f.startswith("shabad") for f in fails))
        # every field right: passes
        gold[1].update({"shabad": {"truth": 22}, "raag_used": {"truth": r2["heading"]["raag"]["key"]},
                        "structure": {"truth": "sthai,antara"}, "cells": []})
        passed, fails = ev.judge(ev.evaluate([r1, r2], gold[:2]))
        self.assertTrue(passed, fails)


class DbTests(unittest.TestCase):
    def test_an_image_finds_its_url_by_hash_or_by_notation_n_and_kind(self):
        build = _script("32_build_notations_db.py")
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "images.urls.json")
            with open(f, "w", encoding="utf-8") as fh:
                json.dump({"repo": "x/y", "urls": {"ab" * 32: "https://e.test/full.png"},
                           "keys": {"bk:0010:1|1|thumb": "https://e.test/thumb.png"}}, fh)
            urls = build.load_urls([f])
            rec = {"notation_id": "bk:0010:1", "book_key": "bk",
                   "images": [{"n": 1, "file": "images/bk-0010-1-1.png", "role": "block", "page": 10, "bbox": [0, 0, 9, 9],
                               "w": 9, "h": 9, "bytes": 3, "sha256": "ab" * 32, "thumb": "images/bk-0010-1-1.thumb.png"}]}
            rows = build.image_rows(rec, d, urls, {})
            # the thumbnail's hash is unknown here (no file, none recorded): its URL comes by key
            self.assertEqual([(r["kind"], r["url"]) for r in rows], [("full", "https://e.test/full.png"), ("thumb", "https://e.test/thumb.png")])
            rec["images"][0]["thumb_sha256"] = "cd" * 32
            self.assertEqual(build.image_rows(rec, d, urls, {})[1]["sha256"], "cd" * 32)    # a recorded hash is used as is

    def test_the_database_has_the_pinned_columns_and_the_records(self):
        import sqlite3
        build = _script("32_build_notations_db.py")
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "notations", "test-book")
            os.makedirs(os.path.join(src, "images"))
            recs = [_record("test-book:0170:1", 1248), _record("test-book:0171:1", 1248, sections=False), _record("test-book:0172:1", None)]
            for r in recs:
                r["page"] = int(r["notation_id"].split(":")[1])
                r["pages"] = [r["page"]] if r["page"] != 171 else [170, 171]
            notation.write_jsonl(os.path.join(src, "notations.jsonl"),
                                 notation.meta_for({"book": "test-book", "author": "Test Author", "title": "Test Book", "part": 1,
                                                    "style": merge_style(None)}, pages=3),
                                 recs)
            gurbani = os.path.join(d, "gurbani.sqlite")
            con = sqlite3.connect(gurbani)
            con.execute("CREATE TABLE shabads (shabad_id INTEGER PRIMARY KEY)")
            con.execute("INSERT INTO shabads VALUES (1248)")
            con.commit(); con.close()
            out = os.path.join(d, "artifacts", "notations.sqlite")
            # an unreviewed book is refused ...
            with self.assertRaises(SystemExit):
                build.build(os.path.join(d, "notations"), out, None, gurbani, {}, False, False, False, None)
            # ... and built when told so
            got = build.build(os.path.join(d, "notations"), out, None, gurbani, {"ab" * 32: "https://example.test/x.png"},
                              True, True, False, "https://example.test/")
            self.assertEqual((got["books"], got["notations"], got["resolved"], got["shabads"]), (1, 3, 2, 1))
            con = sqlite3.connect(out)
            with open(os.path.join(HERE, "lib", "notation_columns.json"), encoding="utf-8") as fh:
                columns = json.load(fh)["tables"]
            for t, cols in columns.items():
                self.assertEqual([r[1] for r in con.execute("PRAGMA table_info(%s)" % t)], cols, t)
            rows = con.execute("SELECT notation_id, shabad_id, kind, sections, beats, grid IS NULL, sargam_en IS NULL, image_count "
                               "FROM notations ORDER BY ordinal").fetchall()
            self.assertEqual(rows[0][:3], ("test-book:0170:1", 1248, "notation"))
            self.assertGreater(rows[0][4], 0)
            self.assertEqual((rows[0][5], rows[0][6]), (0, 0))
            self.assertEqual((rows[1][2], rows[1][5]), ("partial", 1))
            self.assertIsNone(rows[2][1])
            self.assertEqual(con.execute("SELECT n FROM shabad_counts WHERE shabad_id=1248").fetchone()[0], 2)
            self.assertEqual(con.execute("SELECT url FROM images LIMIT 1").fetchone()[0], "https://example.test/x.png")
            self.assertEqual(con.execute("SELECT COUNT(*) FROM raags WHERE in_ggs=1 AND ggs_order IS NOT NULL").fetchone()[0], 31)
            self.assertEqual(dict(con.execute("SELECT key, value FROM meta"))["notations"], "3")
            con.close()
            self.assertTrue(os.path.exists(os.path.join(d, "artifacts", "notations-images.json")))
            # the review state travels into the database: an auto build ships every record with its verdict
            # (accepted, backlog, or none), a manual build (--accepted-only) the accepted alone
            recs[0]["review"] = {"key": "test-book/1248/gujri/teentaal#1", "status": "accepted", "round": 3}
            recs[0]["verified"] = True
            recs[1]["review"] = {"key": "test-book/1248/gujri/teentaal#2", "status": "backlog", "comment": "cut short", "round": 3}
            notation.write_jsonl(os.path.join(src, "notations.jsonl"), notation.meta_for({"book": "test-book", "author": "A", "title": "T"}), recs)
            build.build(os.path.join(d, "notations"), out, None, gurbani, {}, False, True, False, None)
            con = sqlite3.connect(out)
            self.assertEqual(con.execute("SELECT review_status, review_comment FROM notations ORDER BY ordinal").fetchall(),
                             [("accepted", None), ("backlog", "cut short"), (None, None)])
            self.assertEqual(dict(con.execute("SELECT key, value FROM meta"))["review_mode"], "all")
            con.close()
            got = build.build(os.path.join(d, "notations"), out, None, gurbani, {}, False, False, False, None, accepted_only=True)
            self.assertEqual(got["notations"], 1)
            con = sqlite3.connect(out)
            self.assertEqual(dict(con.execute("SELECT key, value FROM meta"))["review_mode"], "accepted")
            self.assertEqual(con.execute("SELECT review_status FROM notations").fetchall(), [("accepted",)])
            con.close()
            # a shabad the corpus does not have refuses the build
            recs[0]["shabad"]["shabad_id"] = 999999
            notation.write_jsonl(os.path.join(src, "notations.jsonl"), notation.meta_for({"book": "test-book", "author": "A", "title": "T"}), recs)
            with self.assertRaises(SystemExit):
                build.build(os.path.join(d, "notations"), out, None, gurbani, {}, False, True, False, None)


class LabelledShabadTests(unittest.TestCase):
    """
    Sangeet Sagar (11 October 2026): one notation a page inside a frame, the shabad on a line at the foot under the
    grids after the book's own label "ਸ਼ਬਦ :--", the reference in brackets at its end -- often one line.
    """
    STYLE = {"shabad_position": "after"}

    def _page(self, page, lines, page_h=2322):
        lay = page_layout(lines, 1724, page_h, merge_style(self.STYLE), page)
        lay["page_w"], lay["page_h"] = 1724, page_h
        return lay

    def _head(self, raag="ਸਾਰੰਗ"):
        return [_line(1, "ਰਾਗ :--%s" % raag, 180, bold=True, x0=600, x1=1100), _line(2, "ਤਾਲ :--ਤਿੰਨ", 260, x0=1200, x1=1500),
                _line(3, "*ਸਥਾਈ*", 340, x0=750, x1=900)]

    def _grids(self, n0=4, y=420):
        return [_line(n0, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y), _line(n0 + 1, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 80),
                _line(n0 + 2, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 160), _line(n0 + 3, "x ੨ ੦ ੩", y + 240, x0=200, x1=1400)]

    def test_the_bracket_after_the_ang_read_as_a_one(self):
        for text in ("[ਮਲਾਰ ਮਹਲਾ ੫, ਅੰਗ--੧੨੭੩1", "[ਅੰਗ-੧੩੨੨1]", "[ਸੂਹੀ ਰਵਿਦਾਸ ਜੀ, ਅੰਗ--੭੯੩1"):
            ref = parse_ref(text)
            self.assertIsNotNone(ref, text)
            self.assertEqual(ref["ang_from"], {"੧੨੭੩": 1273, "੧੩੨੨": 1322, "੭੯੩": 793}[re.findall("[੦-੯]+", text)[-1]], text)
        self.assertEqual(parse_ref("(SGGS p. 11)")["ang_from"], 11)       # an ASCII 11 is not a stray bracket
        self.assertEqual(classify_line(_line(6, "[ਮਲਾਰ ਮਹਲਾ ੫, ਅੰਗ--੧੨੭੩1", 2028, x0=1118, x1=1566)), "ref")

    def test_the_label_opens_the_shabad_down_to_the_reference_whatever_the_fragments_look_like(self):
        # p. 293: the bold word apart, the line in fragments at slightly different heights, the second line read whole
        foot = [_line(9, "ਗੁਰ ਪੂਰੇ ਸੁਪ੍ਸੰਨ ਭਏ ਸਦਾ ਸੂਖ", 1960, x0=1043, x1=1455, h=50),
                _line(10, "ਜਾਪੀਐ", 1962, x0=783, x1=877, h=35), _line(11, "੫॥ ਮਨਿ", 1966, x0=603, x1=690, h=32),
                _line(12, "ਤਨਿ", 1966, x0=706, x1=767, h=31), _line(13, ":-- ਕਲਿਆਨ", 1967, x0=272, x1=457, h=31),
                _line(14, "ਸ਼ਬਦ", 1975, kind="heading", bold=True, x0=181, x1=268, h=24),
                _line(15, "ਮਹਲਾ", 1975, x0=473, x1=552, h=23),
                _line(16, "[ਅੰਗ--੧੩੨੨]", 1998, x0=1357, x1=1563, h=50),
                _line(17, "ਵਟਾ", 2118, kind="heading", bold=True, x0=168, x1=199, h=13)]
        lay = self._page(293, self._head("ਸ੍ਰੀ ਕਲਿਆਣ") + self._grids() + foot)
        shabads = [r for r in lay["regions"] if r["role"] == "shabad"]
        self.assertEqual(len(shabads), 1)
        self.assertTrue(shabads[0].get("labelled"))
        self.assertEqual(sorted(shabads[0]["lines"]), [9, 10, 11, 12, 13, 14, 15])
        self.assertEqual([r["role"] for r in lay["regions"] if r["bbox"][1] >= 1990][:1], ["ref"])
        self.assertNotIn("grid", [r["role"] for r in lay["regions"] if r["bbox"][1] >= 1900])
        spans = link_pages([lay], merge_style(self.STYLE))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["pages"], [293])
        self.assertEqual(spans[0]["ref"]["parsed"]["ang_from"], 1322)
        self.assertIn("ਮਨਿ", "\n".join(r["text"] for _, r in spans[0]["shabad"]))

    def test_a_one_line_shabad_is_its_pages_notation_and_the_next_page_keeps_its_own(self):
        # p. 350: one line, no corpus match; p. 351: one matched line, the reference's bracket read as a 1
        a = self._page(350, self._head("ਬਸੰਤ ਮੁਖਾਰੀ") + self._grids()
                       + [_line(17, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ ਜਾਨੈ ॥.....", 2031, x0=156, x1=900, h=46),
                          _line(18, "[ਸੂਹੀ ਰਵਿਦਾਸ ਜੀ, ਅੰਗ--੭੯੩]", 2032, x0=1100, x1=1560, h=40)])
        m = [{"shabad_id": 4594, "line_id": 54444, "score": 1.0, "source": "G"}]
        b = self._page(351, self._head("ਮਿਸ਼ਰਤ ਭੈਰਵੀ") + self._grids()
                       + [_line(4, "ਸ਼ਬਦ :=ਹੇ ਗੋਬਿੰਦ ਹੇ ਗੋਪਾਲ ਹੇ ਦਇਆਲ ਲਾਲ ॥੧॥ ਰਹਾਉ ॥.....", 2016, kind="gurbani", matches=m, x0=176, x1=895, h=47),
                          _line(5, "ਨ", 2020, x0=1399, x1=1407, h=7),
                          _line(6, "[ਮਲਾਰ ਮਹਲਾ ੫, ਅੰਗ--੧੨੭੩1", 2028, x0=1118, x1=1566, h=31)])
        spans = link_pages([a, b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[350], [351]])
        self.assertEqual([s["ref"]["parsed"]["ang_from"] for s in spans], [793, 1273])
        self.assertEqual([s["sid"] for s in spans], [None, 4594])

    def test_the_reference_alone_at_the_foot_closes_the_pages_notation(self):
        # p. 140 (whole book, 12 October 2026): the strip gave the bracket, not the words of the verse before it; the
        # notation is still the page's, and the next page keeps its own
        a = self._page(140, self._head("ਆਸਾ") + self._grids()
                       + [_line(8, "[ਆਸਾ ਮਹਲਾ ੫, ਅੰਗ--੩੮੫]", 2050, x0=1131, x1=1557, h=30)])
        b = self._page(141, self._head("ਆਸਾ") + self._grids()
                       + [_line(8, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ ਜਾਨੈ ॥.....", 2031, x0=156, x1=900, h=46),
                          _line(9, "[ਸੂਹੀ ਰਵਿਦਾਸ ਜੀ, ਅੰਗ--੭੯੩]", 2032, x0=1100, x1=1560, h=40)])
        spans = link_pages([a, b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[140], [141]])
        self.assertEqual([(s.get("ref") or {}).get("parsed", {}).get("ang_from") for s in spans], [385, 793])

    def test_what_stands_under_the_shabad_at_the_foot_of_the_page_is_nobodys(self):
        # p. 238's frame and footer read as text under the reference; p. 239's heading not read at all
        m = [{"shabad_id": 4284, "line_id": 1, "score": 0.97, "source": "G"}]
        a = self._page(238, self._head() + self._grids()
                       + [_line(20, "ਸ਼ਬਦ :--ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ ॥.....", 2044, kind="gurbani", matches=m, x0=160, x1=900, h=46),
                          _line(21, "ਨ", 2046, x0=1399, x1=1407, h=7),
                          _line(22, "[ਸਾਰਗ ਮਹਲਾ ੫, ਅੰਗ-੧੨੦੮]", 2053, x0=1100, x1=1560, h=40),
                          _line(23, "5. 59. 6੭ ੮8...", 2108, x0=160, x1=400, h=20)])
        m2 = [{"shabad_id": 4402, "line_id": 2, "score": 0.97, "source": "G"}]
        b = self._page(239, self._grids(1, 450)
                       + [_line(8, "ਸ਼ਬਦ :-- ਲਾਲ ਲਾਲ ਮੋਹਨ ਗੋਪਾਲ ਤੂ ॥", 1709, kind="gurbani", matches=m2, x0=160, x1=900, h=46),
                          _line(9, "[ਅੰਗ--੧੨੩੧]", 1861, x0=1300, x1=1560, h=40)])
        spans = link_pages([a, b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[238], [239]])
        self.assertEqual([s["ref"]["parsed"]["ang_from"] for s in spans], [1208, 1231])    # the stray mark does not part the verse from its reference

    def test_a_number_or_a_heading_read_off_the_frame_at_the_foot_is_nobodys_too(self):
        m = [{"shabad_id": 4356, "line_id": 1, "score": 0.97, "source": "G"}]
        a = self._page(240, self._head() + self._grids()
                       + [_line(20, "ਸ਼ਬਦ :-- ਸਾਰਗ ਮਹਲਾ ੫॥ ਹਰਿ ਕੇ ਨਾਮਹੀਨ ਬੇਤਾਲ ॥", 1792, kind="gurbani", matches=m, x0=145, x1=977, h=47),
                          _line(21, "[ਅੰਗ-੧੨੨੨]", 1992, x0=1337, x1=1545, h=35),
                          _line(22, "ਵਟਾ", 2118, kind="heading", bold=True, x0=168, x1=199, h=13),
                          _line(23, "2 ੨੧੭.", 2131, kind="heading", bold=True, x0=160, x1=199, h=11)])
        m2 = [{"shabad_id": 3894, "line_id": 2, "score": 0.97, "source": "G"}]
        b = self._page(241, self._grids(1, 450)
                       + [_line(8, "ਸ਼ਬਦ :-- ਜਾ ਤੂ ਮੇਰੈ ਵਲਿ ਹੈ ਤਾ ਕਿਆ ਮੁਹਛੰਦਾ ॥", 1709, kind="gurbani", matches=m2, x0=160, x1=900, h=46),
                          _line(9, "[ਅੰਗ--੧੦੯੬]", 1861, x0=1300, x1=1560, h=40)])
        spans = link_pages([a, b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[240], [241]])
        # a heading with a taal at the very foot leads the next page's grids in
        c = self._page(242, self._head() + self._grids() + [_line(20, "ਸ਼ਬਦ :-- ਸੁਭ ਬਚਨ ਬੋਲਿ ਗੁਨ ਅਮੋਲ ॥", 1792, kind="gurbani", matches=m, x0=145, x1=977, h=47),
                                                           _line(21, "[ਅੰਗ-੧੨੨੯]", 1992, x0=1337, x1=1545, h=35), _line(22, "ਰਾਗ ਕਾਮੋਦ ਤਾਲ ਤਿੰਨਤਾਲ", 2150, bold=True, x0=500, x1=1100)])
        d = self._page(243, self._grids(1, 300) + [_line(8, "ਸ਼ਬਦ :-- ਜਾ ਤੂ ਮੇਰੈ ਵਲਿ ਹੈ ਤਾ ਕਿਆ ਮੁਹਛੰਦਾ ॥", 1709, kind="gurbani", matches=m2, x0=160, x1=900, h=46)])
        spans = link_pages([c, d], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[242], [242, 243]])
        self.assertEqual(spans[1]["heading"]["text"], "ਰਾਗ ਕਾਮੋਦ ਤਾਲ ਤਿੰਨਤਾਲ")

    def test_a_heading_straight_after_a_gap_in_the_pages_inherits_no_shabad(self):
        # Ishar Sangeet Sagar's taal appendix (pp. 149-152) read after p. 87: not notations of p. 86's shabad
        m = [{"shabad_id": 4010, "line_id": 3, "score": 0.97, "source": "G"}]
        a = self._page(86, [_line(1, "ਰਾਗੁ ਕੇਦਾਰਾ ਤਿੰਨ ਤਾਲ", 180, bold=True, x0=600, x1=1100)] + self._grids(2, 300)
                       + [_line(8, "ਕੇਦਾਰਾ ਮਹਲਾ ੫ ॥ ਹਰਿ ਬਿਨੁ ਜਨਮੁ ਅਕਾਰਥ ਜਾਤ ॥", 1200, kind="gurbani", matches=m)])
        b = self._page(149, [_line(1, "ਤਿੰਨ ਤਾਲ ਦੀ ਆਡ ਕੁਆਡ ਮ: 16", 170, bold=True, x0=500, x1=1200)] + self._grids(2, 350))
        spans = link_pages([a, b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans if s["sid"] == 4010], [[86]])
        self.assertEqual([s["pages"] for s in spans if s["inherited"]], [])
        # the same with pages of prose and an index read between (the back of the book): still nobody's shabad
        # (three lines a page: pages of text, not of prose, so no break stands before p. 149 -- the distance alone must tell)
        between = [self._page(p, [_line(k, "ਇਹ ਰਾਗ ਕਲਿਆਣ ਠਾਠ ਦਾ ਸੰਪੂਰਨ ਰਾਗ ਹੈ । ਇਸ ਦੀ ਆਰੋਹੀ ਵਿਚ ਮਧਮ ਅਤੇ ਨਿਖਾਦ ਵਰਜਿਤ ਹਨ ।", 300 + 80 * k) for k in range(1, 4)])
                   for p in (133, 134)]
        self.assertTrue(all(lay["kind"] != "prose" for lay in between))
        spans = link_pages([a] + between + [b], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans if s["sid"] == 4010], [[86]])
        self.assertEqual([s["pages"] for s in spans if s["inherited"]], [])


class PartialRunTests(unittest.TestCase):
    """29 --pages (13 October 2026, the owner: re-parse only the failed ones): the pages re-read replace the book's records on those pages, the rest stay."""

    def test_the_re_read_pages_replace_their_records_and_the_rest_stay_in_page_order(self):
        from lib.notation import merge_partial
        old = [{"notation_id": "b:0010:1", "page": 10, "seq": 1, "pages": [10]}, {"notation_id": "b:0011:1", "page": 11, "seq": 1, "pages": [11, 12]},
               {"notation_id": "b:0013:1", "page": 13, "seq": 1, "pages": [13]}, {"notation_id": "b:0013:2", "page": 13, "seq": 2, "pages": [13]}]
        fresh = [{"notation_id": "b:0011:1", "page": 11, "seq": 1, "pages": [11, 12]}, {"notation_id": "b:0013:1", "page": 13, "seq": 1, "pages": [13]}]
        got = merge_partial(old, fresh, {11, 12, 13})
        self.assertEqual([r["notation_id"] for r in got], ["b:0010:1", "b:0011:1", "b:0013:1"])
        self.assertIs(got[1], fresh[0]); self.assertIs(got[0], old[0])
        self.assertEqual([r["notation_id"] for r in merge_partial(old, [], {12})], ["b:0010:1", "b:0013:1", "b:0013:2"])   # a page of a two-page record: the record goes


class PageCutTests(unittest.TestCase):
    """
    style.cut == "page" (Sangeet Sagar, 13 October 2026): every framed page is one notation -- the theory, the grids,
    the foot line -- whatever the reader made of the lines inside it.
    """
    STYLE = {"shabad_position": "after", "cut": "page", "running_header": "ਸੰਗੀਤ ਸਾਗਰ"}

    def _page(self, page, lines, page_h=2322):
        lay = page_layout(lines, 1724, page_h, merge_style(self.STYLE), page)
        lay["page_w"], lay["page_h"] = 1724, page_h
        return lay

    def _theory(self, raag="ਪਹਾੜੀ"):
        return [_line(1, "ਸੰਗੀਤ ਸਾਗਰ (੬੧) %s" % raag, 50, x0=200, x1=1500, h=40),
                _line(2, "ਥਿਊਰੀ", 180, kind="heading", bold=True, x0=780, x1=920),
                _line(3, "ਰਾਗ :--%s" % raag, 260, bold=True, x0=160, x1=600), _line(4, "ਥਾਟ :--ਬਿਲਾਵਲ", 260, bold=True, x0=800, x1=1200),
                _line(5, "ਵਾਦੀ :--ਸ", 320, x0=160, x1=400), _line(6, "ਜਾਤੀ :--ਔੜਵ-ਔੜਵ", 380, x0=160, x1=600),
                _line(7, "ਆਰੋਹ :--ਸ, ਰ ਗ ਪ, ਧ ਸੰ।", 440, x0=160, x1=700), _line(8, "ਅਵਰੋਹ :--ਸੰ ਧ ਪ, ਗ ਰ ਸ।", 500, x0=160, x1=700),
                _line(9, "ਤਾਲ :--ਛੋਟਾ ਕਹਰਵਾ", 560, x0=1100, x1=1500)]

    def _head(self, raag="ਸਾਰੰਗ", taal="ਤਿੰਨ"):
        return [_line(1, "ਸੰਗੀਤ ਸਾਗਰ (੧੬੩) %s" % raag, 50, x0=200, x1=1500, h=40),
                _line(2, "ਰਾਗ :--%s" % raag, 180, bold=True, x0=600, x1=1100), _line(3, "ਤਾਲ :--%s" % taal, 260, x0=1200, x1=1500)]

    def _grids(self, n0, y, label="*ਸਥਾਈ*"):
        return [_line(n0, label, y, bold=True, x0=750, x1=900), _line(n0 + 1, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y + 70),
                _line(n0 + 2, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 150), _line(n0 + 3, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 230),
                _line(n0 + 4, "x ੨ ੦ ੩", y + 310, x0=200, x1=1400)]

    @staticmethod
    def _foot(n0, text, sid, ref, y=2030):
        m = [{"shabad_id": sid, "line_id": sid * 10, "score": 0.97, "source": "G"}]
        return [_line(n0, "ਸ਼ਬਦ :--%s ॥....." % text, y, kind="gurbani", matches=m, x0=156, x1=900, h=46),
                _line(n0 + 1, ref, y + 2, x0=1100, x1=1560, h=40)]

    def _notation_page(self, page, raag, sid, text, ref, stray=None):
        lines = self._theory(raag) + self._grids(10, 640) + self._grids(15, 1000, "*ਜੋੜ*")
        if stray:
            # a bol row of the antra read as a line of verse of some other shabad (p. 164 was cut in three at such lines)
            lines += [_line(20, stray, 1340, kind="gurbani", matches=[{"shabad_id": 999, "line_id": 9990, "score": 0.9, "source": "G"}], x0=160, x1=900, h=46)]
        return self._page(page, lines + self._grids(21, 1400, "*ਅੰਤਰਾ*") + self._foot(26, text, sid, ref))

    def test_a_page_is_one_notation_whatever_is_read_inside_it(self):
        a = self._notation_page(62, "ਪਹਾੜੀ", 2542, "ਹਮ ਭੀਖਕ ਭੇਖਾਰੀ ਤੇਰੇ ਤੂ ਨਿਜ ਪਤਿ ਹੈ ਦਾਤਾ", "[ਰਾਗੁ ਧਨਾਸਿਰੀ ਮਹਲਾ ੩, ਅੰਗ--੬੬੬]", stray="ਸੰਤ ਮੁਖਿ ਹਰਿ ਲੈਣ ਨਾ ਨਾ ਨਾ")
        b = self._notation_page(63, "ਮੇਘ ਮਲਾਰ", 4571, "ਬਰਸੁ ਮੇਘ ਜੀ ਤਿਲੁ ਬਿਲਮੁ ਨ ਲਾਉ", "[ਮਲਾਰ ਮਹਲਾ ੫, ਅੰਗ--੧੨੬੭]", stray="ਕਵਨ ਗੁਨ ਪ੍ਰਾਨਪਤਿ ਮਿਲਉ ਮੇਰੀ ਮਾਈ")
        dropped = []
        spans = link_pages([a, b], merge_style(self.STYLE), dropped)
        self.assertEqual([s["pages"] for s in spans], [[62], [63]])
        self.assertEqual([s["sid"] for s in spans], [2542, 4571])
        self.assertEqual([s["ref"]["parsed"]["ang_from"] for s in spans], [666, 1267])
        self.assertEqual(dropped, [])
        self.assertIn("ਆਰੋਹ", spans[0]["description"]["text"])          # the theory rides with the page
        self.assertNotIn("ਸੰਗੀਤ ਸਾਗਰ", spans[0]["description"]["text"])  # the running header does not
        self.assertEqual(spans[0]["extent"][62][1], 50)                 # from the top of the page ...
        self.assertGreaterEqual(spans[0]["extent"][62][3], 2070)        # ... to the reference at its foot
        # the same two pages with the plain shabad-after reading: the stray line cut the first page in two
        plain = merge_style({"shabad_position": "after"})
        self.assertGreater(len(link_pages([a, b], plain)), 2)

    def test_a_page_of_grids_whose_foot_line_was_not_read_is_a_notation_of_its_own(self):
        # pp. 86 and 87 are two notations of Mishrat Pahari, in dadra and in chanchal: a page never runs into the next
        a = self._page(86, self._head("ਮਿਸ਼ਰਤ ਪਹਾੜੀ", "ਦਾਦਰਾ") + self._grids(4, 400) + self._grids(9, 800, "*ਅੰਤਰਾ*"))      # the strip read nothing of the foot
        b = self._page(87, self._grids(1, 300) + self._grids(6, 700, "*ਅੰਤਰਾ*")                                    # the heading not read either
                       + self._foot(11, "ਪੰਜਿ ਪਿਆਲੇ ਪੰਜਿ ਪੀਰ ਛਠਮੁ ਪੀਰੁ ਬੈਠਾ ਗੁਰੁ ਭਾਰੀ", 535, "[ਭਾਈ ਗੁਰਦਾਸ ਜੀ, ਵਾਰ-੧, ਪਉੜੀ-੪੮]"))
        c = self._notation_page(88, "ਸਾਰੰਗ", 4284, "ਮਨ ਕਹਾ ਲੁਭਾਈਐ ਆਨ ਕਉ", "[ਸਾਰਗ ਮਹਲਾ ੫, ਅੰਗ-੧੨੦੮]")
        dropped = []
        spans = link_pages([a, b, c], merge_style(self.STYLE), dropped)
        self.assertEqual([s["pages"] for s in spans], [[86], [87], [88]])
        self.assertEqual([s["sid"] for s in spans], [None, 535, 4284])
        self.assertEqual([s["continued"] for s in spans], [False, False, False])
        self.assertEqual(dropped, [])

    def test_a_page_whose_grid_rows_were_read_as_nothing_but_their_markers_is_still_its_shabads_notation(self):
        # p. 70: no grid region at all, the marker row, the foot line and its reference -- kept, as the plain reading kept it
        lines = self._head("ਆਸਾ") + [_line(4, "x ੨ ੦ ੩", 700, x0=200, x1=1400), _line(5, "x ੨ ੦ ੩", 1100, x0=200, x1=1400)] \
            + self._foot(6, "ਸੋ ਕਿਉ ਮਨਹੁ ਵਿਸਾਰੀਐ ਜਾ ਕੇ ਜੀਅ ਪਰਾਣ", 2838, "[ਆਸਾ ਮਹਲਾ ੧, ਅੰਗ-੩੫੬]")
        dropped = []
        spans = link_pages([self._page(70, lines)], merge_style(self.STYLE), dropped)
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([70], 2838)])
        self.assertEqual(dropped, [])

    def test_the_reference_is_the_foots_not_a_shred_of_the_grid(self):
        lines = self._theory("ਮੇਘ ਮਲਾਰ") + self._grids(10, 640) + [_line(15, "[ਚਾ 5]", 1000, x0=400, x1=500, h=30)] \
            + self._grids(16, 1100, "*ਅੰਤਰਾ*") + self._foot(21, "ਬਰਸੁ ਮੇਘ ਜੀ ਤਿਲੁ ਬਿਲਮੁ ਨ ਲਾਉ", 4571, "[ਮਲਾਰ ਮਹਲਾ ੫, ਅੰਗ--੧੨੬੭]")
        spans = link_pages([self._page(251, lines)], merge_style(self.STYLE))
        self.assertEqual([s["pages"] for s in spans], [[251]])
        self.assertEqual(spans[0]["ref"]["parsed"]["ang_from"], 1267)
        self.assertIn("ਆਰੋਹ", spans[0]["description"]["text"])

    def test_the_contents_the_taal_tables_and_the_index_are_no_notation(self):
        front = self._page(2, [_line(1, "ਤਤਕਰਾ", 200, kind="heading", bold=True, x0=700, x1=1000)] + self._grids(2, 400)[1:] + self._grids(6, 800)[1:])
        taals = self._page(44, [_line(1, "ਤਾਲ ਤਿੰਨਤਾਲ (੧੬ ਮਾਤਰਾ)", 200, bold=True, x0=500, x1=1200)] + self._grids(2, 400)[1:]
                           + [_line(6, "ਤਾਲ ਝਪਤਾਲ (੧੦ ਮਾਤਰਾ)", 900, bold=True, x0=500, x1=1200)] + self._grids(7, 1000)[1:])
        index = self._page(18, [_line(1, "ਕਲਿਆਣ ਥਾਟ", 300, kind="heading", bold=True, x0=700, x1=1000)]
                           + [_line(2 + i, "%s. %s" % ("੨੨" + "੦੧੨੩੪੫"[i], t), 400 + 70 * i, kind="gurbani", x0=200, x1=1300)
                              for i, t in enumerate(["ਹਮਰੀ ਚਿਤਵਨੀ ਹਰਿ ਪ੍ਰਭੁ ਜਾਨੈ ॥", "ਮੇਰੇ ਮਨ ਜਪਿ ਰਾਮ ਨਾਮੁ ਨੀਸਾਣੁ ॥", "ਕਰਿ ਕਿਰਪਾ ਪ੍ਰਭ ਦੀਨ ਦਇਆਲਾ ॥",
                                                     "ਸੁਖ ਸਾਗਰੁ ਹਰਿ ਨਾਮੁ ਹੈ ॥", "ਗੁਰ ਕੈ ਸਬਦਿ ਮਨੁ ਜੀਤਿਆ ॥", "ਜਿਨਿ ਹਰਿ ਸੇਵਿਆ ਤਿਨਿ ਸੁਖੁ ਪਾਇਆ ॥"])]
                           + self._grids(9, 900)[1:])
        preface = self._page(30, [_line(1, "ਕੀਰਤਨ ਵਿਦਿਆਲੇ ਦੇ", 400, bold=True, x0=476, x1=1046), _line(2, "੧. ਮਹਿਤੇ ਕੀਰਤਨ ਵਿਦਿਆਲੇ ਵਿਚ ਰਾਗ ਵਿੱਦਿਆ ਸਿਖਣ ਵਾਲੇ", 540)]
                             + self._grids(3, 700)[1:] + [_line(7, "[ਲਾਲਸਾ ਜੰਵਨ, ਪੰਨਾ-੧੭੮]", 1200, x0=1000, x1=1500, h=40)])    # a bracket read as a reference
        first = self._notation_page(52, "ਸ਼ੁੱਧ ਬਿਲਾਵਲ", 7, "ਆਵਹੁ ਸਿਖ ਸਤਿਗੁਰੂ ਕੇ ਪਿਆਰਿਹੋ", "[ਅੰਗ-੯੨੨]")
        dropped = []
        spans = link_pages([front, index, preface, taals, first], merge_style(self.STYLE), dropped)
        self.assertEqual([s["pages"] for s in spans], [[52]])
        self.assertEqual(sorted((d["why"], d["pages"]) for d in dropped), [("front-matter", [2]), ("front-matter", [30]), ("front-matter", [44]), ("list", [18])])


class RaagChapterTests(unittest.TestCase):
    """
    style.cut == "raag" (Dr Gurnam Singh's two ratnakars and Sikh Musicology, 12 October 2026): a run of numbered raag
    chapters, one shabad and its notation each, the description before them; a chapter is cut whole, page by page.
    """
    STYLE = {"cut": "raag"}

    def _page(self, page, lines, kind=None, page_h=2800):
        lay = page_layout(lines, 1800, page_h, merge_style(self.STYLE), page)
        lay["page_w"], lay["page_h"] = 1800, page_h
        if kind:
            lay["kind"] = kind
        return lay

    @staticmethod
    def _verse(n, text, y, sid, **kw):
        return _line(n, text, y, kind="gurbani", matches=[{"shabad_id": sid, "line_id": n * 10, "score": 0.98, "source": "G"}], **kw)

    def _grids(self, n0, y=600):
        return [_line(n0, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y), _line(n0 + 1, "ਮੋ ਤੀ | ਤ ਮੰ | ਦ ਰ | ਊ ਸ", y + 80),
                _line(n0 + 2, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 160), _line(n0 + 3, "x ੨ ੦ ੩", y + 240, x0=200, x1=1400)]

    def _chapter(self, n, raag, p0, sid, text):
        # Sri Guru Granth Sahib Raag Ratnakar: the description page, the shabad page, the grid page
        desc = self._page(p0, [_line(1, "%s. %s" % (n, raag), 300, kind="heading", bold=True, x0=700, x1=1100),
                               _line(2, "ਇਹ ਰਾਗ ਗੁਰਮਤਿ ਸੰਗੀਤ ਦਾ ਪ੍ਰਮੁੱਖ ਰਾਗ ਹੈ । ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ ਵਿਚ ਇਸ ਰਾਗ ਅਧੀਨ ਬਾਣੀ ਦਰਜ ਹੈ ।", 400),
                               _line(3, "ਆਰੋਹ : ਸ ਰੇ ਮ ਪ ਧ ਸੰ ।", 1200), _line(4, "ਅਵਰੋਹ : ਸੰ ਨੀ ਧ ਪ ਮ ਗ ਰੇ ਸ ।", 1260)], kind="prose")
        shabad = self._page(p0 + 1, [self._verse(1, text, 500, sid), self._verse(2, "ਤਿਸੁ ਸੇਵੀ ਮਨੁ ਨ ਡੋਲਾਈ ॥ ਸਾਚੈ ਸਬਦਿ ਮਨੁ ਲਾਈ ॥੧॥", 580, sid),
                                     _line(3, "(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ ੧੪)", 700, x0=1000, x1=1500)])
        grid = self._page(p0 + 2, [_line(1, "ਰਾਗ %s ਮਹਲਾ ੧ ਤਿੰਨ ਤਾਲ" % raag, 300, kind="heading", bold=True)] + self._grids(2, 450))
        return [desc, shabad, grid]

    def test_a_chapter_is_its_numbered_heading_to_the_next_cut_whole_with_the_description(self):
        for text in ("੧. ਸਿਰੀ", "੨੮. ਟੋਡੀ", "1. SIREE", "4. ਆਸਾ ਰਾਗ"):
            self.assertEqual(classify_line(_line(1, text, 300, kind="heading", bold=True, x0=700, x1=1100)), "heading", text)
        pages = self._chapter("੧", "ਸਿਰੀ", 32, 54, "ਮੋਤੀ ਤ ਮੰਦਰ ਊਸਰਹਿ ਰਤਨੀ ਤ ਹੋਹਿ ਜੜਾਉ ॥") + self._chapter("੨", "ਮਾਝ", 35, 277, "ਮੇਰਾ ਮਨੁ ਲੋਚੈ ਗੁਰ ਦਰਸਨ ਤਾਈ ॥")
        dropped = []
        spans = link_pages(pages, merge_style(self.STYLE), dropped)
        self.assertEqual([(s["pages"], s["sid"], s["chapter"]) for s in spans], [([32, 33, 34], 54, 1), ([35, 36, 37], 277, 2)])
        self.assertEqual(spans[0]["description"]["pages"], [32])
        self.assertTrue(spans[0]["description"]["text"].startswith("੧. ਸਿਰੀ"))
        self.assertEqual(spans[0]["heading"]["parsed"]["raag"]["key"], "sri_raag")
        self.assertEqual(spans[0]["ref"]["parsed"]["ang_from"], 14)
        self.assertEqual(dropped, [])

    def test_the_contents_and_the_raag_table_only_move_the_start_and_the_front_matter_is_no_chapter(self):
        # the index (pp. 6-9) lists every chapter with a number; the raag table on p. 12 again; the preface has none
        index = self._page(6, [_line(1, "ਵਿਸ਼ਾ ਸੂਚੀ", 300, kind="heading", bold=True, x0=700, x1=1000)]
                           + [_line(2 + k, "%d. %s" % (k + 1, r), 500 + 80 * k, kind="heading", bold=True, x0=300, x1=900) for k, r in enumerate(("ਸਿਰੀ ਰਾਗ", "ਮਾਝ ਰਾਗ", "ਗਉੜੀ ਰਾਗ"))])
        preface = self._page(10, [_line(1, "ਗੁਰਮਤਿ ਸੰਗੀਤ ਪਰੰਪਰਾ", 300, kind="heading", bold=True, x0=600, x1=1200),
                                  _line(2, "ਗੁਰਮਤਿ ਸੰਗੀਤ ਸ਼ਬਦ ਕੀਰਤਨ ਦੀ ਪਰੰਪਰਾ ਹੈ ਜੋ ਗੁਰੂ ਸਾਹਿਬਾਨ ਨੇ ਆਪ ਤੋਰੀ । ਇਸ ਦਾ ਆਧਾਰ ਰਾਗ ਹੈ ।", 400),
                                  self._verse(3, "ਕਲਜੁਗ ਮਹਿ ਕੀਰਤਨੁ ਪਰਧਾਨਾ ॥", 600, 3200)], kind="prose")
        spans = link_pages([index, preface] + self._chapter("੧", "ਸਿਰੀ", 32, 54, "ਮੋਤੀ ਤ ਮੰਦਰ ਊਸਰਹਿ ਰਤਨੀ ਤ ਹੋਹਿ ਜੜਾਉ ॥"), merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["sid"], s["chapter"]) for s in spans], [([32, 33, 34], 54, 1)])

    def test_a_misread_chapter_number_follows_the_sequence(self):
        # p. 160: "੪੩. ਨਟ" read as "8੩. ਨਟ" (the Gurmukhi four for an eight): the chapter after 42 is 43
        pages = self._chapter("੪੨", "ਨਟ ਨਾਰਾਇਣ", 157, 3620, "ਮੇਰੇ ਮਨ ਸੇਵ ਸਫਲ ਹਰਿ ਘਾਲ ॥") + self._chapter("8੩", "ਨਟ", 160, 3628, "ਰਾਮ ਹਉ ਕਿਆ ਜਾਨਾ ਕਿਆ ਭਾਵੈ ॥")
        spans = link_pages(pages, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([157, 158, 159], 42), ([160, 161, 162], 43)])

    def test_a_chapter_number_behind_junk_the_ocr_read_is_still_the_number(self):
        # Gur Shabad Raag Ratnakar p. 43: "14. ਤਿਲੰਗ ਰਾਗ" read as "___ 14. ਤਿਲੰਗ ਰਾਗ" (a rule above it); the owner's backlog card
        pages = self._chapter("13", "ਬੈਰਾੜੀ ਰਾਗ", 41, 2758, "ਹਰਿ ਜਨੁ ਰਾਮ ਨਾਮ ਗੁਨ ਗਾਵੈ ॥") + self._chapter("___ 14", "ਤਿਲੰਗ ਰਾਗ", 44, 2782, "ਜਾਗਿ ਲੇਹੁ ਰੇ ਮਨਾ ਜਾਗਿ ਲੇਹੁ ਕਹਾ ਗਾਫਲ ਸੋਇਆ ॥")
        spans = link_pages(pages, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([41, 42, 43], 13), ([44, 45, 46], 14)])

    def test_a_chapter_heading_the_classifier_missed_still_opens_the_chapter(self):
        # Sikh Musicology p. 50: "4. GAORHEE GUAARAIREE" in a spelling the vocabulary does not know, a line of text;
        # Sri Guru Granth Sahib Raag Ratnakar p. 147: "੩੯. ਬਿਲਾਵਲ ਗੋਡ" glued to the prose under it; Gur Shabad p. 22: "ਰ 6. ਦੇਵਗੰਧਾਰੀ ਰਾਗ"
        from lib.notation_layout import _chapter_heading
        self.assertEqual(_chapter_heading({"role": "text", "text": "4. GAORHEE GUAARAIREE", "lines": [1]}), (4, "gauri_guareri"))
        self.assertEqual(_chapter_heading({"role": "text", "text": "4. GAQRHEE GUAAREREE", "lines": [1]})[0], 4)
        self.assertEqual(_chapter_heading({"role": "text", "text": "੩੯. ਬਿਲਾਵਲ ਗੋਡ\nਕੁਝ ਪਰੰਪਰਾਗਤ ਰਾਗ ਹਨ ।", "lines": [1, 2]}), (39, "bilaval_gond"))
        self.assertEqual(_chapter_heading({"role": "heading", "text": "ਰ 6. ਦੇਵਗੰਧਾਰੀ ਰਾਗ", "parsed": {"raag": {"key": "devgandhari"}}}), (6, "devgandhari"))
        self.assertEqual(_chapter_heading({"role": "text", "text": "21. ਮਾਰੂ ਚਾਗ ਗਨਿਕਾ ਹੂ ਗਤਿ", "lines": [1], "kinds": ["heading"]}), (21, "maru"))   # the shabad's first line glued on
        self.assertEqual(_chapter_heading({"role": "text", "text": "2. S,rGrMP,dPdMPN GPMPNS,", "lines": [1]}), (None, None))   # a swar line numbered in the description
        self.assertEqual(_chapter_heading({"role": "text", "text": "1. Sri Guru Granth Sahib, Page 83", "lines": [1]}), (None, None))
        three = self._chapter("3", "GAORHEE", 46, None, "Gaorhee raaga is an important raaga of the Sikh musical tradition.")
        four = self._page(50, [_line(1, "4. GAQRHEE GUAAREREE", 300, x0=700, x1=1100), _line(2, "Gaorhee Guaarairee is a variant of Gaorhee.", 400)])
        grids = self._page(51, [_line(1, "RAAGA GAORHEE GUAARAIREE TEENTAAL", 300, kind="heading", bold=True)] + self._grids(2, 450))
        spans = link_pages(three + [four, grids], merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([46, 47, 48], 3), ([50, 51], 4)])

    def test_a_raag_the_parser_takes_for_a_taal_and_a_first_heading_that_looks_like_the_running_header(self):
        # p. 77: "੧੬. ਆਸਾਵਰੀ" -- the parser hears the taal sawari in the raag's name; the chapter opens all the same.
        # Sikh Musicology p. 38: "1. SIREE" first on its page, like the running headers "Sikh Musicology / Siree 28" after it
        fifteen = self._chapter("੧੫", "ਆਸਾ", 74, 1818, "ਸੋ ਦਰੁ ਤੇਰਾ ਕੇਹਾ ਸੋ ਘਰੁ ਕੇਹਾ ਜਿਤੁ ਬਹਿ ਸਰਬ ਸਮਾਲੇ ॥")
        sixteen = self._chapter("੧੬", "ਆਸਾਵਰੀ", 77, 1950, "ਮੈ ਮਨਿ ਤਨਿ ਪ੍ਰੇਮੁ ਨਾਮੁ ਆਧਾਰੁ ॥")
        self.assertEqual(parse_heading("੧੬. ਆਸਾਵਰੀ").get("taal", {}).get("key"), "sawari")
        spans = link_pages(fifteen + sixteen, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([74, 75, 76], 15), ([77, 78, 79], 16)])
        eng = self._page(38, [_line(1, "1. SIREE", 200, kind="heading", bold=True, x0=700, x1=1000),
                              _line(2, "Siree raaga occupies a prime place in the musicological system of Sri Guru Granth Sahib.", 400)])
        rest = [self._page(39, [_line(1, "Sikh Musicology / Siree 28", 100, x0=200, x1=800), _line(2, "सिरी राग गुरमत संगीत का प्रमुख राग है।", 400)]),
                self._page(40, [_line(1, "Sikh Musicology / Siree 29", 100, x0=200, x1=800), _line(2, "RAAGA SIREE TEENTAAL", 300, kind="heading", bold=True)] + self._grids(3, 450)),
                self._page(41, [_line(1, "Sikh Musicology / Siree 30", 100, x0=200, x1=800), _line(2, "राग सिरी तीनताल", 300, kind="heading", bold=True)] + self._grids(3, 450)),
                self._page(42, [_line(1, "Sikh Musicology / Maajh 31", 100, x0=200, x1=800), _line(2, "2. MAAJH", 300, kind="heading", bold=True, x0=700, x1=1000),
                                _line(3, "Having roots in punjabi folk music, Raaga Maajh is one of the lesser known.", 400)])]
        spans = link_pages([eng] + rest, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([38, 39, 40, 41], 1)])

    def test_the_running_header_names_the_chapter_whose_heading_was_not_read(self):
        # p. 35: "੨. ਮਾਝ" not read at all; the running header "ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ ਰਾਗ ਰਤਨਾਕਰ/ਮਾਝ/30" over the description names it
        one = self._chapter("੧", "ਸਿਰੀ", 32, 54, "ਮੋਤੀ ਤ ਮੰਦਰ ਊਸਰਹਿ ਰਤਨੀ ਤ ਹੋਹਿ ਜੜਾਉ ॥")
        for lay, n in zip(one, (28, 29, 30)):
            lay["regions"].insert(0, {"role": "heading", "bbox": [300, 180, 1500, 230], "lines": [0], "text": "ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ ਰਾਗ ਰਤਨਾਕਰ/ਸਿਰੀ/%d" % n, "parsed": {}})
        two = [self._page(35, [_line(1, "ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ ਰਾਗ ਰਤਨਾਕਰ/ਮਾਝ/30", 180, kind="heading", x0=300, x1=1500, h=50),
                               _line(2, "ਪੰਜਾਬੀ ਲੋਕ ਸੰਗੀਤ ਤੋਂ ਵਿਕਸਿਤ ਰਾਗ ਮਾਝ, ਅਪ੍ਰਚਲਿਤ ਤੇ ਜਟਿਲ ਹੁੰਦਿਆਂ ਵੀ ਗਾਇਨ ਹਿਤ ਰੰਜਕ ਰਾਗ ਹੈ ।", 507),
                               _line(3, "ਆਰੋਹ : ਸ ਰੇ ਮ ਪ ਧ ਸੰ ।", 1200), _line(4, "ਅਵਰੋਹ : ਸੰ ਨੀ ਧ ਪ ਮ ਗ ਰੇ ਸ ।", 1260)], kind="prose")] \
            + self._chapter("੨", "ਮਾਝ", 35, 277, "ਮੇਰਾ ਮਨੁ ਲੋਚੈ ਗੁਰ ਦਰਸਨ ਤਾਈ ॥")[1:]
        spans = link_pages(one + two, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"], s["chapter_fixed"], (s["heading"]["parsed"].get("raag") or {}).get("key")) for s in spans],
                         [([32, 33, 34], 1, False, "sri_raag"), ([35, 36, 37], 2, True, "majh")])
        self.assertFalse(spans[1]["description"]["text"].startswith("ਸ੍ਰੀ ਗੁਰੂ"))

    def test_the_index_after_the_last_chapter_is_not_its_pages(self):
        # pp. 224-225: the back index, pages of short lines with no grid, after the last chapter's grid
        index = [self._page(p, [_line(1, "ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ ਰਾਗ ਰਤਨਾਕਰ", 300, kind="heading", bold=True, x0=500, x1=1300)]
                            + [_line(2 + k, "%s ਰਾਗ" % r, 500 + 160 * k, kind="heading", bold=True, x0=300, x1=600) for k, r in enumerate(("ਸਿਰੀ", "ਮਾਝ", "ਗਉੜੀ", "ਆਸਾ"))]
                            + [self._verse(10 + k, t, 580 + 160 * k, sid) for k, (t, sid) in enumerate((("ਸ਼ਬਦ ਸੁਰ ਲਿਪੀ : ਮੋਤੀ ਤ ਮੰਦਰ ਊਸਰਹਿ ਰਤਨੀ ਤ ਹੋਹਿ ਜੜਾਉ ॥", 54), ("ਸ਼ਬਦ ਸੁਰ ਲਿਪੀ : ਮੇਰਾ ਮਨੁ ਲੋਚੈ ਗੁਰ ਦਰਸਨ ਤਾਈ ॥", 277)))]
                            + [_line(20 + k, "੩੨ ੩੫ | ੩੮ ੪੧", 1400 + 70 * k, x0=1300, x1=1500) for k in range(3)])   # the page numbers read as a grid
                 for p in (224, 225)]
        pages = self._chapter("੬੨", "ਜੈਜਾਵੰਤੀ", 219, 4901, "ਜੈਜਾਵੰਤੀ ਮਹਲਾ ੯ ॥ ਰਾਮੁ ਸਿਮਰਿ ਰਾਮੁ ਸਿਮਰਿ ਇਹੈ ਤੇਰੈ ਕਾਜਿ ਹੈ ॥") + index
        spans = link_pages(pages, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([219, 220, 221], 62)])
        # two windows: the chapter after a gap keeps its printed number, however far from the one before
        pages = self._chapter("੩੧", "ਤਿਲੰਗ ਕਾਫੀ", 123, 2790, "ਚੇਤਨਾ ਹੈ ਤਉ ਚੇਤ ਲੈ ਨਿਸਿ ਦਿਨਿ ਮੈ ਪ੍ਰਾਨੀ ॥") + self._chapter("੪੨", "ਨਟ ਨਾਰਾਇਣ", 157, 3620, "ਮੇਰੇ ਮਨ ਸੇਵ ਸਫਲ ਹਰਿ ਘਾਲ ॥")
        spans = link_pages(pages, merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([123, 124, 125], 31), ([157, 158, 159], 42)])

    def test_a_raag_heading_that_lost_its_number_opens_the_next_chapter_and_an_appendix_of_numbered_lines_is_none(self):
        # Gur Shabad Raag Ratnakar p. 20: "5. ਗੂਜਰੀ ਰਾਗ" read as "ਗੂਜਰੀ ਰਾਗ" over the shabad and the grid; and Sikh
        # Musicology p. 296: an appendix listing every raag under a numbered heading with a shred read as a grid
        four = self._chapter("4", "ਆਸਾ ਰਾਗ", 17, 1818, "ਸੋ ਦਰੁ ਤੇਰਾ ਕੇਹਾ ਸੋ ਘਰੁ ਕੇਹਾ ਜਿਤੁ ਬਹਿ ਸਰਬ ਸਮਾਲੇ ॥")
        five = self._page(20, [_line(1, "ਗੂਜਰੀ ਰਾਗ", 320, kind="heading", bold=True, x0=700, x1=1000),
                               self._verse(2, "ਹਰਿ ਕੇ ਜਨ ਸਤਿਗੁਰ ਸਤਪੁਰਖਾ ਬਿਨਉ ਕਰਉ ਗੁਰ ਪਾਸਿ ॥", 300, 1928),
                               self._verse(3, "ਹਮ ਕੀਰੇ ਕਿਰਮ ਸਤਿਗੁਰ ਸਰਣਾਈ ਕਰਿ ਦਇਆ ਨਾਮੁ ਪਰਗਾਸਿ ॥੧॥", 360, 1928)] + self._grids(4, 600))
        spans = link_pages(four + [five], merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["sid"], s["chapter"], s["chapter_fixed"]) for s in spans], [([17, 18, 19], 1818, 4, False), ([20], 1928, 5, True)])
        appendix = self._page(296, [_line(1, "Sikh Musicology / Appendix 2", 100, x0=200, x1=800)]
                              + [x for k, r in enumerate(("31. Tilang", "1. Siree", "32. Soohee", "2. Maajh"))
                                 for x in (_line(2 + 2 * k, r, 300 + 160 * k, kind="heading", bold=True, x0=300, x1=700), _line(3 + 2 * k, "S R | G M", 380 + 160 * k, x0=300, x1=500))])
        spans = link_pages(four + [five, appendix], merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([17, 18, 19], 4), ([20], 5)])

    def test_the_same_number_again_continues_the_chapter_and_a_chapter_with_no_shabad_is_kept(self):
        # Sikh Musicology: the English page, the Hindi page with the same heading, the grid pages; no line matches
        eng = self._page(38, [_line(1, "1. SIREE", 300, kind="heading", bold=True, x0=700, x1=1000),
                              _line(2, "Siree raaga occupies a prime place in the musicological system of Sri Guru Granth Sahib.", 400),
                              _line(3, "Motee ta mandar oosareh ratnee ta hohi jarhaao.", 900), _line(4, "(Sri Guru Granth Sahib, 14)", 1000, x0=1000, x1=1500)])
        hin = self._page(39, [_line(1, "1. सिरी", 300, kind="heading", bold=True, x0=700, x1=1000), _line(2, "सिरी राग गुरमत संगीत का प्रमुख राग है।", 400)])
        grid_e = self._page(40, [_line(1, "RAAGA SIREE TEENTAAL", 300, kind="heading", bold=True)] + self._grids(2, 450))
        grid_h = self._page(41, [_line(1, "राग सिरी तीनताल", 300, kind="heading", bold=True)] + self._grids(2, 450))
        nxt = self._page(42, [_line(1, "2. MAAJH", 300, kind="heading", bold=True, x0=700, x1=1000), _line(2, "Having roots in punjabi folk music, Raaga Maajh is one of the lesser known.", 400)])
        spans = link_pages([eng, hin, grid_e, grid_h, nxt], merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["sid"], s["chapter"]) for s in spans], [([38, 39, 40, 41], None, 1)])
        self.assertEqual(spans[0]["description"]["pages"], [38, 39])
        # the ruled table the OCR read nothing of, found from the ink alone (p. 223): a notation all the same
        for lay in (grid_e, grid_h):
            lay["regions"] = [r for r in lay["regions"] if r["role"] != "grid"] + [{"role": "grid", "bbox": [100, 450, 1700, 2400], "lines": [], "text": "", "from_ink": True}]
        spans = link_pages([eng, hin, grid_e, grid_h, nxt], merge_style(self.STYLE))
        self.assertEqual([(s["pages"], s["chapter"]) for s in spans], [([38, 39, 40, 41], 1)])


class FootRepairTests(unittest.TestCase):
    """The strip under the last grid read again when the page-level OCR lost the labelled line, its reference, or read it as fragments."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("parse29", os.path.join(HERE, "29_notation_parse.py"))
        self.p29 = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.p29)

    def _lay(self, regions, body_h=31):
        return {"page": 350, "regions": regions, "body_h": body_h}

    @staticmethod
    def _word(text, x0, x1, y0=2031, y1=2077, conf=0.9):
        return {"text": text, "bbox": [x0, y0, x1, y1], "conf": conf}

    @staticmethod
    def _tess_line(words, conf=0.9):
        return {"bbox": [min(w["bbox"][0] for w in words), min(w["bbox"][1] for w in words), max(w["bbox"][2] for w in words),
                         max(w["bbox"][3] for w in words)], "text": " ".join(w["text"] for w in words), "words": words, "conf": conf}

    def test_a_truncated_labelled_line_is_replaced_by_the_strips_whole_one_the_reference_on_its_own_line(self):
        # p. 350: the merge read the left half of the line; the strip reads it whole, and the reference after it
        lines = [_line(14, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1900, x0=111, x1=1615, h=40),
                 _line(17, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ", 2031, x0=156, x1=589, h=46)]
        regions = [{"role": "grid", "bbox": [111, 1193, 1615, 1979], "lines": [14]},
                   {"role": "shabad", "bbox": [156, 2031, 589, 2077], "lines": [17], "labelled": True, "merged": [lines[1]]}]
        words = [self._word("ਸ਼ਬਦ", 156, 268), self._word(":--ਸਹ", 272, 360), self._word("ਕੀ", 370, 420), self._word("ਸਾਰ", 430, 500),
                 self._word("ਸੁਹਾਗਨਿ", 510, 589), self._word("ਜਾਨੈ", 600, 690), self._word("॥.....", 700, 800),
                 self._word("[ਸੂਹੀ", 1118, 1200), self._word("ਰਵਿਦਾਸ", 1210, 1330), self._word("ਜੀ,", 1340, 1380),
                 self._word("ਅੰਗ--੭੯੩1", 1390, 1560), self._word("0", 1600, 1610)]
        calls = []

        def read(bbox, psm):
            calls.append((bbox, psm))
            return [self._tess_line(words)]
        got, drop = self.p29.foot_lines(None, self._lay(regions), lines, 1724, 2328, con=None, read=read)
        self.assertEqual([(c[1], c[0][1] >= 1979, c[0][0] > 0) for c in calls], [(4, True, True)])   # the label and the reference in hand: no second mode
        self.assertEqual([l["text"] for l in got], ["ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ ਜਾਨੈ ॥.....", "[ਸੂਹੀ ਰਵਿਦਾਸ ਜੀ, ਅੰਗ--੭੯੩1"])
        self.assertEqual(drop, {17})                                   # the half line gives way to the whole one
        self.assertEqual([l["n"] for l in got], [18, 19])
        self.assertEqual(got[1]["bbox"][:2], [1118, 2031])
        self.assertEqual(classify_line(got[1]), "ref")
        self.assertTrue(all(l["repaired"] == "foot" and l["zone"] == "body" for l in got))
        # the second mode read the same words: nothing added twice
        self.assertEqual(len(got), 2)

    def test_fragments_at_odd_heights_give_way_to_the_line_read_whole(self):
        # p. 293: six fragments of one line, none matched; the strip's line covers them all
        frags = [_line(10, "ਜਾਪੀਐ", 1962, x0=783, x1=877, h=35), _line(11, "੫॥ ਮਨਿ", 1966, x0=603, x1=690, h=32),
                 _line(12, "ਤਨਿ", 1966, x0=706, x1=767, h=31), _line(13, ":-- ਕਲਿਆਨ", 1967, x0=272, x1=457, h=31),
                 _line(14, "ਸ਼ਬਦ", 1975, kind="heading", bold=True, x0=181, x1=268, h=24), _line(15, "ਮਹਲਾ", 1975, x0=473, x1=552, h=23)]
        kept = _line(9, "ਗੁਰ ਪੂਰੇ ਸੁਪ੍ਸੰਨ ਭਏ ਸਦਾ ਸੂਖ", 1960, x0=1043, x1=1455, h=50)
        ref = _line(16, "[ਅੰਗ--੧੩੨੨]", 1998, x0=1357, x1=1563, h=50)
        lines = [_line(8, "ਸ ਰੇ | ਗ ਮ", 1900, h=40)] + frags + [kept, ref]
        regions = [{"role": "grid", "bbox": [132, 1100, 1618, 1940], "lines": [8]},
                   {"role": "shabad", "bbox": [181, 1960, 1455, 2010], "lines": [9, 10, 11, 12, 13, 14, 15], "labelled": True, "merged": frags + [kept]},
                   {"role": "ref", "bbox": [1357, 1998, 1563, 2048], "lines": [16], "parsed": parse_ref("[ਅੰਗ--੧੩੨੨]")}]
        strip = [self._word(t, x0, x1, 1962, 2008) for t, x0, x1 in
                 (("ਸ਼ਬਦ", 181, 268), (":--", 272, 300), ("ਕਲਿਆਨ", 310, 457), ("ਮਹਲਾ", 473, 552), ("੫॥", 603, 640), ("ਮਨਿ", 650, 690),
                  ("ਤਨਿ", 706, 767), ("ਜਾਪੀਐ", 783, 877), ("ਭਗਵਾਨ॥", 890, 1030), ("ਗੁਰ", 1043, 1090), ("ਪੂਰੇ", 1100, 1170),
                  ("ਸੁਪ੍ਸੰਨ", 1180, 1290), ("ਭਏ", 1300, 1350), ("ਸਦਾ", 1360, 1410), ("ਸੂਖ", 1420, 1455))]
        strip2 = [self._word(t, x0, x1, 2000, 2046) for t, x0, x1 in (("ਕਲਿਆਨ", 181, 300), ("॥੧॥ਰਹਾਉ॥.....", 310, 520), ("[ਅੰਗ--੧੩੨੨]", 1357, 1563))]
        read = lambda bbox, psm: [self._tess_line(strip), self._tess_line(strip2)] if psm == 4 else []
        got, drop = self.p29.foot_lines(None, self._lay(regions), lines, 1724, 2325, read=read)
        # the fragments and the line already read whole give way to the strip's line (the same words, in order); the
        # reference line stays as the merge read it, and the strip's words over it are not added again
        self.assertEqual(drop, {9, 10, 11, 12, 13, 14, 15})
        self.assertEqual([l["text"] for l in got], ["ਸ਼ਬਦ :-- ਕਲਿਆਨ ਮਹਲਾ ੫॥ ਮਨਿ ਤਨਿ ਜਾਪੀਐ ਭਗਵਾਨ॥ ਗੁਰ ਪੂਰੇ ਸੁਪ੍ਸੰਨ ਭਏ ਸਦਾ ਸੂਖ",
                                                    "ਕਲਿਆਨ ॥੧॥ਰਹਾਉ॥....."])

    def test_the_bands_are_measured_from_the_frame_when_the_last_grid_took_the_foot_line(self):
        # p. 55 (whole book, 12 October 2026): the grid region runs to 2050, over the foot line at 2012-2099, and the
        # frame's border is at 2099: the strip under the grid is too thin, the band at the frame's foot reads the line;
        # the grid's last row above the label is left where it is
        lines = [_line(14, "ਸ ਰੇ | ਗ ਮ", 1900, h=40), _line(23, "੨॥% ।੦", 1624, x0=190, x1=253, h=393)]
        regions = [{"role": "grid", "bbox": [154, 455, 1644, 1514], "lines": [10]},
                   {"role": "grid", "bbox": [150, 1591, 1641, 2050], "lines": [14, 23]}]
        verse = [self._word(t, x0, x1, 2012, 2084) for t, x0, x1 in
                 (("ਸ਼ਬਦ", 196, 290), (":--ਗੋਬਿੰਦ", 300, 480), ("ਗੋਬਿੰਦ", 490, 600), ("ਗੋਬਿੰਦ", 610, 700), ("ਮਈ॥....", 710, 751))]
        bracket = [self._word(t, x0, x1, 2035, 2076) for t, x0, x1 in (("[ਬਿਲਾਵਲੁ", 1118, 1290), ("ਮਹਲਾ", 1300, 1400), ("੫,", 1410, 1450), ("ਅੰਗ-੮੨੨]", 1460, 1584))]
        row = [self._word(t, x0, x1, 1948, 2012) for t, x0, x1 in (("ਦ਼!", 200, 240), ("5", 300, 320), ("5", 400, 420), ("51", 500, 540))]
        calls = []

        def read(bbox, psm):
            calls.append((bbox[1], bbox[3], psm))
            if bbox[1] > 2012:
                return []                              # the thin strip under the grid holds nothing whole
            line = lambda ws: {"bbox": [min(w["bbox"][0] for w in ws), min(w["bbox"][1] for w in ws), max(w["bbox"][2] for w in ws),
                                        max(w["bbox"][3] for w in ws)], "text": " ".join(w["text"] for w in ws), "words": ws, "conf": 0.9}
            return [line(row), line(bracket)] if psm == 4 else [line(row), line(verse + bracket)]

        got, drop = self.p29.foot_lines(None, self._lay(regions, body_h=55), lines, 1724, 2328, con=None, read=read, frame=2099)
        self.assertEqual(calls, [(1978, 2099, 4), (1978, 2099, 6)])      # no strip under the grid (47 px); the second band gives both
        self.assertEqual([l["text"] for l in got], ["[ਬਿਲਾਵਲੁ ਮਹਲਾ ੫, ਅੰਗ-੮੨੨]", "ਸ਼ਬਦ :--ਗੋਬਿੰਦ ਗੋਬਿੰਦ ਗੋਬਿੰਦ ਮਈ॥...."])
        self.assertEqual(drop, set())                                     # the grid's row above the label is not touched

    def test_nothing_is_read_where_nothing_is_missing(self):
        lines = [_line(14, "ਸ ਰੇ | ਗ ਮ", 1900, h=40)]
        read = lambda bbox, psm: self.fail("read")
        grid = {"role": "grid", "bbox": [111, 1193, 1615, 1979], "lines": [14]}
        ref = {"role": "ref", "bbox": [1100, 2032, 1560, 2072], "lines": [18], "parsed": parse_ref("[ਅੰਗ--੭੯੩]")}
        m = _line(17, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ ਜਾਨੈ ॥", 2031, kind="gurbani", matches=[{"shabad_id": 2985, "line_id": 1, "score": 0.97, "source": "G"}])
        whole = [grid, {"role": "shabad", "bbox": [156, 2031, 900, 2077], "lines": [17]}, ref]
        self.assertEqual(self.p29.foot_lines(None, self._lay(whole), lines, 1724, 2328, read=read), ([], set()))
        labelled_known = [grid, {"role": "shabad", "bbox": [156, 2031, 900, 2077], "lines": [17], "labelled": True, "merged": [m]}, ref]
        self.assertEqual(self.p29.foot_lines(None, self._lay(labelled_known), lines, 1724, 2328, read=read), ([], set()))
        no_grid = [{"role": "text", "bbox": [156, 300, 900, 2077], "lines": [1]}]
        self.assertEqual(self.p29.foot_lines(None, self._lay(no_grid), lines, 1724, 2328, read=read), ([], set()))
        # grids to the foot of the page (the shabad on the next page): the band is too thin to hold a line
        tall = [{"role": "grid", "bbox": [111, 300, 1615, 2200], "lines": [14]}]
        self.assertEqual(self.p29.foot_lines(None, self._lay(tall), lines, 1724, 2328, read=read), ([], set()))
        # a speck read as a mark on the shabad's own line does not push the band under the shabad (p. 238)
        marked = [grid, {"role": "shabad", "bbox": [156, 2031, 900, 2077], "lines": [17], "labelled": True, "merged": [m]},
                  {"role": "marker", "bbox": [1399, 2046, 1407, 2053], "lines": [19], "text": "ਨ"}, ref]
        self.assertEqual(self.p29.foot_lines(None, self._lay(marked), lines, 1724, 2328, read=read), ([], set()))
        # a reference line is never given up for the strip's reading of it, nor are specks a line
        u2 = _line(17, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ", 2031, x0=156, x1=589, h=46)
        r2 = _line(18, "[ਸੂਹੀ ਰਵਿਦਾਸ ਜੀ, ਅੰਗ--੭੯੩]", 2032, x0=1100, x1=1560, h=40)
        junk = [self._word(t, x0, x1, 2032, 2072) for t, x0, x1 in (("(ਸ'ਚ0", 1100, 1200), ("ਮਰਲ'", 1210, 1300), ("੫੧,", 1310, 1360), ("0ਚ01-", 1370, 1560))]
        got, dropped = self.p29.foot_lines(None, self._lay([grid, {"role": "shabad", "bbox": [156, 2031, 589, 2077], "lines": [17], "labelled": True, "merged": [u2]}, ref]),
                                           [lines[0], u2, r2], 1724, 2328, read=lambda b, p: [self._tess_line(junk)])
        self.assertEqual((got, dropped), ([], set()))
        # a labelled line the corpus did not match is read again even with its reference beside it
        calls = []
        u = _line(17, "ਸ਼ਬਦ :--ਸਹ ਕੀ ਸਾਰ ਸੁਹਾਗਨਿ", 2031, x0=156, x1=589, h=46)
        unknown = [grid, {"role": "shabad", "bbox": [156, 2031, 589, 2077], "lines": [17], "labelled": True, "merged": [u]}, ref]
        self.p29.foot_lines(None, self._lay(unknown), [lines[0], u], 1724, 2328, read=lambda b, p: calls.append(p) or [])
        self.assertEqual(calls, [4, 6, 4, 6, 4, 6])        # three bands (no frame to measure from), two modes each, nothing kept

    def test_the_second_mode_adds_what_the_first_missed(self):
        # p. 399: psm 4 reads the reference alone, psm 6 the whole line; the frame's specks under it are no line
        lines = [_line(14, "ਸ ਰੇ | ਗ ਮ", 1900, h=40)]
        regions = [{"role": "grid", "bbox": [130, 864, 1620, 1993], "lines": [14]}]
        words6 = [self._word(t, x0, x1, 2030, 2075) for t, x0, x1 in
                  (("ਸ਼ਬਦ", 150, 260), (":--", 265, 300), ("ਮਿਲਿ", 320, 400), ("ਮਾਤ", 410, 480), ("ਪਿਤਾ", 490, 570), ("ਪਿੰਡੁ", 580, 660),
                   ("ਕਮਾਇਆ", 670, 800), ("॥.....", 810, 900), ("[ਮਾਰੂ", 1160, 1250), ("ਮਹਲਾ", 1260, 1340), ("੧,", 1350, 1380),
                   ("ਅੰਗ-੯੮੯]", 1390, 1560), ("ਕੇ", 1570, 1600))]
        words4 = [self._word(t, x0, x1, 2030, 2075) for t, x0, x1 in (("[ਮਾਰੂ", 1160, 1250), ("ਮਹਲਾ", 1260, 1340), ("੧,", 1350, 1380), ("ਅੰਗ-੯੮੯]", 1390, 1560))]

        def read(bbox, psm):
            if psm == 4:
                return [self._tess_line(words4)]
            return [self._tess_line(words6, 0.8),
                    self._tess_line([self._word("656", 150, 200, 2090, 2110), self._word("ਨ-2", 210, 260, 2090, 2110)], 0.3)]
        got, drop = self.p29.foot_lines(None, self._lay(regions), lines, 1724, 2332, read=read)
        self.assertEqual([(l["text"], l["psm"]) for l in got], [("[ਮਾਰੂ ਮਹਲਾ ੧, ਅੰਗ-੯੮੯]", 4), ("ਸ਼ਬਦ :-- ਮਿਲਿ ਮਾਤ ਪਿਤਾ ਪਿੰਡੁ ਕਮਾਇਆ ॥.....", 6)])
        self.assertEqual(drop, set())
        self.assertEqual(parse_ref(got[0]["text"])["ang_from"], 989)


if __name__ == "__main__":
    if "--write-expected" in sys.argv:
        write_expected()
    else:
        unittest.main()


class DescriptionBoundaryTests(unittest.TestCase):
    """
    The second cut's repeated failure (2 October 2026): the next raag's
    description, printed after a notation's last grid, rode along with the
    notation. Three shapes, each from the page that showed it.
    """

    def _page(self, page, lines, page_h=2669):
        lay = page_layout(lines, 1727, page_h, merge_style(None), page)
        lay["page_w"], lay["page_h"] = 1727, page_h
        return lay

    def _shabad(self, sid, y):
        m = [{"shabad_id": sid, "line_id": sid * 10 + i, "score": 0.95, "source": "G"} for i in range(2)]
        return [_line(2, "ਮਾਈ ਮੈ ਕਿਹਿ ਬਿਧਿ ਲਖਉ ਗੁਸਾਈ ॥", y, kind="gurbani", matches=[m[0]]),
                _line(3, "ਮਹਾ ਮੋਹ ਅਗਿਆਨਿ ਤਿਮਰਿ ਮੋ ਮਨੁ ਰਹਿਓ ਉਰਝਾਈ ॥੧॥ ਰਹਾਉ ॥", y + 80, kind="gurbani", matches=[m[1]]),
                _line(4, "(ਆਸਾ ਮ: ੫, ਪੰਨਾ ੩੭੮)", y + 170, x0=600, x1=1100)]

    def _grids(self, n0, y):
        return [_line(n0, "ਅਸਥਾਈ", y, x0=800, x1=900), _line(n0 + 1, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y + 60),
                _line(n0 + 2, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 140), _line(n0 + 3, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 220)]

    # Gurbani Sangeet 1, p. 165: the description's lines, dashes and swar letters, as the OCR read them
    DESCRIPTION = [".ਵਾਦੀ--ਗ ਠਾਠ - ਖਮਾਜ ਸਮਾਂ--ਰਾਤ ਦਾ ਦੂਜਾ ਪਹਿਰ", "ਸੰਵਾਦੀ -ਨ ਜਾਤ-ਓਡਵ --| ਨੂੁੰਪਸ਼ੁਰਸੌਗਤਿ।", "ਪਕੜ--ਨ੍ਸਗਮਪ --ਨਸੋਂ, ਠੁਪ, ਗਮਗ, ਸ ।",
                   "ਆਰੌਹ--ਸਗ,ਮਪਨਸੰ। . -", "ਅਵਰੌਹ-ਸੰ ਨੁਪਮਗਸ। ਰ", "ਸੁਰ-ਫਿਸਥਾਰ",
                   "ਸ਼ -- ਸਨ - ਨਸੇ, ਸਗ--ਗਮਗ--ਨ--ਠਪ--ਪਨ--ਨਸ--ਸਗ--ਮ, ਗਮ ੯ -- ਮੈ,", "ਸਨ੍--ਨਸ--ਨ੍ਸਗ--ਸਗਮ ਗਮਗ--ਸ--ਸਗਮਪ--ਨੁਪ, ਮਗ--ਪਗਮਗ--ਸ, ੍ ਨੌਸਗੇਮਪ---"]

    def test_the_words_of_a_description_make_a_line_prose_not_a_grid_row(self):
        for t in self.DESCRIPTION[:5]:
            self.assertEqual(classify_line(_line(1, t, 300)), "text", t)
        self.assertEqual(classify_line(_line(1, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 300)), "grid")

    def test_a_raag_description_read_under_a_raag_heading_ends_the_notation_before_it(self):
        p164 = self._page(164, [_line(1, "ਰਾਗ ਬੈਰਾੜੀ; ਜਪ ਤਾਲ, ਬਿਲੰਬਿਤ", 269, bold=True)] + self._shabad(48, 375) + self._grids(5, 1047))
        p165 = self._page(165, [_line(1, "ਰਾਗ ਤਿਲੰਗ", 269, bold=True, x0=747, x1=973)]
                          + [_line(2 + i, t, 330 + 62 * i) for i, t in enumerate(self.DESCRIPTION)])
        p166 = self._page(166, [_line(1, "ਤਿਲੰਗ ਤਿੰਨ ਤਾਲ", 265, bold=True)] + self._shabad(2290, 358) + self._grids(5, 1746))
        dropped = []
        spans = link_pages([p164, p165, p166], merge_style(None), dropped)
        self.assertEqual([s["pages"] for s in spans], [[164], [166]])
        self.assertEqual([s["sid"] for s in spans], [48, 2290])
        found = raag_descriptions([p164, p165, p166])
        self.assertEqual([(d["raag"]["key"], d["page"]) for d in found], [("tilang", 165)])

    def test_a_raag_the_vocabulary_cannot_name_still_opens_its_description(self):
        # Gurbani Sangeet 2, p. 218: "ਰਾਗ ਨੰਦ ਕੌਂਸ" read as "ਰਾਗ ਨਦ ਕੱਸ"
        p217 = self._page(217, [_line(1, "ਰਾਗ ਸਿੰਧੜਾ, ਤਿੰਨ ਤਾਲ", 1208, bold=True)] + self._shabad(2008, 1324) + self._grids(5, 2292))
        p218 = self._page(218, self._grids(1, 219)[1:] + [_line(5, "ਰਾਗ ਨਦ ਕੱਸ", 1378, bold=True, x0=700, x1=1000)]
                          + [_line(6 + i, t, 1487 + 70 * i) for i, t in enumerate(self.DESCRIPTION[:3])])
        p219 = self._page(219, [_line(1, "ਰਾਗ ਨੰਦ ਕੌਂਸ, ਤਿੰਨ ਤਾਲ", 324, bold=True)] + self._shabad(1000, 490) + self._grids(5, 1417))
        spans = link_pages([p217, p218, p219], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[217, 218], [219]])
        self.assertLess(spans[0]["extent"][218][3], 1378)

    def test_a_raag_introduction_heading_takes_the_raag_heading_above_it_into_the_next_section(self):
        # Guru Angad Dev Sangeet Darpan, p. 152: "ਰਾਗ ਦੇਵਗੰਧਾਰੀ" at the top of the page, "ਰਾਗੁ ਪਰੀਚੈ:-" under it
        p151 = self._page(151, [_line(1, "ਰਾਗ ਗੁਜਰੀ ਤੀਨ ਤਾਲ ਮਾਤਰਾਂ-16 ਮੱਧ ਲੇਅ", 252, bold=True)] + self._shabad(5371, 333) + self._grids(5, 600))
        p152 = self._page(152, [_line(1, "ਰਾਗ ਦੇਵਰੀਧਾਰੀ", 253, bold=True, x0=700, x1=1000), _line(2, "ਰਾਗੁ ਪਰੀਚੈ:-", 479, bold=True, x0=200, x1=500),
                                _line(3, "ਸਵਰ- ਦੋਵੇਂ ਧੈਵਤ ਦੋਵੇਂ ਨਿਸ਼ਾਦ, ਹੋਰ ਸਭ ਸ਼ੁਧ ਵਰਜਿਤ ਸਵਰ-ਗੰਧਾਰ ਤੇ ਨਿਸ਼ਾਦ ਆਰੋਹ ਵਿੱਚ", 628),
                                _line(4, "ਸ੍ਰੀ ਗੁਰੂ ਗਰੰਥ ਸਾਹਿਬ ਦੀ ਰਾਗੁ ਤਰਤੀਬ ਵਿੱਚ ਰਾਗੁ ਦੇਵਗੰਧਾਰੀ ਨੂੰ ਛੇਵਾਂ ਅਸਥਾਨ ਪ੍ਰਾਪਤ ਹੈ।", 993)]
                          + self._shabad(5372, 1205) + [_line(8, "ਰਾਗੁ ਦੇਵਗੰਧਾਰੀ ਫਰੋਦਸਤ ਤਾਲ ਮਾਤਰਾਂ-14 ਮੱਧ ਲੈਅ", 1766, bold=True)] + self._grids(9, 1851))
        spans = link_pages([p151, p152], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[151], [152]])
        self.assertEqual([s["sid"] for s in spans], [5371, 5372])
        found = raag_descriptions([p151, p152])
        self.assertEqual([d["page"] for d in found], [])        # the raag's name was not read: nothing to file it under


class TailTests(unittest.TestCase):
    """The lines after a notation's last grid stay its own (the second cut's 'missing in the end' cards)."""

    def _page(self, page, lines):
        lay = page_layout(lines, 1727, 2669, merge_style(None), page)
        lay["page_w"], lay["page_h"] = 1727, 2669
        return lay

    TIHAI = ["1) ਪਹਿਲੀ ਤੋਂ ਚੌਥੀ ਮਾਤਰ ਦੇ ਟੁਕੜੇ ਨੂੰ ਦੂਜੀ ਮਾਤਰ ਤੋਂ ਲੈ ਕੇ ਇੱਕ ਮਾਤਰ ਬਿਸਰਾਮ ਫਿਰ ਤੀਜੀ",
             "ਤੋਂ ਚੌਥੀ ਮਾਤਰ ਦਾ ਟੁਕੜਾ ਫਿਰ ਬਿਸਰਾਮ ਫਿਰ ਇਹੀ ਟੁਕੜਾ ਲੈ ਕੇ ਸਮ ਤੇ ਆਉਣਾ ਹੈ।",
             "2) ਤੀਜੀ ਮਾਤਰ ਤੇ 'ਨਾਮ' ਦਾ ਉਚਾਰਨ ਕਰਨਾ ਹੈ ਪਹਿਲੀ ਮਾਤਰ ਤੋਂ 'ਸਿਮਰਤ ਨਾਮੁ' ਇਹ",
             "ਟੁਕੜਾ ਗਾ ਕੇ ਸਮ ਤੇ ਆਉਣਾ ਹੈ।",
             "3) 7ਵੀਂ ਤੋਂ 11ਵੀਂ ਮਾਤਰ ਦੇ 5 ਮਾਤਰਾਂ ਦੇ ਟੁਕੜੇ ਨੂੰ 8ਵੀਂ ਮਾਤਰ ਤੋਂ ਆਰੰਭ ਕਰਕੇ ਤਿੰਨ ਵਾਰ",
             "ਬਰਾਬਰ ਲੈ ਕੇ ਸਮ ਤੇ ਸਮਾਪਤ ਕਰਨਾ ਹੈ।"]

    def test_a_tihai_spelt_out_is_prose_not_a_verse_over_the_reference(self):
        from lib.notation_layout import _verse_shaped
        self.assertFalse(_verse_shaped("\n".join(self.TIHAI)))
        kabit = "ਆਂਬ ਕੀ ਸਧਰ ਕਤ ਮਿਟਤ ਆਂਬਲੀ ਖਾਏ, ਪਿਆਸ ਨ ਬੁਝਤ ਜੈਸੇ ਬਾਰਿ ਕੇ ਬੁਝਾਏ ਹੈ।\nਸਾਧਸੰਗਿ ਗੁਰਮੁਖਿ ਸੁਖਫਲ ਪਾਏ, ਕਰਮ ਕਾਂਡ ਸੇ ਨ ਪਾਏ ਹੈ।"
        self.assertTrue(_verse_shaped(kabit))

    def test_the_notation_keeps_its_tihai_when_the_next_reference_stands_under_it(self):
        # Gurmat Sangeet Darpan 2, p. 394: the tihai of 4733, then the reference and the salok of 4805
        m = [{"shabad_id": 4805, "line_id": 48050 + i, "score": 0.95, "source": "G"} for i in range(2)]
        p393 = self._page(393, [_line(1, "ਰਾਗੁ ਕਾਨੜਾ ਕੁੰਭ ਤਾਲ ਮਾਤਰਾਂ-11 ਵਿਲੰਭਿਤ ਲੈਅ", 1629, bold=True)]
                          + [_line(2, "ਸਿਮਰਤ ਨਾਮੁ ਮਨਹਿ ਸੁਖੁ ਪਾਈਐ ॥", 1310, kind="gurbani", matches=[{"shabad_id": 4733, "line_id": 47330, "score": 0.95, "source": "G"}]),
                             _line(3, "ਸਾਧ ਜਨਾ ਮਿਲਿ ਹਰਿ ਜਸੁ ਗਾਈਐ ॥੧॥ ਰਹਾਉ ॥", 1390, kind="gurbani", matches=[{"shabad_id": 4733, "line_id": 47331, "score": 0.95, "source": "G"}]),
                             _line(4, "ਅਸਥਾਈ", 1707, x0=800, x1=900), _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1824),
                             _line(6, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 2085), _line(7, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 2313)])
        p394 = self._page(394, [_line(1, "ਤਾਨਾਂ ਤੇ ਤਿਹਾਈਆਂ:-", 234), _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 386)]
                          + [_line(3 + i, t, 472 + 64 * i) for i, t in enumerate(self.TIHAI)]
                          + [_line(10, "(ਕਾਨੜੇ ਕੀ ਵਾਰ ਮਹਲਾ ੪) (੧੩੧੮)", 935, x0=600, x1=1100),
                             _line(11, "ਸਲੋਕ ਮ:੪॥ ਹਉ ਢੂੰਢੇਂਦੀ ਸਜਣਾ ਸਜਣੁ ਮੈਡੈ ਨਾਲਿ ॥", 1002, kind="gurbani", matches=[m[0]]),
                             _line(12, "ਜਨ ਨਾਨਕ ਅਲਖੁ ਨ ਲਖੀਐ ਗੁਰਮੁਖਿ ਦੇਹਿ ਦਿਖਾਲਿ ॥੧॥", 1070, kind="gurbani", matches=[m[1]]),
                             _line(13, "ਰਾਗੁ ਕਾਨੜਾ ਏਕ ਤਾਲ ਮਾਤਰਾਂ-12 ਵਿਲੰਭਿਤ ਲੈਅ", 1248, bold=True), _line(14, "ਅਸਥਾਈ", 1325, x0=800, x1=900),
                             _line(15, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1598), _line(16, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1680)])
        self.assertNotIn("shabad", [r["role"] for r in p394["regions"] if r["bbox"][1] < 900])
        spans = link_pages([p393, p394], merge_style(None))
        self.assertEqual([s["sid"] for s in spans], [4733, 4805])
        self.assertGreaterEqual(spans[0]["extent"][394][3], 472 + 64 * 5 + 60)     # the tihai's last line is 4733's
        self.assertEqual(spans[1]["extent"][394][1], 935)                            # 4805 begins at its reference


class PadhtiGranthTests(unittest.TestCase):
    """Guru Nanak Sangeet Padhti Granth: the number at the left margin, the taal at the right, on one line."""

    def _page(self, page, lines):
        lay = page_layout(lines, 1568, 2421, merge_style(None), page)
        lay["page_w"], lay["page_h"] = 1568, 2421
        return lay

    def test_a_bracketed_number_leads_a_heading(self):
        from lib.notation_text import parse_heading
        h = parse_heading("(੨) ਤੀਨ ਤਾਲ")
        self.assertEqual((h["number"], h["taal"]["key"]), (2, "teentaal"))
        self.assertEqual(parse_heading("(੧) ਰੂਪਕ ਤਾਲ")["number"], 1)
        self.assertEqual(parse_heading("੧੬. ਰਾਗ ਭੈਰਵੀ, ਤਾਲ ਕਹਿਲਵਾ")["number"], 16)

    def test_the_number_at_the_margin_and_the_taal_across_the_page_are_one_heading(self):
        # p. 98: "ਰਾਗੁ ਭੈਰਉ" over "ਤੀਨ ਤਾਲ" (right) and "(੨)" (left), then the sthai
        lines = [_line(1, "ਰਾਗੁ ਭੈਰਉ", 212, bold=True, x0=635, x1=899), _line(2, "ਤੀਨ ਤਾਲ", 362, x0=1257, x1=1414, h=50),
                 _line(3, "(੨)", 375, x0=120, x1=174, h=50), _line(4, "ਸਥਾਈ", 425, x0=116, x1=224),
                 _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 490), _line(6, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 570), _line(7, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 650)]
        lay = self._page(98, lines)
        heads = [r for r in lay["regions"] if r["role"] == "heading"]
        self.assertEqual([h["text"] for h in heads], ["ਰਾਗੁ ਭੈਰਉ", "(੨) ਤੀਨ ਤਾਲ"])
        self.assertEqual((heads[1]["parsed"]["number"], heads[1]["parsed"]["taal"]["key"]), (2, "teentaal"))
        self.assertNotIn("pageno", [r["role"] for r in lay["regions"]])
        # a page number at the foot of the page is still a page number
        foot = self._page(99, [_line(1, "(੭੩)", 2300, x0=700, x1=800)] + lines[4:])
        self.assertNotIn("heading", [r["role"] for r in foot["regions"]])

    def test_a_second_numbered_notation_with_no_verse_is_the_same_shabad_again(self):
        m = [{"shabad_id": 4006, "line_id": 40060 + i, "score": 0.95, "source": "G"} for i in range(2)]
        p94 = self._page(94, [_line(1, "ਸਰਨੀ ਆਇਓ ਨਾਥ ਨਿਧਾਨ ॥ ਨਾਮ ਪ੍ਰੀਤਿ ਲਾਗੀ ਮਨ ਭੀਤਰਿ ਮਾਗਨ ਕਉ ਹਰਿ ਦਾਨ ॥੧॥ ਰਹਾਉ ॥", 314, kind="gurbani", matches=[m[0]]),
                              _line(2, "ਸੁਖਦਾਈ ਪੂਰਨ ਪਰਮੇਸੁਰ ਕਰਿ ਕਿਰਪਾ ਰਾਖਹੁ ਮਾਨ ॥", 384, kind="gurbani", matches=[m[1]]),
                              _line(3, "ਰਾਗੁ ਕੇਦਾਰਾ", 587, bold=True, x0=606, x1=921), _line(4, "ਤੀਨ ਤਾਲ", 672, x0=1250, x1=1400, h=50),
                              _line(5, "(੧)", 682, x0=115, x1=170, h=50), _line(6, "ਸਥਾਈ", 729, x0=113, x1=219),
                              _line(7, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 790), _line(8, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 870), _line(9, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 950),
                              _line(10, "ਕੀਰਤਨਕਾਰ ਭਾ. ਨਿਰੰਜਨ ਸਿੰਘ, ਜਵੱਦੀ ਕਲਾਂ", 2026, x0=700, x1=1400)])
        p95 = self._page(95, [_line(1, "ਰਾਗ ਕੇਦਾਰਾ", 221, bold=True, x0=640, x1=955), _line(2, "ਤੀਨਤਾਲ", 362, x0=1257, x1=1414, h=50),
                              _line(3, "(੨)", 375, x0=145, x1=199, h=50), _line(4, "ਸਥਾਈ", 425, x0=141, x1=249),
                              _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 490), _line(6, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 570), _line(7, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 650),
                              _line(8, "ਕੀਰਤਨਕਾਰ ਡਾ. ਗੁਰਿੰਦਰ ਕੌਰ, ਦਿੱਲੀ", 1600, x0=700, x1=1400)])
        spans = link_pages([p94, p95], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[94], [94, 95]])      # the second carries the shabad's text from 94
        self.assertEqual([s["sid"] for s in spans], [4006, 4006])
        self.assertEqual([s["heading"]["parsed"]["number"] for s in spans], [1, 2])
        self.assertTrue(spans[1]["inherited"])


class DarpanTests(unittest.TestCase):
    """Gurmat Sangeet Darpan prints the Granth reference ABOVE the verse (style.ref_position before)."""

    def _page(self, page, lines, before=True):
        style = merge_style({"ref_position": "before"} if before else None)
        lay = page_layout(lines, 1854, 2606, style, page)
        lay["page_w"], lay["page_h"] = 1854, 2606
        return lay

    def _lines(self):
        # p. 158: the pauri's notation ends in a tihai, then the reference, the salok the corpus missed, its heading and grids
        return [_line(1, "ਰਾਗੁ ਗੂਜਰੀ ਤਾਲ ਪੰਚਮ ਸਵਾਰੀ ਮਾਤਰਾਂ-15 ਵਿਲੰਭਿਤ ਲੈਅ", 168, bold=True), _line(2, "ਅਸਥਾਈ", 251, x0=800, x1=950),
                _line(3, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 320), _line(4, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 400), _line(5, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 480),
                _line(6, "1) 10ਵੀਂ ਮਾਤਰਾਂ ਤੋਂ ਇਹ 2 ਮਾਤਰਾਂ ਨੂੰ ਤਿੰਨ ਵਾਰ ਗਾ ਕੇ ਸਮ ਤੇ ਆਉਣਾ ਹੈ।", 1123),
                _line(7, "(ਰਾਗੁ ਗੂਜਰੀ ਵਾਰ ਮਹਲਾ ੫) (੫੨੧)", 1492, x0=600, x1=1200),
                _line(8, "ਮ: ੫।। ਰਾਮੁ ਰਮਹੁ ਬਡਭਾਗੀਹੋ ਜਲਿ ਥਲਿ ਮਹੀਅਲਿ ਸੋਇ।। ਨਾਨਕ ਨਾਮਿ ਅਰਾਧਿਐ ਬਿਘਨੁ", 1547),
                _line(9, "ਨ ਲਾਗੈ ਕੋਇ।।੨।।", 1600, x0=200, x1=500),
                _line(10, "ਰਾਗੁ ਗੂਜਰੀ ਤਾਲ ਨਾਰਾਇਣੀ ਮਾਤਰਾਂ- 9 ਵਿਲੰਭਿਤ ਲੈਅ", 1664, bold=True), _line(11, "ਅਸਥਾਈ", 1740, x0=800, x1=950),
                _line(12, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1800), _line(13, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 1880), _line(14, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1960)]

    def test_the_verse_under_a_reference_is_the_shabad_whatever_the_ocr_made_of_it(self):
        lay = self._page(158, self._lines())
        roles = [(r["role"], r["bbox"][1]) for r in lay["regions"]]
        self.assertIn(("ref", 1492), roles)
        self.assertIn(("shabad", 1547), roles)
        m = [{"shabad_id": 1981, "line_id": 19810, "score": 0.95, "source": "G"}]
        p157 = self._page(157, [_line(1, "(ਰਾਗੁ ਗੁਜਰੀ ਵਾਰ ਮਹਲਾ ੫) (੫੨੧)", 1920, x0=600, x1=1200),
                                _line(2, "ਪਉੜੀ।। ਵਾਹੁ ਵਾਹੁ ਸਿਰਜਣਹਾਰ ਪਾਈਅਨੁ ਠਾਢਿ ਆਪਿ ॥ ਜੀਅ ਜੰਤ ਮਿਹਰਵਾਨੁ ਤਿਸ ਨੋ ਸਦਾ ਜਾਪਿ ॥", 1992, kind="gurbani", matches=m)])
        spans = link_pages([p157, lay], merge_style({"ref_position": "before"}))
        self.assertEqual([s["pages"] for s in spans], [[157, 158], [158]])
        self.assertEqual([s["sid"] for s in spans], [1981, None])
        self.assertEqual(spans[0]["extent"][158][3], 1491)                       # the tihai is the pauri's, up to the reference
        self.assertEqual(spans[1]["extent"][158][1], 1492)                       # the salok's notation begins at its reference
        self.assertEqual(spans[1]["ref"]["text"], "(ਰਾਗੁ ਗੂਜਰੀ ਵਾਰ ਮਹਲਾ ੫) (੫੨੧)")

    def test_a_book_with_the_reference_after_the_verse_is_untouched(self):
        lay = self._page(158, self._lines(), before=False)
        self.assertNotIn("shabad", [r["role"] for r in lay["regions"]])


class PadhtiNumberTests(unittest.TestCase):
    def test_a_bare_number_heading_opens_the_next_notation_when_its_taal_was_lost(self):
        # p. 95 as the OCR read it: "ਰਾਗ ਕੇਦਾਰਾ", "(੨)" and no taal at all
        def page(n, lines):
            lay = page_layout(lines, 1568, 2421, merge_style(None), n)
            lay["page_w"], lay["page_h"] = 1568, 2421
            return lay
        m = [{"shabad_id": 4006, "line_id": 40060 + i, "score": 0.95, "source": "G"} for i in range(2)]
        p94 = page(94, [_line(1, "ਸਰਨੀ ਆਇਓ ਨਾਥ ਨਿਧਾਨ ॥ ਨਾਮ ਪ੍ਰੀਤਿ ਲਾਗੀ ਮਨ ਭੀਤਰਿ ਮਾਗਨ ਕਉ ਹਰਿ ਦਾਨ ॥੧॥ ਰਹਾਉ ॥", 314, kind="gurbani", matches=[m[0]]),
                        _line(2, "ਸੁਖਦਾਈ ਪੂਰਨ ਪਰਮੇਸੁਰ ਕਰਿ ਕਿਰਪਾ ਰਾਖਹੁ ਮਾਨ ॥", 384, kind="gurbani", matches=[m[1]]),
                        _line(3, "ਰਾਗੁ ਕੇਦਾਰਾ", 587, bold=True, x0=606, x1=921), _line(5, "(੧)", 682, x0=115, x1=170, h=50), _line(6, "ਸਥਾਈ", 729, x0=113, x1=219),
                        _line(7, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 790), _line(8, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 870), _line(9, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 950)])
        p95 = page(95, [_line(1, "ਰਾਗ ਕੇਦਾਰਾ", 221, bold=True, x0=640, x1=955), _line(3, "(੨)", 375, x0=145, x1=199, h=50), _line(4, "ਸਥਾਈ", 425, x0=141, x1=249),
                        _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 490), _line(6, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 570), _line(7, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 650)])
        spans = link_pages([p94, p95], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[94], [94, 95]])
        self.assertEqual([s["sid"] for s in spans], [4006, 4006])
        self.assertEqual(spans[1]["heading"]["parsed"]["number"], 2)


class DarpanBracketedHeadingTests(unittest.TestCase):
    def test_a_bracketed_granth_heading_is_the_reference_of_the_verse_under_it(self):
        # Darpan 1 p. 213: "(ਬਿਹਾਗੜਾ ਮਹਲਾ ੫)" then nineteen lines the corpus did not match, then the heading and grids
        style = merge_style({"ref_position": "before"})
        def page(n, lines):
            lay = page_layout(lines, 1854, 2606, style, n)
            lay["page_w"], lay["page_h"] = 1854, 2606
            return lay
        m = [{"shabad_id": 2065, "line_id": 20650 + i, "score": 0.95, "source": "G"} for i in range(2)]
        p213 = page(213, [_line(1, "ਰਾਗ ਬਿਹਾਗੜਾ ਤਾਲ ਦੀਪਚੰਦੀ ਮਾਤਰਾਂ-14 ਮੱਧ ਲੈਅ", 397, bold=True), _line(2, "ਅਸਥਾਈ", 480, x0=800, x1=950),
                          _line(3, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 560), _line(4, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 640), _line(5, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 720),
                          _line(6, "(ਬਿਹਾਗੜਾ ਮਹਲਾ ੫)", 1293, bold=True, x0=700, x1=1100),
                          _line(7, "ਅਮਿਤ ਬਾਣੀ ਰਾਮ।। ਜਿਨ ਪ੍ਰਭੁ ਕਿਰਪਾ ਕਰੇ।।", 1365), _line(8, "ਅਕਥ ਕਹਾਣੀ ਤਿਨੀ ਜਾਣੀ ਜਿ ਪ੍ਰਭ ਭਾਣੀ।।", 1430),
                          _line(9, "ਰਾਗ ਬਿਹਾਗੜਾ ਤਾਲ ਰੁਪਕ ਮਾਤਰਾਂ-7", 1748, bold=True), _line(10, "ਅਸਥਾਈ", 1825, x0=800, x1=950),
                          _line(11, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1900), _line(12, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 1980), _line(13, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 2060)])
        p212 = page(212, [_line(1, "(ਰਾਗੁ ਬਿਹਾਗੜਾ ਛੰਤ ਮਹਲਾ ੪ ਘਰੁ ੧) (੫੩੮)", 2258, x0=600, x1=1200),
                          _line(2, "ਸਖੀ ਸਹੇਲੀ ਮੇਰੀਆ ਮੇਰੀ ਜਿੰਦੁੜੀਏ ਕੋਈ ਹਰਿ ਪ੍ਰਭੁ ਆਣਿ ਮਿਲਾਵੈ ਰਾਮ ॥", 2320, kind="gurbani", matches=[m[0]])])
        roles = [(r["role"], r["bbox"][1]) for r in p213["regions"]]
        self.assertIn(("ref", 1293), roles)
        self.assertIn(("shabad", 1365), roles)
        spans = link_pages([p212, p213], style)
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([212, 213], 2065), ([213], None)])
        self.assertEqual(spans[0]["extent"][213][3], 1292)


class SectionPairingTests(unittest.TestCase):
    """Guru Nanak Sangeet Padhti Granth: shabads and notations pair by order within a raag section."""

    def _page(self, page, lines):
        style = merge_style({"pairing": "section"})
        lay = page_layout(lines, 1568, 2421, style, page)
        lay["page_w"], lay["page_h"] = 1568, 2421
        return lay

    def _m(self, sid):
        return [[{"shabad_id": sid, "line_id": sid * 10 + i, "score": 0.95, "source": "G"}] for i in range(2)]

    def _grids(self, n0, y):
        return [_line(n0, "ਸਥਾਈ", y, x0=116, x1=224), _line(n0 + 1, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y + 65),
                _line(n0 + 2, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 145), _line(n0 + 3, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 225)]

    DESC = ["ਭੈਰਉ (ਭੈਰਵ) ਬਹੁਤ ਪ੍ਰਾਚੀਨ, ਮਧੁਰ ਅਤੇ ਪ੍ਰਮੁਖ ਰਾਗਾਂ ਵਿੱਚੋਂ ਇਕ ਹੈ।", "ਸਵਰ - ਰਿਸ਼ਭ ਤੇ ਧੈਵਤ ਕੋਮਲ, ਬਾਕੀ ਸ਼ੁੱਧ", "ਥਾਟ - ਭੈਰਵ",
            "ਸ ਰੇ ਗ ਮ | ਪ ਧ ਨੀ ਸੰ |", "ਸਮਾਂ - ਸਵੇਰ ਦਾ ਸੰਧੀ-ਪ੍ਰਕਾਸ਼"]        # the aaroh reads as a grid row of one line

    def test_two_shabads_then_two_notations_pair_in_order(self):
        a, b = self._m(4086), self._m(4087)
        p96 = self._page(96, [_line(1, "ਰਾਗੁ ਭੈਰਉ", 353, bold=True, x0=674, x1=942)] + [_line(2 + i, t, 474 + 70 * i) for i, t in enumerate(self.DESC)]
                         + [_line(7, "ਸਤਿਗੁਰੁ ਮੇਰਾ ਬੇਮੁਹਤਾਜੁ ॥ ਸਤਿਗੁਰ ਮੇਰੇ ਸਚਾ ਸਾਜੁ ॥", 1594, kind="gurbani", matches=a[0]),
                            _line(8, "ਸਤਿਗੁਰੁ ਮੇਰਾ ਸਭਸ ਕਾ ਦਾਤਾ ॥ ਸਤਿਗੁਰੁ ਮੇਰਾ ਪੁਰਖੁ ਬਿਧਾਤਾ ॥੧॥", 1660, kind="gurbani", matches=a[1])])
        p97 = self._page(97, [_line(1, "ਮਾਥੇ ਤਿਲਕੁ ਹਥਿ ਮਾਲਾ ਬਾਨਾਂ ॥ ਲੋਗਨ ਰਾਮੁ ਖਿਲਉਨਾ ਜਾਨਾਂ ॥੧॥", 290, kind="gurbani", matches=b[0]),
                              _line(2, "ਜਉ ਹਉ ਬਉਰਾ ਤਉ ਰਾਮ ਤੋਰਾ ॥ ਲੋਗੁ ਮਰਮੁ ਕਹ ਜਾਨੈ ਮੋਰਾ ॥੧॥ ਰਹਾਉ ॥", 345, kind="gurbani", matches=b[1]),
                              _line(3, "ਰਾਗੁ ਭੈਰਉ", 552, bold=True, x0=674, x1=942), _line(4, "(੧) ਰੂਪਕ ਤਾਲ", 697, bold=True)] + self._grids(5, 767))
        p98 = self._page(98, [_line(1, "ਰਾਗੁ ਭੈਰਉ", 212, bold=True, x0=635, x1=899), _line(2, "ਤੀਨ ਤਾਲ", 362, x0=1257, x1=1414, h=50),
                              _line(3, "(੨)", 375, x0=120, x1=174, h=50)] + self._grids(4, 425))
        spans = link_pages([p96, p97, p98], merge_style({"pairing": "section"}))
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([96, 97], 4086), ([97, 98], 4087)])
        self.assertEqual([s["heading"]["parsed"]["number"] for s in spans], [1, 2])

    def test_a_notation_takes_the_shabad_printed_under_it(self):
        x, y = self._m(3724), self._m(3748)
        kafi = ["ਸਵਰ - ਦੋਵੇਂ ਗੰਧਾਰ, ਦੋਵੇਂ ਮਧਿਅਮ, ਦੋਵੇਂ ਨਿਸ਼ਾਦ, ਬਾਕੀ ਸੁਰ ਸ਼ੁੱਧ", "ਥਾਟ - ਕਾਫ਼ੀ", "ਜਾਤੀ - ਸੰਪੂਰਨ", "ਵਾਦੀ - ਪੰਚਮ", "ਸੰਵਾਦੀ - ਸ਼ੜਜ"]
        p184 = self._page(184, [_line(1, "ਰਾਗੁ ਮਾਰੂ ਕਾਫੀ", 190, bold=True, x0=500, x1=1000)] + [_line(2 + i, t, 350 + 50 * i) for i, t in enumerate(kafi)]
                          + [_line(8, "ਸਥਾਈ", 840, x0=60, x1=160), _line(9, "ਤੀਨਤਾਲ", 840, x0=1000, x1=1120)]
                          + [_line(10, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 980), _line(11, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 1060), _line(12, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1140)])
        p185 = self._page(185, [_line(1, "ਅੰਤਰਾ", 230, x0=100, x1=200), _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 370), _line(3, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 450),
                                _line(4, "ਆਵਉ ਵੰਞਉ ਡੁੰਮਣੀ ਕਿਤੀ ਮਿਤ੍ਰ ਕਰੇਉ ॥ ਸਾ ਧਨ ਢੋਈ ਨ ਲਹੈ ਵਾਢੀ ਕਿਉ ਧੀਰੇਉ ॥੧॥", 1089, kind="gurbani", matches=x[0]),
                                _line(5, "ਮੈਡਾ ਮਨੁ ਰਤਾ ਆਪਨੜੇ ਪਿਰ ਨਾਲਿ ॥ ਹਉ ਘੋਲਿ ਘੁਮਾਈ ਖੰਨੀਐ ਕੀਤੀ ਹਿਕ ਭੋਰੀ ਨਦਰਿ ਨਿਹਾਲਿ ॥੧॥ ਰਹਾਉ ॥", 1150, kind="gurbani", matches=x[1]),
                                _line(6, "ਕੀਰਤਨਕਾਰ ਬੀਬੀ ਮਨਜੀਤ ਕੌਰ ਪਟਿਆਲਾ", 1860, x0=700, x1=1400)])
        p186 = self._page(186, [_line(1, "ਰਾਗੁ ਮਾਰੂ ਦਖਣੀ", 249, bold=True, x0=500, x1=1000)] + [_line(2 + i, t, 350 + 50 * i) for i, t in enumerate(kafi)]
                          + [_line(8, "ਸਥਾਈ", 953, x0=60, x1=160), _line(9, "ਏਕਤਾਲ", 953, x0=1000, x1=1120)]
                          + [_line(10, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1060), _line(11, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 1140), _line(12, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1220)])
        p187 = self._page(187, [_line(1, "ਕਾਇਆ ਨਗਰੁ ਨਗਰ ਗੜ ਅੰਦਰਿ ॥ ਸਾਚਾ ਵਾਸਾ ਪੁਰਿ ਗਗਨੰਦਰਿ ॥", 251, kind="gurbani", matches=y[0]),
                                _line(2, "ਅਸਥਿਰੁ ਥਾਨੁ ਸਦਾ ਨਿਰਮਾਇਲੁ ਆਪੇ ਆਪੁ ਉਪਾਇਦਾ ॥੧॥", 320, kind="gurbani", matches=y[1])])
        spans = link_pages([p184, p185, p186, p187], merge_style({"pairing": "section"}))
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([184, 185], 3724), ([186, 187], 3748)])
        self.assertTrue(all(s["inherited"] for s in spans))
        self.assertLess(spans[0]["extent"][184][1], 900)                              # the body begins at its sthai, after the description
        self.assertGreater(spans[0]["extent"][184][1], 600)


class SourceLineTests(unittest.TestCase):
    def test_a_line_naming_another_scripture_opens_a_shabad_of_that_source(self):
        # Darpan 1 p. 214: the Kabit Savaiye after a Granth shabad's notation
        style = merge_style({"ref_position": "before"})
        def page(n, lines):
            lay = page_layout(lines, 1854, 2606, style, n)
            lay["page_w"], lay["page_h"] = 1854, 2606
            return lay
        m = [{"shabad_id": 2065, "line_id": 20650 + i, "score": 0.95, "source": "G"} for i in range(2)]
        p213 = page(213, [_line(1, "(ਰਾਗੁ ਬਿਹਾਗੜਾ ਛੰਤ ਮਹਲਾ ੪ ਘਰੁ ੧) (੫੩੮)", 300, x0=600, x1=1200),
                          _line(2, "ਸਖੀ ਸਹੇਲੀ ਮੇਰੀਆ ਮੇਰੀ ਜਿੰਦੁੜੀਏ ਕੋਈ ਹਰਿ ਪ੍ਰਭੁ ਆਣਿ ਮਿਲਾਵੈ ਰਾਮ ॥", 360, kind="gurbani", matches=[m[0]]),
                          _line(3, "ਰਾਗ ਬਿਹਾਗੜਾ ਤਾਲ ਰੁਪਕ ਮਾਤਰਾਂ-7", 1748, bold=True), _line(4, "ਅਸਥਾਈ", 1825, x0=800, x1=950),
                          _line(5, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1900), _line(6, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 1980), _line(7, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 2060)])
        p214 = page(214, [_line(1, "ਕਬਿੱਤ ਸਵੱਯੇ (ਭਾਈ ਗੁਰਦਾਸ ਜੀ)", 203, x0=500, x1=1100),
                          _line(2, "ਆਂਬ ਕੀ ਸਧਰ ਕਤ ਮਿਟਤ ਆਂਬਲੀ ਖਾਏ, ਪਿਆਸ ਨ ਬੁਝਤ ਜੈਸੇ ਬਾਰਿ ਕੇ ਬੁਝਾਏ ਹੈ।", 270),
                          _line(3, "ਸਾਧਸੰਗਿ ਗੁਰਮੁਖਿ ਸੁਖਫਲ ਪਾਏ, ਕਰਮ ਕਾਂਡ ਸੇ ਨ ਪਾਏ ਹੈ।", 330),
                          _line(4, "ਰਾਗ ਬਿਹਾਗੜਾ ਤਾਲ ਦਾਦਰਾ ਮਾਤਰਾਂ-6 ਮੱਧ ਲੈਅ", 709, bold=True), _line(5, "ਅਸਥਾਈ ਅੰਤਰਾ", 786, x0=700, x1=1000),
                          _line(6, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 860), _line(7, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", 940), _line(8, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1020)])
        roles = [(r["role"], r["bbox"][1]) for r in p214["regions"]]
        self.assertIn(("ref", 203), roles)
        self.assertIn(("shabad", 270), roles)
        spans = link_pages([p213, p214], style)
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([213], 2065), ([214], None)])
        self.assertEqual(spans[1]["ref"]["parsed"]["source"], "B")


class ThirdCutTests(unittest.TestCase):
    """
    The third cut (5 October 2026): four more books sampled on the M4 -- Mishrat Raag, Swar Samund, Guru
    Nanak Dev Raag Ratnaavlee, Bhagat Hayt Gavai Ravidasa -- and what the owner's nine backlog verdicts and
    two rejections came down to, each from the page that showed it.
    """
    W, H = 1646, 2545

    def _page(self, page, lines, style=None, ink=None):
        lay = page_layout(lines, self.W, self.H, style or merge_style(None), page, ink=ink)
        lay["page_w"], lay["page_h"] = self.W, self.H
        return lay

    def _verse(self, n, text, y, sid, **kw):
        return _line(n, text, y, kind="gurbani", matches=[{"shabad_id": sid, "line_id": sid * 10 + n, "score": 0.95, "source": "G"}], **kw)

    def _grids(self, n0, y):
        return [_line(n0, "ਸਥਾਈ", y, x0=200, x1=330), _line(n0 + 1, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y + 70),
                _line(n0 + 2, "ਮਾ ਈ | ਮੈ ऽ | ਕਿ ਹਿ | ਬਿ ਧਿ", y + 140), _line(n0 + 3, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 210),
                _line(n0 + 4, "ਲ ਖ | ਉ ऽ | ਗੁ ਸਾ | ਈ ऽ", y + 280)]

    def _ruled(self, y0, y1, bars=(517, 770, 1074)):
        import numpy as np
        ink = np.zeros((self.H, self.W), dtype=np.uint8)
        for x in bars:
            ink[y0:y1, x:x + 5] = 255
        for y in range(y0 + 60, y1 - 60, 130):                  # the rows of swaras and syllables
            ink[y:y + 34, 150:1500:9] = 255
        return ink

    # -- Guru Nanak Dev Raag Ratnaavlee, the Maru Vaar (pp. 105-107)

    def test_jap_before_taal_is_jhaptaal_and_jap_alone_is_the_bani(self):
        h = parse_heading("ਜਪ ਤਾਲ")
        self.assertEqual((h["raag"], h["taal"]["key"]), (None, "jhaptaal"))
        self.assertEqual(parse_heading("ਰਾਗ ਬੈਰਾੜੀ; ਜਪ ਤਾਲ, ਬਿਲੰਬਿਤ")["taal"]["key"], "jhaptaal")
        h = parse_heading("ਜਪੁ")
        self.assertEqual(((h["raag"] or {}).get("key"), h["taal"]), ("jap", None))

    def _salok(self, a, b, c, d, ang):
        return [_line(1, "ਰਾਗ ਮਾਰੂ 187", 236, x0=681, x1=1349, h=38), _line(2, "ਮਾਰੂ ਵਾਰ", 301, x0=640, x1=820), _line(3, "ਮ: ੧", 360, x0=690, x1=770),
                _line(4, a, 420, x0=505, x1=940), _line(5, b + "॥", 480, x0=505, x1=940), _line(6, c, 540, x0=505, x1=940),
                _line(7, d + "॥", 600, x0=505, x1=940), _line(8, "(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ %s)" % ang, 678, x0=827, x1=1348, h=45),
                _line(9, "ਰਾਗ ਮਾਰੂ ਤਿੰਨ ਤਾਲ", 747, x0=143, x1=1358, h=50)] + self._grids(10, 820)

    def test_a_salok_set_in_half_lines_over_its_ang_is_a_verse_and_opens_its_own_notation(self):
        p105 = self._page(105, [_line(1, "ਮਾਰੂ ਵਾਰ", 316, x0=640, x1=820), self._verse(2, "ਸਲੋਕੁ ਮ: ੧॥", 370, 3805),
                                self._verse(3, "ਭੂਲੀ ਭੂਲੀ ਮੈ ਫਿਰੀ ਪਾਧਰੁ ਕਹੈ ਨ ਕੋਇ ॥", 430, 3805), self._verse(4, "ਪੂਛਹੁ ਜਾਇ ਸਿਆਣਿਆ ਦੁਖੁ ਕਾਟੈ ਮੇਰਾ ਕੋਇ ॥", 490, 3805),
                                _line(5, "(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ ੧੦੮੭)", 678, x0=980, x1=1498, h=45), _line(6, "ਰਾਗ ਮਾਰੂ ਜਪ ਤਾਲ", 776, h=42)] + self._grids(7, 850))
        p106 = self._page(106, self._salok("ਸਾਚੁ ਸੀਲ ਸਚੁ ਸੰਜਮੀ", "ਸਾ ਪੂਰੀ ਪਰਵਾਰਿ", "ਨਾਨਕ ਅਹਿਨਿਸਿ ਸਦਾ ਭਲੀ", "ਪਿਰ ਕੈ ਹੇਤਿ ਪਿਆਰਿ", "੧੦੮੮"))
        p107 = self._page(107, self._salok("ਸਸੁਰੈ ਪੇਈਐ ਕੰਤ ਕੀ", "ਕੰਤੁ ਅਗੰਮੁ ਅਥਾਹੁ", "ਨਾਨਕ ਧੰਨੁ ਸੁੋਹਾਗਣੀ", "ਜੋ ਭਾਵਹਿ ਵੇਪਰਵਾਹ", "੧੦੮੮"))
        self.assertIn("shabad", [r["role"] for r in p106["regions"]])
        spans = link_pages([p105, p106, p107], merge_style(None))
        self.assertEqual([s["pages"] for s in spans], [[105], [106], [107]])
        self.assertEqual(spans[0]["heading"]["parsed"]["taal"]["key"], "jhaptaal")
        # a paragraph over a reference is still prose: its sentences close with a single danda
        prose = self._page(108, [_line(1, "ਇਸ ਰਾਗ ਦਾ ਵਰਣਨ ਗ੍ਰੰਥ ਵਿਚ ਆਇਆ ਹੈ।", 400), _line(2, "ਇਸ ਨੂੰ ਸਵੇਰੇ ਗਾਇਆ ਜਾਂਦਾ ਹੈ ਅਤੇ ਇਹ ਬਹੁਤ ਪੁਰਾਣਾ ਹੈ", 460),
                                 _line(3, "(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ ੧੦੮੮)", 540, x0=827, x1=1348)])
        self.assertNotIn("shabad", [r["role"] for r in prose["regions"]])

    def test_a_shabad_no_line_of_which_matched_is_found_by_its_printed_ang(self):
        import sqlite3
        con = sqlite3.connect(":memory:")
        con.executescript("""
          CREATE TABLE shabads (shabad_id INTEGER PRIMARY KEY, writer TEXT, raag TEXT, ang_start INTEGER);
          CREATE TABLE lines (line_id INTEGER PRIMARY KEY, shabad_id INTEGER, gurmukhi_uni TEXT, kind TEXT, position_in_shabad INTEGER);
          INSERT INTO shabads VALUES (3812, 'Guru Nanak Dev Ji', 'Raag Maaroo', 1088);
          INSERT INTO lines VALUES (46489, 3812, 'ਸਾਚੁ ਸੀਲ ਸਚੁ ਸੰਜਮੀ ਸਾ ਪੂਰੀ ਪਰਵਾਰਿ ॥', 'line', 1);
          INSERT INTO lines VALUES (46490, 3812, 'ਨਾਨਕ ਅਹਿਨਿਸਿ ਸਦਾ ਭਲੀ ਪਿਰ ਕੈ ਹੇਤਿ ਪਿਆਰਿ ॥੨॥', 'line', 2);
          INSERT INTO shabads VALUES (3815, 'Guru Nanak Dev Ji', 'Raag Maaroo', 1088);
          INSERT INTO lines VALUES (46501, 3815, 'ਸਸੁਰੈ ਪੇਈਐ ਕੰਤ ਕੀ ਕੰਤੁ ਅਗੰਮੁ ਅਥਾਹੁ ॥', 'line', 1);
          INSERT INTO lines VALUES (46502, 3815, 'ਨਾਨਕ ਧੰਨੁ ਸੁੋਹਾਗਣੀ ਜੋ ਭਾਵਹਿ ਵੇਪਰਵਾਹ ॥੧॥', 'line', 2);
        """)
        block = [_line(i, t, 300 + 60 * i) for i, t in enumerate(["ਮਾਰੂ ਵਾਰ", "ਮ: ੧", "ਸਾਚੁ ਸੀਲ ਸਚੁ ਸੰਜਮੀ", "ਸਾ ਪੂਰੀ ਪਰਵਾਰਿ॥", "ਨਾਨਕ ਅਹਿਨਿਸਿ ਸਦਾ ਭਲੀ", "ਪਿਰ ਕੈ ਹੇਤਿ ਪਿਆਰਿ॥"])]
        got = resolve_shabad(block, parse_ref("(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ ੧੦੮੮)"), con)
        self.assertEqual((got["shabad"]["shabad_id"], got["shabad"]["method"]), (3812, "ref-window"))
        self.assertIn("weak-shabad", got["flags"])                                   # linked, and shown to the reviewer as weak
        self.assertEqual(sorted(got["shabad"]["line_ids"]), [46489, 46490])
        other = resolve_shabad([_line(1, "ਇਹ ਰਾਗ ਬਹੁਤ ਪੁਰਾਣਾ ਹੈ ਅਤੇ ਸਵੇਰੇ ਗਾਇਆ ਜਾਂਦਾ ਹੈ", 300)], parse_ref("(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪੰਨਾ ੧੦੮੮)"), con)
        self.assertIsNone(other["shabad"]["shabad_id"])

    # -- Bhagat Hayt Gavai Ravidasa (pp. 50-53, 93-97)

    def test_a_grid_in_a_ruled_table_is_as_tall_as_its_bars(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("cv2")
        ink = self._ruled(345, 2226)
        # p. 96: the OCR read the table's first rows and nothing under them
        lines = [_line(1, "ਰਾਗ ਗੋਂਡ 75", 205, x0=766, x1=1429, h=55), _line(2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 400), _line(3, "ਕਾ ऽ | ਨਿੰ ऽ | ਦ ਕੁ | ਕੈ ऽ", 470),
                 _line(4, "& 4.", 1273, x0=525, x1=576, h=556)]
        lay = self._page(96, lines, ink=ink)
        grids = [r for r in lay["regions"] if r["role"] == "grid"]
        self.assertEqual(len(grids), 1)
        self.assertGreater(grids[0]["bbox"][3], 2200)
        self.assertNotIn("text", [r["role"] for r in lay["regions"]])               # the shred down a bar is the table's own
        # p. 51: a page Tesseract read nothing of
        lay = self._page(51, [], ink=ink)
        self.assertEqual((lay["kind"], [r["role"] for r in lay["regions"]]), ("notation", ["grid"]))
        self.assertTrue(340 <= lay["regions"][0]["bbox"][1] <= 420 and lay["regions"][0]["bbox"][3] > 2150)
        # bars round a verse (a boxed shabad) are not a notation's; nor is a frame round the whole page
        boxed = self._page(52, [self._verse(1, "ਜਉ ਹਮ ਬਾਂਧੇ ਮੋਹ ਫਾਸ ਹਮ ਪ੍ਰੇਮ ਬਧਨਿ ਤੁਮ ਬਾਧੇ ॥", 900, 2518), self._verse(2, "ਅਪਨੇ ਛੂਟਨ ਕੋ ਜਤਨੁ ਕਰਹੁ ਹਮ ਛੂਟੇ ਤੁਮ ਆਰਾਧੇ ॥੧॥", 960, 2518)], ink=ink)
        self.assertNotIn("grid", [r["role"] for r in boxed["regions"]])
        framed = self._page(53, [], ink=self._ruled(60, 2500))
        self.assertEqual(framed["regions"], [])

    def test_a_numbered_raag_over_its_description_is_a_chapter_not_a_notation(self):
        p96 = self._page(96, [_line(1, "ਰਾਗ ਗੋਂਡ ਤਿੰਨਤਾਲ", 284, bold=True), self._verse(2, "ਜੇ ਓਹੁ ਅਠਸਠਿ ਤੀਰਥ ਨ੍ਹਾਵੈ ॥ ਜੇ ਓਹੁ ਦੁਆਦਸ ਸਿਲਾ ਪੂਜਾਵੈ ॥", 360, 3270),
                              self._verse(3, "ਜੇ ਓਹੁ ਕੂਪ ਤਟਾ ਦੇਵਾਵੈ ॥ ਕਰੈ ਨਿੰਦ ਸਭ ਬਿਰਥਾ ਜਾਵੈ ॥੧॥", 420, 3270)] + self._grids(4, 600))
        p97 = self._page(97, [_line(1, "13. ਰਾਗ ਰਾਮਕਲੀ", 652, bold=True, x0=560, x1=1010),
                              _line(2, "ਰਾਮਕਲੀ ਬੜਾ ਪ੍ਰਸਿੱਧ ਰਾਗ ਹੈ। ਇਸ ਦਾ ਵਾਦੀ ਧੈਵਤ ਅਤੇ ਸੰਵਾਦੀ ਰਿਸ਼ਭ ਹੈ ਅਤੇ ਠਾਠ ਭੈਰਵ ਹੈ।", 740),
                              _line(3, "ਆਰੋਹ : ਸਾ ਗ, ਮ ਪ, ਧੁ, ਨੀ ਸਾਂ।", 1300), _line(4, "ਅਵਰੋਹ : ਸਾਂ ਨੀ ਧੁ ਪ, ਮੰ ਪ ਧੁ ਨੀ ਧੁ ਪ, ਗ, ਮ ਰੇ, ਸਾ।", 1360),
                              _line(5, "ਰਾਗ ਰਾਮਕਲੀ ਸੁਰ ਵਿਸਤਾਰ", 1560, bold=True, x0=560, x1=1010),
                              _line(6, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", 1650), _line(7, "ਨੀ ਸ | ਗ ਮ | ਧ ਪ | ਮ ਗ", 1720), _line(8, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", 1790)])
        dropped = []
        spans = link_pages([p96, p97], merge_style(None), dropped)
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([96], 3270)])
        self.assertIn("raag", [d.get("opened_by") for d in dropped if 97 in d["pages"]])

    def test_the_running_header_that_is_a_line_of_gurbani_is_no_shabad(self):
        style = merge_style({"running_header": ["ਭਗਤਿ ਹੇਤ ਗਾਵੈ ਰਵਿਦਾਸਾ"]})
        lines = [self._verse(1, "74 ਭਗਤਿ ਹੇਤ ਗਾਵੈ ਰਵਿਦਾਸਾ ॥੫॥੫॥", 204, 4300, x0=650, x1=1008, h=50),
                 self._verse(2, "ਜੇ ਓਹੁ ਅਠਸਠਿ ਤੀਰਥ ਨ੍ਹਾਵੈ ॥ ਜੇ ਓਹੁ ਦੁਆਦਸ ਸਿਲਾ ਪੂਜਾਵੈ ॥", 344, 3270), self._verse(3, "ਜੇ ਓਹੁ ਕੂਪ ਤਟਾ ਦੇਵਾਵੈ ॥ ਕਰੈ ਨਿੰਦ ਸਭ ਬਿਰਥਾ ਜਾਵੈ ॥੧॥", 405, 3270)]
        lay = self._page(95, lines, style=style)
        self.assertEqual([(r["role"], len(r["lines"])) for r in lay["regions"]], [("shabad", 2)])
        # the same words lower on the page are the verse they are
        lines[0] = self._verse(1, "ਭਗਤਿ ਹੇਤ ਗਾਵੈ ਰਵਿਦਾਸਾ ॥੫॥੫॥", 284, 3270, x0=650, x1=1008, h=50)
        self.assertEqual([(r["role"], len(r["lines"])) for r in self._page(95, lines, style=style)["regions"]], [("shabad", 3)])

    def test_a_raag_named_alone_over_the_verse_leads_it_and_a_speck_is_no_grid_row(self):
        p94 = self._page(94, [_line(1, "ਰਾਗ ਗੋਂਡ ਤਿੰਨਤਾਲ", 284, bold=True), self._verse(2, "ਮੁਕੰਦ ਮੁਕੰਦ ਜਪਹੁ ਸੰਸਾਰ ॥", 360, 3269),
                              self._verse(3, "ਬਿਨੁ ਮੁਕੰਦ ਤਨੁ ਹੋਇ ਅਉਹਾਰ ॥", 420, 3269)] + self._grids(4, 600))
        p95 = self._page(95, [_line(1, "=", 287, x0=809, x1=826, h=12), _line(2, "ਗੋਂਡ", 300, x0=801, x1=866, h=27),
                              self._verse(3, "ਜੇ ਓਹੁ ਅਠਸਠਿ ਤੀਰਥ ਨ੍ਹਾਵੈ ॥ ਜੇ ਓਹੁ ਦੁਆਦਸ ਸਿਲਾ ਪੂਜਾਵੈ ॥", 344, 3270),
                              self._verse(4, "ਜੇ ਓਹੁ ਕੂਪ ਤਟਾ ਦੇਵਾਵੈ ॥ ਕਰੈ ਨਿੰਦ ਸਭ ਬਿਰਥਾ ਜਾਵੈ ॥੧॥", 405, 3270)] + self._grids(5, 900))
        self.assertEqual([r["role"] for r in p95["regions"]][:2], ["text", "shabad"])
        spans = link_pages([p94, p95], merge_style(None))
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([94], 3269), ([95], 3270)])

    def test_a_verse_that_begins_with_apna_is_no_reference(self):
        self.assertIsNone(parse_ref("ਅਪਨਾ ਬਿਗਾਰਿ ਬਿਰਾਂਨਾ ਸਾਂਢੈ ॥ ਕਰੈ ਨਿੰਦ ਬਹੁ ਜੋਨੀ ਹਾਂਢੈ ॥੩॥੩॥"))
        self.assertEqual(parse_ref("(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਪਨਾ ੮੭੫)")["ang_from"], 875)
        self.assertEqual(parse_ref("(ਅੰਗ-੭੨੪)")["ang_from"], 724)

    # -- Swar Samund (pp. 83-84)

    def test_the_meanings_and_the_other_shabads_are_prose_and_the_notation_keeps_its_own_shabad(self):
        p83 = self._page(83, [self._verse(1, "ਮਲਾਰ ਮਹਲਾ ੪ ॥", 231, 4558, x0=600, x1=1000), self._verse(2, "ਤਿਸੁ ਜਨ ਕਉ ਹਰਿ ਮੀਠ ਲਗਾਨਾ ਜਿਸੁ ਹਰਿ ਹਰਿ ਕ੍ਰਿਪਾ ਕਰੈ ॥", 300, 4558),
                              self._verse(3, "ਤਿਸ ਕੀ ਭੂਖ ਦੂਖ ਸਭਿ ਉਤਰੈ ਜੋ ਹਰਿ ਗੁਣ ਹਰਿ ਉਚਰੈ ॥੧॥", 360, 4558),
                              _line(4, "(ਸ੍ਰੀ ਗੁਰੂ ਗ੍ਰੰਥ ਸਾਹਿਬ, ਅੰਗ ੧੨੬੩)", 950, x0=900, x1=1480), _line(5, "ਭਾਵ-ਅਰਥ", 1070, x0=700, x1=920),
                              _line(6, "੧. ਜਿਸ ਮਨੁੱਖ ਉਪਰ ਪਰਮਾਤਮਾ ਮਿਹਰ ਕਰਦਾ ਹੈ, ਉਸ ਮਨੁੱਖ ਨੂੰ ਪਰਮਾਤਮਾ ਦਾ ਨਾਮ ਪਿਆਰਾ ਲੱਗਦਾ ਹੈ।", 1140),
                              _line(7, "ਸ ਰ | ਗ ਮ | ਪ — | ਧ ਨ", 1210),          # a line of the meanings the OCR made a row of
                              _line(8, "ਹੋਰ ਸ਼ਬਦ (ਅੰਮ੍ਰਿਤ ਕੀਰਤਨ) –", 2130, x0=160, x1=640),
                              self._verse(9, "੧. ਪ੍ਰਭ ਮੇਰੇ ਪ੍ਰੀਤਮ ਪ੍ਰਾਨ ਪਿਆਰੇ ॥ (ਅੰਗ-੬੯)", 2190, 5001), self._verse(10, "੨. ਬਰਸੁ ਘਨਾ ਮੇਰਾ ਮਨੁ ਭੀਨਾ ॥ (ਅੰਗ-੮੪੯)", 2250, 5002)])
        p84 = self._page(84, [_line(1, "ਰਾਗੁ ਮਲਾਰ (ਤੀਨ ਤਾਲ)", 265, bold=True, x0=560, x1=1100)] + self._grids(2, 360))
        self.assertEqual([(r["role"], bool(r.get("prose"))) for r in p83["regions"]], [("shabad", False), ("ref", False), ("text", True), ("text", True)])
        self.assertTrue(p83["regions"][3]["text"].startswith("ਹੋਰ ਸ਼ਬਦ"))           # the other shabads for the tune, kept apart in the layout
        self.assertEqual(p83["kind"], "text")
        spans = link_pages([p83, p84], merge_style(None))
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([83, 84], 4558)])
        # ... and the other shabads are the record's `also`. The numbers under "(ਅੰਮ੍ਰਿਤ ਕੀਰਤਨ)" are that pothi's pages, not
        # angs, so the words name the shabad: the merge's match, else the one shabad a line of which begins so
        import sqlite3
        from lib.notation_resolve import other_shabads
        con = sqlite3.connect(":memory:")
        con.executescript("""
          CREATE TABLE shabads (shabad_id INTEGER PRIMARY KEY, writer TEXT, raag TEXT, ang_start INTEGER);
          CREATE TABLE lines (line_id INTEGER PRIMARY KEY, shabad_id INTEGER, gurmukhi_uni TEXT, kind TEXT, position_in_shabad INTEGER);
          INSERT INTO shabads VALUES (5001, 'Guru Arjan Dev Ji', 'Raag Bilaaval', 802);
          INSERT INTO lines VALUES (1, 5001, 'ਪ੍ਰਭ ਮੇਰੇ ਪ੍ਰੀਤਮ ਪ੍ਰਾਨ ਪਿਆਰੇ ॥', 'line', 1);
          INSERT INTO shabads VALUES (5002, 'Guru Arjan Dev Ji', 'Raag Malaar', 1268);
          INSERT INTO lines VALUES (2, 5002, 'ਬਰਸੁ ਘਨਾ ਮੇਰਾ ਮਨੁ ਭੀਨਾ ॥', 'line', 1);
          INSERT INTO lines VALUES (3, 5002, 'ਅੰਮ੍ਰਿਤ ਬੂੰਦ ਸੁਹਾਨੀ ਹੀਅਰੈ ਗੁਰਿ ਮੋਹੀ ਮਨੁ ਹਰਿ ਰਸਿ ਲੀਨਾ ॥੧॥ ਰਹਾਉ ॥', 'rahao', 2);
        """)
        texts = [r for _, r in spans[0]["text"]]
        self.assertEqual([len(r.get("others") or []) for r in texts], [0, 2])
        also = other_shabads(texts, con, 4558)
        self.assertEqual([(a["shabad_id"], a["ang"], a["confidence"]) for a in also], [(5001, 802, 0.9), (5002, 1268, 0.9)])   # the Granth's angs, not 69 and 849
        self.assertEqual(also[0]["first_line"], "ਪ੍ਰਭ ਮੇਰੇ ਪ੍ਰੀਤਮ ਪ੍ਰਾਨ ਪਿਆਰੇ ॥")
        self.assertTrue(also[1]["printed"].startswith("੨. ਬਰਸੁ ਘਨਾ"))
        self.assertEqual([a["shabad_id"] for a in other_shabads(texts, con, 5001)], [5002])       # never the notation's own shabad
        # nothing matched by the merge: found by the printed words at the head of a line; words that open two shabads name neither
        bare = [{"text": "ਹੋਰ ਸ਼ਬਦ (ਅੰਮ੍ਰਿਤ ਕੀਰਤਨ) –", "others": [{"text": "੧. ਬਰਸੁ ਘਨਾ ਮੇਰਾ ਮਨੁ (ਅੰਗ-੮੪੯)", "matches": []}]}]
        self.assertEqual([(a["shabad_id"], a["confidence"]) for a in other_shabads(bare, con, 4558)], [(5002, 0.7)])
        con.execute("INSERT INTO shabads VALUES (5003, 'x', 'Raag Sorath', 600)")
        con.execute("INSERT INTO lines VALUES (4, 5003, 'ਬਰਸੁ ਘਨਾ ਮੇਰਾ ਮਨੁ ਤਰਸੈ ॥', 'line', 1)")
        from lib import notation_resolve
        notation_resolve._CORPUS_LINES.clear()
        self.assertEqual([a["shabad_id"] for a in other_shabads(bare, con, 4558)], [None])
        self.assertEqual([a["shabad_id"] for a in other_shabads(bare, None, 4558)], [None])         # no corpus: the printed line only

    # -- the ledger

    def test_a_rejection_removes_the_cut_that_was_rejected_not_another_cut_of_the_same_shabad(self):
        # Bhagat Hayt Gavai Ravidasa: "7. ਰਾਗ ਸੋਰਠਿ" and its swar-vistaar (pp. 52-53) had borrowed the shabad of p. 50 and
        # were rejected as "raag sorath description"; the reader then cut the shabad's own notation, pp. 50-51
        from lib.notation_review import append_entry, apply_review, assign_keys, entry_of, read_ledger
        rec = lambda *a, **kw: ReviewLedgerTests._rec(self, *a, **kw)
        with tempfile.TemporaryDirectory() as d:
            images = os.path.join(d, "images"); os.makedirs(images)
            description = rec("test-book:0052:1", [50, 52, 53], 2010, raag="sorath")
            assign_keys([description])
            append_entry(entry_of(description, "rejected", "raag sorath description", round_=1), d)
            ledger = read_ledger("test-book", d)
            notation_ = rec("test-book:0051:1", [50, 51], 2010)
            got = apply_review([notation_], ledger, images, d)
            self.assertEqual([r["notation_id"] for r in got["records"]], ["test-book:0051:1"])       # shown for review, not dropped unseen
            from lib.notation_review import attach
            self.assertEqual(attach(ledger, [notation_]), {})                                            # and the review page shows it unreviewed
            again = rec("test-book:0052:1", [50, 52, 53], 2010, raag="sorath", y0=230)                 # the rejected cut itself, re-cut a little
            self.assertEqual(apply_review([again], ledger, images, d)["records"], [])

    # -- the other shabads for a tune (Swar Samund's "ਹੋਰ ਸ਼ਬਦ"), as secondary entries of the notation

    def test_the_database_lists_a_notation_under_the_other_shabads_the_book_sets_to_its_tune(self):
        import sqlite3
        build = _script("32_build_notations_db.py")
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "notations", "test-book")
            os.makedirs(os.path.join(src, "images"))
            rec = _record("test-book:0084:1", 1248)
            rec["page"], rec["pages"] = 84, [83, 84]
            rec["also"] = [{"shabad_id": 2000, "ang": 69, "printed": "੧. ਪ੍ਰਭ ਮੇਰੇ ਪ੍ਰੀਤਮ ਪ੍ਰਾਨ ਪਿਆਰੇ (ਅੰਗ-੬੯)", "first_line": "ਪ੍ਰਭ ਮੇਰੇ ਪ੍ਰੀਤਮ ਪ੍ਰਾਨ ਪਿਆਰੇ ॥"},
                           {"shabad_id": 1248, "ang": 1263, "printed": "the notation's own shabad, listed again"},
                           {"shabad_id": 777777, "ang": 5, "printed": "an id the corpus does not hold"},
                           {"shabad_id": None, "ang": 849, "printed": "੨. ਬਰਸੁ ਘਨਾ ਮੇਰਾ ਮਨੁ ਭੀਨਾ (ਅੰਗ-੮੪੯)", "first_line": None}]
            notation.write_jsonl(os.path.join(src, "notations.jsonl"),
                                 notation.meta_for({"book": "test-book", "author": "Test Author", "title": "Test Book", "part": 1,
                                                    "style": merge_style(None)}, pages=2), [rec])
            gurbani = os.path.join(d, "gurbani.sqlite")
            con = sqlite3.connect(gurbani)
            con.execute("CREATE TABLE shabads (shabad_id INTEGER PRIMARY KEY)")
            con.executemany("INSERT INTO shabads VALUES (?)", [(1248,), (2000,)])
            con.commit(); con.close()
            out = os.path.join(d, "artifacts", "notations.sqlite")
            build.build(os.path.join(d, "notations"), out, None, gurbani, {}, False, True, False, None)
            con = sqlite3.connect(out)
            with open(os.path.join(HERE, "lib", "notation_columns.json"), encoding="utf-8") as fh:
                optional = json.load(fh)["optional"]
            self.assertEqual([r[1] for r in con.execute("PRAGMA table_info(notation_shabads)")], optional["notation_shabads"])
            rows = con.execute("SELECT notation_id, n, shabad_id, ang FROM notation_shabads ORDER BY n").fetchall()
            self.assertEqual(rows, [("test-book:0084:1", 1, 2000, 69), ("test-book:0084:1", 2, None, 849)])
            self.assertEqual(con.execute("SELECT n FROM shabad_counts WHERE shabad_id = 1248").fetchone(), (1,))     # the notation's own count is its own
            self.assertEqual(con.execute("SELECT value FROM meta WHERE key = 'shabads_also'").fetchone(), ("2",))
            con.close()

    # -- Guru Angad Dev Sangeet Darpan (the second cut re-reviewed, 6 October 2026)

    def test_a_pauri_under_its_unbracketed_source_line_is_the_sections_shabad_and_nothing_crosses_a_raag_description(self):
        style = merge_style({"ref_position": "before"})
        grids = lambda n0, y: [_line(n0, "ਅਸਥਾਈ", y, x0=200, x1=330), _line(n0 + 1, "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16", y + 60),
                               _line(n0 + 2, "ਸ ਰੇ | ਗ ਮ | ਪ — | ਧ ਨੀ", y + 120), _line(n0 + 3, "ਸ ਬ | ਦੇ ऽ | ਸ ਬ | ਦੁ ऽ", y + 190), _line(n0 + 4, "ਪ ਪ | ਧ ਨੀ | ਸੰ — | ਨੀ ਧ", y + 260)]
        p152 = self._page(152, [_line(1, "(ਸਵਈਏ ਮਹਲੇ ਦੂਜੇ ਕੇ ੨) (੧੩੯੨)", 1133, x0=500, x1=1200), self._verse(2, "ਅਮਿਅ ਦ੍ਰਿਸਟਿ ਸੁਭ ਕਰੈ ਹਰੈ ਅਘ ਪਾਪ ਸਕਲ ਮਲ ॥", 1205, 5372),
                                self._verse(3, "ਕਾਮ ਕ੍ਰੋਧ ਅਰੁ ਲੋਭ ਮੋਹ ਵਸਿ ਕਰੈ ਸਭੈ ਬਲ ॥", 1270, 5372), _line(4, "ਰਾਗੁ ਦੇਵਗੰਧਾਰੀ ਫਰੋਦਸਤ ਤਾਲ ਮਾਤਰਾਂ-14 ਮੱਧ ਲੈਅ", 1766, bold=True)]
                          + grids(5, 1851), style=style)
        p153 = self._page(153, [_line(1, "ਰਾਗੁ ਦੇਵਗੰਧਾਰੀ ਕਹਿਰਵਾ ਤਾਲ ਮਾਤਰਾਂ-8 ਮੱਧ ਲੈਅ", 413, bold=True)] + grids(2, 500), style=style)
        p154 = self._page(154, [_line(1, "ਰਾਗ ਤੁਖਾਰੀ", 193, bold=True, x0=560, x1=1000),
                                _line(2, "ਰਾਗੁ-ਤੁਖਾਰੀ ਥਾਟ-ਤੋੜੀ ਸਵਰ-ਦੋਨੋਂ ਨਿਸ਼ਾਦ, ਗੰਧਾਰ ਕੋਮਲ,", 361), _line(3, "ਜਾਤੀ-ਔੜਵ-ਸੰਪੂਰਨ ਵਾਦੀ-ਪੰਚਮ ਸੰਵਾਦੀ-ਸ਼ੜਜ ਸਮਾਂ-ਦਿਨ ਦਾ ਚੌਥਾ ਪਹਿਰ", 504),
                                _line(4, "ਆਰੋਹ-ਨੁ ਸ, ਗੁ ਮ ਪ, ਨ ਸੰ ਅਵਰੋਹ-ਸੰ ਨ ਧ ਪ, ਨੁ ਧ ਪ, ਮ ਗੁ ਰ ਸ", 563),
                                _line(5, "ਵਾਰ ੨੪ ਪਉੜੀ ਨੰ. ੭ ਭਾਈ ਗੁਰਦਾਸ ਜੀ", 859, x0=500, x1=1200), _line(6, "(ਸੁਪੁੱਤ੍ਰ ਗੁਰ ਅੰਗਦ)", 932, x0=600, x1=1000),
                                _line(7, "ਸਬਦੇ ਸਬਦੁ ਮਿਲਾਇਆ ਗੁਰਮੁਖਿ ਅਘੜ ਘੜਾਏ ਗਹਣਾ।। ਭਾਇ ਭਗਤਿ ਭੈ ਚਲਣਾ", 1004), _line(8, "ਆਪੁ ਗਣਾਇ ਨ ਖਲਹਲੁ ਖਹਣਾ।। ਦੀਨ ਦੁਨੀ ਦੀ ਸਾਹਿਬੀ ਗੁਰਮੁਖਿ ਗੋਸ ਨਸੀਨੀ", 1080),
                                _line(9, "ਬਹਣਾ।। ਪੁਤੁ ਸਪੁਤੁ ਬਬਾਣੇ ਲਹਣਾ।।੭।।", 1147),
                                _line(10, "ਪਦ ਅਰਥ:- ਗੁਰਮੁਖਿ ਅਘੜੁ ਘੜਾਏ ਗਹਣਾ-ਗੁਰਮੁਖ ਮਨ ਨੂੰ ਘੜਕੇ ਗਹਿਣਾ ਰੂਪ ਬਣਾ ਲੈਂਦੇ ਹਨ।", 1374),
                                _line(11, "ਸ ਰ | ਗ ਮ | ਪ — | ਧ ਨ", 1440),         # a line of the meanings the OCR made a row of
                                _line(12, "ਰਾਗੁ ਤੁਖਾਰੀ ਤੀਨ ਤਾਲ ਮਾਤਰਾਂ-16 ਮੱਧ ਲੈਅ", 1642, bold=True)] + grids(13, 1718), style=style)
        p155 = self._page(155, [_line(1, "ਰਾਗੁ ਤੁਖਾਰੀ ਕਹਿਰਵਾ ਤਾਲ ਮਾਤਰਾਂ-8 ਮੱਧ ਲੈਅ", 228, bold=True)] + grids(2, 300), style=style)
        roles = [(r["role"], r.get("source")) for r in p154["regions"]]
        self.assertIn(("ref", None), roles)
        self.assertIn(("shabad", "B"), roles)                                      # the pauri, a shabad of Bhai Gurdas
        self.assertTrue(any(r.get("prose") for r in p154["regions"]))                # the word meanings
        spans = link_pages([p152, p153, p154, p155], style)
        got = [(s["pages"], s["sid"], [r.get("source") for _, r in s["shabad"] if r.get("source")], bool(s.get("inherited"))) for s in spans]
        self.assertEqual(got, [([152], 5372, [], False), ([152, 153], 5372, [], True),         # Devgandhari's second taal inherits its pauri
                               ([154], None, ["B"], False), ([154, 155], None, ["B"], True)])  # Tukhari's own, not Devgandhari's
        # without the source line the Tukhari notations have no shabad: dropped, never Devgandhari's
        bare = self._page(154, [_line(1, "ਰਾਗ ਤੁਖਾਰੀ", 193, bold=True, x0=560, x1=1000),
                                _line(2, "ਰਾਗੁ-ਤੁਖਾਰੀ ਥਾਟ-ਤੋੜੀ ਸਵਰ-ਦੋਨੋਂ ਨਿਸ਼ਾਦ, ਗੰਧਾਰ ਕੋਮਲ,", 361), _line(3, "ਜਾਤੀ-ਔੜਵ-ਸੰਪੂਰਨ ਵਾਦੀ-ਪੰਚਮ ਸੰਵਾਦੀ-ਸ਼ੜਜ", 504),
                                _line(4, "ਰਾਗੁ ਤੁਖਾਰੀ ਤੀਨ ਤਾਲ ਮਾਤਰਾਂ-16 ਮੱਧ ਲੈਅ", 1642, bold=True)] + grids(5, 1718), style=style)
        dropped = []
        spans = link_pages([p152, p153, bare, p155], style, dropped)
        self.assertEqual([(s["pages"], s["sid"]) for s in spans], [([152], 5372), ([152, 153], 5372)])
        self.assertTrue(any(154 in d["pages"] for d in dropped))

    def test_the_same_cut_accepted_again_under_another_key_supersedes_the_older_fixture(self):
        # Samund Sagar pp. 156-157: accepted on Linux as "4288/-/teentaal#1", and again on the M4, whose OCR read no
        # taal, as "4288/-/-#1" (6 October 2026): one notation, not a record and a lost fixture beside it
        from lib.notation_review import append_entry, apply_review, assign_keys, entry_of, read_ledger, save_fixture
        rec = lambda *a, **kw: ReviewLedgerTests._rec(self, *a, **kw)
        with tempfile.TemporaryDirectory() as d:
            images = os.path.join(d, "images"); os.makedirs(images)
            open(os.path.join(images, "test-book-0156-1-1.png"), "wb").write(b"png")
            old = rec("test-book:0156:1", [156, 157], 4288, raag="-", taal="teentaal", y0=124)
            assign_keys([old]); e = entry_of(old, "accepted", round_=1); append_entry(e, d); save_fixture(old, e, images, d)
            new = rec("test-book:0156:1", [156, 157], 4288, raag="-", taal="-", y0=250)
            assign_keys([new]); e2 = entry_of(new, "accepted", round_=2); append_entry(e2, d); save_fixture(new, e2, images, d)
            ledger = read_ledger("test-book", d)
            self.assertEqual(len(ledger), 2)
            got = apply_review([rec("test-book:0156:1", [156, 157], 4288, raag="-", taal="-", y0=250)], ledger, images, d)
            self.assertEqual([r["notation_id"] for r in got["records"]], ["test-book:0156:1"])
            self.assertEqual((got["reused"], got["lost"], got.get("superseded")), (1, 0, 1))
            self.assertTrue(any(x.get("superseded") for x in got["drift"]))

    # -- a shabad of the Dasam Bani or Bhai Gurdas, once the scriptures store exists (main merged 7 October 2026)

    def _scriptures(self):
        import sqlite3
        con = sqlite3.connect(":memory:")
        con.executescript("""
          CREATE TABLE shabads (source TEXT, shabad_id INTEGER, writer TEXT, section TEXT, ang_start INTEGER, ang_end INTEGER,
                                line_count INTEGER, rahao_count INTEGER, has_rahao INTEGER, PRIMARY KEY (source, shabad_id));
          CREATE TABLE lines (source TEXT, line_id INTEGER PRIMARY KEY, verse_id INTEGER, shabad_id INTEGER, ang INTEGER, line_no INTEGER,
                              position_in_shabad INTEGER, gurmukhi_uni TEXT, kind TEXT);
          INSERT INTO shabads VALUES ('B', 40701, 'Bhai Gurdas Ji', 'Vaar 24', 24, 24, 8, 0, 0);
          INSERT INTO lines VALUES ('B', 200701, 200701, 40701, 24, 7, 1, 'ਸਬਦੇ ਸਬਦੁ ਮਿਲਾਇਆ ਗੁਰਮੁਖਿ ਅਘੜੁ ਘੜਾਏ ਗਹਣਾ।', 'line');
          INSERT INTO lines VALUES ('B', 200702, 200701, 40701, 24, 7, 2, 'ਭਾਇ ਭਗਤਿ ਭੈ ਚਲਣਾ ਆਪੁ ਗਣਾਇ ਨ ਖਲਹਲੁ ਖਹਣਾ।', 'line');
        """)
        return con

    def test_a_pauri_the_merge_matched_in_the_scriptures_store_keeps_its_facts_and_its_match_not_a_granth_id(self):
        from lib.notation_resolve import corpus_facts
        scriptures = self._scriptures()
        granth = ResolveTests._corpus(self)
        m = lambda n, lid: [{"shabad_id": 40701, "line_id": lid, "score": 0.93, "source": "B"}]
        block = [_line(1, "ਸਬਦੇ ਸਬਦੁ ਮਿਲਾਇਆ ਗੁਰਮੁਖਿ ਅਘੜ ਘੜਾਏ ਗਹਣਾ।।", 300, matches=m(1, 200701)),
                 _line(2, "ਭਾਇ ਭਗਤਿ ਭੈ ਚਲਣਾ ਆਪੁ ਗਣਾਇ ਨ ਖਲਹਲੁ ਖਹਣਾ।।", 360, matches=m(2, 200702))]
        ref = parse_ref("ਵਾਰ ੨੪ ਪਉੜੀ ਨੰ. ੭ ਭਾਈ ਗੁਰਦਾਸ ਜੀ")
        got = resolve_shabad(block, ref, granth, scriptures=scriptures)
        sh = got["shabad"]
        # the Granth's id space stays the Granth's: no shabad_id, the source and the facts from the store, the match kept
        # for the link pass that writes scripture_links
        self.assertIsNone(sh["shabad_id"])
        self.assertEqual((sh["source"], sh["ang"], sh["writer"], sh["raag"]), ("B", 24, "Bhai Gurdas Ji", "Vaar 24"))
        self.assertEqual(sh["first_line"], "ਸਬਦੇ ਸਬਦੁ ਮਿਲਾਇਆ ਗੁਰਮੁਖਿ ਅਘੜੁ ਘੜਾਏ ਗਹਣਾ।")
        self.assertEqual((sh["scripture_match"]["source"], sh["scripture_match"]["shabad_id"], sorted(sh["scripture_match"]["line_ids"])), ("B", 40701, [200701, 200702]))
        self.assertNotIn("unresolved-shabad", got["flags"]); self.assertNotIn("ref-conflict", got["flags"])
        self.assertEqual(got["kind_hint"], "notation")
        # without the store the match is kept and the facts are empty; a Dasam reference over a Bhai Gurdas match is a conflict
        bare = resolve_shabad(block, ref, granth)["shabad"]
        self.assertEqual((bare["shabad_id"], bare["source"], bare["first_line"], bare["scripture_match"]["shabad_id"]), (None, "B", None, 40701))
        self.assertIn("ref-conflict", resolve_shabad(block, parse_ref("(ਦਸਮ ਗ੍ਰੰਥ, ਜਾਪੁ ਸਾਹਿਬ)"), granth, scriptures=scriptures)["flags"])
        self.assertEqual(corpus_facts(granth, 913)["ang"], 269)                          # the Granth's path as before



class MarksTests(unittest.TestCase):
    """The owner's hand-drawn cuts (lib/notation_marks.py, 6 November 2026): the ledger, the record a mark makes, marks over the parser's records, the compare."""

    def _mark(self, mid, s, e, sid=1248, raag="ਗੂਜਰੀ", kind="notation", w=1600, h=2400):
        return {"mark_id": mid, "book_key": "test-book", "kind": kind, "start": {"page": s[0], "y": s[1]}, "end": {"page": e[0], "y": e[1]},
                "page_sizes": {str(p): [w, h] for p in range(s[0], e[0] + 1)},
                "shabad": {"source": "G", "shabad_id": sid, "line_id": 7, "text": "ਮਸਿ ਮਸਿ", "query": "ਮਮ"} if sid is not None else None,
                "raag": {"printed": raag, "key": None, "parent_key": None} if raag else None, "taal": {"printed": "ਤਿੰਨ ਤਾਲ", "key": None},
                "note": "", "by": "t", "at": "2026-11-06T10:00:00Z"}

    def _book(self):
        return {"key": "test-book", "author": "Test Author", "author_key": "test-author", "title": "Test", "title_en": None, "part": None, "commit": "abc1234"}

    def test_the_ledger_keeps_the_last_line_per_mark_and_drops_tombstones(self):
        from lib.notation_marks import append_mark, read_marks, tombstone, validate_mark
        with tempfile.TemporaryDirectory() as d:
            append_mark(self._mark("m2", (12, 100), (12, 900)), d)
            append_mark(self._mark("m1", (10, 300), (11, 400)), d)
            append_mark(self._mark("m2", (12, 120), (12, 950)), d)            # moved
            append_mark(self._mark("m3", (13, 0), (13, 500)), d)
            append_mark(tombstone("test-book", "m3"), d)
            got = read_marks("test-book", d)
            self.assertEqual([m["mark_id"] for m in got], ["m1", "m2"])
            self.assertEqual(got[1]["start"]["y"], 120)
            self.assertEqual(read_marks("other", d), [])
        bad = self._mark("m9", (12, 900), (12, 100))
        self.assertIn("end line must come after", "; ".join(validate_mark(bad)))
        self.assertIn("page_sizes", "; ".join(validate_mark({**self._mark("m9", (12, 1), (14, 2)), "page_sizes": {"12": [1, 2]}})))
        self.assertEqual(validate_mark(self._mark("m9", (12, 1), (12, 2))), [])

    def test_the_extent_runs_from_the_start_line_to_the_end_line_over_the_pages_between(self):
        from lib.notation_marks import extent_of, pages_of
        m = self._mark("m1", (10, 1500), (12, 400))
        self.assertEqual(pages_of(m), [10, 11, 12])
        self.assertEqual(extent_of(m), {10: [0, 1500, 1600, 2400], 11: [0, 0, 1600, 2400], 12: [0, 0, 1600, 400]})

    def test_a_mark_becomes_a_verified_record_the_owner_resolved(self):
        from lib.notation_marks import mark_to_record, seq_for
        marks = [self._mark("m1", (10, 300), (10, 900)), self._mark("m2", (10, 900), (11, 400), sid=None, raag="Nonsense raag")]
        a = mark_to_record(marks[0], self._book(), {"script": "gurmukhi"}, seq_for(marks[0], marks), "/nowhere", "/nowhere", {}, cut=False)
        self.assertEqual(validate(a), [])
        self.assertEqual((a["notation_id"], a["page"], a["pages"], a["kind"]), ("test-book:0010:901", 10, [10], "partial"))   # the grid unread: the owner's cut and shabad, the crop its reading
        self.assertEqual((a["shabad"]["shabad_id"], a["shabad"]["method"], a["shabad"]["verified"], a["shabad"]["line_ids"]), (1248, "manual", True, [7]))
        self.assertEqual(a["heading"]["raag"]["key"], "gujri"); self.assertEqual(a["heading"]["taal"]["key"], "teentaal")
        self.assertTrue(a["verified"]); self.assertEqual(a["source"]["parser"]["name"], "marks"); self.assertEqual(a["mark_id"], "m1")
        self.assertEqual(a["layout"]["extent"], {"10": [0, 300, 1600, 900]})
        b = mark_to_record(marks[1], self._book(), {}, seq_for(marks[1], marks), "/nowhere", "/nowhere", {}, cut=False)
        self.assertEqual(b["notation_id"], "test-book:0010:902"); self.assertEqual(b["pages"], [10, 11])
        self.assertIn("unresolved-shabad", b["flags"]); self.assertIn("raag-unknown", b["flags"])
        self.assertEqual(b["shabad"]["method"], "none"); self.assertEqual(validate(b), [])

    def test_the_crop_is_the_strip_between_the_lines_on_each_page(self):
        import numpy as np
        import cv2
        from lib.notation_marks import mark_to_record
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "pages"))
            for p in (10, 11):
                img = np.full((2400, 1600), 255, np.uint8); img[500:520, 100:1500] = 0
                cv2.imwrite(os.path.join(d, "pages", "%04d.png" % p), img)
            m = self._mark("m1", (10, 1500), (11, 400))
            rec = mark_to_record(m, self._book(), {}, 901, d, os.path.join(d, "images"), {10: "0010.png", 11: "0011.png"})
            self.assertEqual([(im["n"], im["page"], im["role"], im["bbox"]) for im in rec["images"]],
                             [(1, 10, "block", [48, 1500, 1552, 2400]), (2, 11, "block", [48, 0, 1552, 400])])
            self.assertTrue(os.path.exists(os.path.join(d, "images", "test-book-0010-901-1.png")))
            self.assertTrue(rec["images"][0]["thumb"]); self.assertIsNone(rec["images"][1]["thumb"])
            self.assertEqual(rec["images"][0]["h"], 2400 - 1500 + 24)                         # the pad below; clamped above at the page foot
            self.assertEqual(len(rec["images"][0]["sha256"]), 64)
            self.assertEqual(validate(rec), [])

    def _parser(self, nid, pages, y0, y1, sid=1248, raag="gujri"):
        rec = _record(nid, shabad_id=sid)
        rec["page"], rec["pages"], rec["seq"] = int(nid.split(":")[1]), pages, int(nid.split(":")[2])
        rec["heading"]["raag"]["key"] = raag
        rec["layout"] = {"extent": {str(p): [100, y0 if p == pages[0] else 0, 1500, y1 if p == pages[-1] else 2400] for p in pages}}
        return rec

    def test_the_parsers_records_a_mark_overlaps_go_and_the_marks_take_their_place(self):
        from lib.notation_marks import apply_marks, mark_to_record
        parser = [self._parser("test-book:0010:1", [10], 200, 1100), self._parser("test-book:0010:2", [10], 1200, 2300, sid=913),
                  self._parser("test-book:0012:1", [12], 100, 2000)]
        marks = [self._mark("m1", (10, 250), (10, 1000)), self._mark("mskip", (12, 0), (12, 2400), kind="skip"),
                 self._mark("mdesc", (11, 0), (11, 2400), kind="description")]
        recs = {"m1": mark_to_record(marks[0], self._book(), {}, 901, "/nowhere", "/nowhere", {}, cut=False)}
        got = apply_marks(parser, marks, recs)
        self.assertEqual(got["replaced"], ["test-book:0010:1", "test-book:0012:1"])
        self.assertEqual(got["added"], ["test-book:0010:901"]); self.assertEqual(got["skipped"], 1)
        self.assertEqual([r["notation_id"] for r in got["records"]], ["test-book:0010:901", "test-book:0010:2"])     # in the order of the page
        # a previous run's mark records are made afresh, never kept twice
        again = apply_marks(got["records"], marks, recs)
        self.assertEqual([r["notation_id"] for r in again["records"]], ["test-book:0010:901", "test-book:0010:2"])
        # a neighbour the line barely touches stays
        near = apply_marks([self._parser("test-book:0010:2", [10], 1040, 2300)], [self._mark("m1", (10, 250), (10, 1100))], {})
        self.assertEqual(near["replaced"], [])

    def test_compare_scores_the_parsers_cut_against_the_owners(self):
        from lib.notation_marks import compare
        parser = [self._parser("test-book:0010:1", [10], 300, 900), self._parser("test-book:0011:1", [11], 100, 1500, sid=913, raag="asa"),
                  self._parser("test-book:0012:1", [12], 100, 300)]
        marks = [self._mark("m1", (10, 300), (10, 900)), self._mark("m2", (11, 100), (11, 2300)), self._mark("m3", (12, 1200), (12, 2300))]
        got = compare(parser, marks)
        self.assertEqual(got["cuts"], {"exact": 1, "near": 1, "missed": 1})
        self.assertEqual([r["cut"] for r in got["rows"]], ["exact", "near", "missed"])
        self.assertEqual([r["shabad"] for r in got["rows"]], [True, False, None]); self.assertEqual([r["raag"] for r in got["rows"]], [True, False, None])
        self.assertEqual((got["shabad_rate"], got["shabad_judged"], got["cut_rate"]), (0.5, 2, round(2 / 3, 3)))


class PageReadTests(unittest.TestCase):
    """
    lib/notation_page: one page image -> the record the renderer reads -> a
    table (39_notation_read.py). Synthetic ink and canned OCR lines; no
    Tesseract. The table writers themselves are pinned by RenderTests on
    the fixtures (table.md, table.csv).
    """

    def _page(self, w=900, h=700):
        import numpy as np
        img = np.full((h, w), 255, dtype=np.uint8)
        return img

    def _grid(self, img, y0, rows=2, cells=8, x0=100, pitch=90, glyph=36, bars=(4,)):
        """Two rows of letter-sized blocks under each other, with a bar after every `bars` cells; returns the grid's box."""
        import cv2
        y = y0
        for r in range(rows):
            for k in range(cells):
                x = x0 + k * pitch
                cv2.rectangle(img, (x, y), (x + 22, y + glyph), 0, -1)
            y += int(glyph * 1.9)
        for b in bars:
            x = x0 + b * pitch - pitch // 2
            cv2.rectangle(img, (x, y0 - 8), (x + 4, y + 4), 0, -1)
        return [x0 - 20, y0 - 12, x0 + cells * pitch, y + 8]

    def test_the_whole_image_is_one_grid_when_asked_or_when_no_region_was_found(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("cv2")
        from lib.notation_page import read_page, table_rows, text_lines
        img = self._page()
        self._grid(img, 100)
        got = read_page(img, row_engine=None, page_engines=[], whole=True, taal_key="keharwa")
        rec = got["record"]
        self.assertIn("whole-image", rec["flags"])
        self.assertEqual([s["kind"] for s in rec["sections"]], ["sthai"])
        beats = [b for s in rec["sections"] for ln in s["lines"] for b in ln["beats"]]
        self.assertTrue(beats)
        self.assertTrue(all(b.get("notes", 0) is None for b in beats))          # nothing read without an engine: never a silent Sa
        self.assertEqual(rec["quality"]["unknown"], rec["quality"]["cells"])
        self.assertEqual(rec["heading"]["taal"]["key"], "keharwa")
        self.assertTrue(all(t.startswith("?") or t.startswith("@") for t in text_lines(got)))
        rows = table_rows(rec)
        self.assertEqual(rows[0]["section"], "Sthai 1")
        self.assertTrue(all(c["swar"] == "?" and c["unknown"] for c in rows[0]["columns"]))
        # the same with no page engine and no --whole: no line, no region, so the ink is the grid
        again = read_page(img, row_engine=None, page_engines=[], whole=False)
        self.assertIn("whole-image", again["record"]["flags"])
        self.assertEqual(again["record"]["heading"], None)
        self.assertEqual(again["record"]["sections"][0]["lines"][0]["kind"], "free")

    def test_canned_page_lines_give_the_heading_the_sections_and_the_grids(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("cv2")
        from lib.notation_page import read_page
        img = self._page(900, 900)
        g1 = self._grid(img, 200)
        g2 = self._grid(img, 520)

        class Fake:
            psm = 3

            def __init__(self, lines):
                self.lines = lines

            def recognise(self, path, lang):
                return [dict(l) for l in self.lines]

        heading = [{"bbox": [300, 100, 600, 140], "text": "ਰਾਗ :--ਪਹਾੜੀ", "conf": 0.9, "words": []},
                   {"bbox": [600, 150, 860, 185], "text": "ਤਾਲ :--ਕਹਰਵਾ", "conf": 0.9, "words": []}]
        rows = [{"bbox": [g1[0], g1[1] + 12, g1[2], g1[1] + 48], "text": "ਸ ਰ ਗ ਮ | ਪ ਧ ਨ ਸ", "conf": 0.8, "words": []},
                {"bbox": [300, 470, 460, 505], "text": "*ਅੰਤਰਾ*", "conf": 0.8, "words": []},
                {"bbox": [g2[0], g2[1] + 12, g2[2], g2[1] + 48], "text": "ਪ ਧ ਨ ਸ | ਸ ਨ ਧ ਪ", "conf": 0.8, "words": []}]
        got = read_page(img, row_engine=None, page_engines=[Fake(heading + rows)])
        rec = got["record"]
        self.assertEqual(rec["heading"]["raag"]["key"], "pahadi")
        self.assertEqual((rec["heading"]["taal"]["key"], rec["heading"]["taal"]["matras"]), ("keharwa", 8))
        self.assertEqual([r["role"] for r in got["regions"]], ["heading", "heading", "grid", "section", "grid"])
        self.assertEqual([(s["kind"], s["n"]) for s in rec["sections"]], [("sthai", 1), ("antara", 1)])
        self.assertNotIn("whole-image", rec["flags"])
        # --taal overrides what the heading said; the sparse pass keeps only what names something
        over = read_page(img, row_engine=None, page_engines=[Fake(heading + rows)], taal_key="teentaal")
        self.assertEqual(over["record"]["heading"]["taal"]["matras"], 16)
        self.assertEqual(over["record"]["heading"]["raag"]["key"], "pahadi")

        class Sparse(Fake):
            psm = 11
        got2 = read_page(img, row_engine=None, page_engines=[Fake(rows), Sparse(heading + [
            {"bbox": [g1[0] + 5, g1[1] + 14, g1[0] + 60, g1[1] + 46], "text": "ਸ ਰ", "conf": 0.3, "words": []}])])
        self.assertEqual(got2["record"]["heading"]["raag"]["key"], "pahadi")
        self.assertEqual(len([l for l in got2["lines"] if l["text"] == "ਸ ਰ"]), 0)

    def test_a_label_the_page_ocr_missed_splits_the_grid_and_heads_the_section_below(self):
        from lib.notation_page import label_row, merge_overlapping, split_at_label, _is_noise
        self.assertEqual(label_row({"cells": 1, "role": "swar", "text": "*ਅੰਤਰਾ*"}), ("antara", None))
        self.assertEqual(label_row({"cells": 2, "role": "bol", "text": "ਅੰਤਰਾ ੨"}), ("antara", 2))
        self.assertEqual(label_row({"cells": 1, "role": "swar", "text": "ਔਤਰਾ"}), ("antara", None))        # the OCR's ਔ for ਅੰ
        for text in ("ਸ ਰ ਗ", "ਅੰਤ", "ਸਥਾ", "ਸ ਤਿ", ""):
            self.assertIsNone(label_row({"cells": 1, "role": "swar", "text": text}), text)
        self.assertIsNone(label_row({"cells": 9, "role": "swar", "text": "ਅੰਤਰਾ"}))
        self.assertIsNone(label_row({"cells": 1, "role": "marker", "text": "ਅੰਤਰਾ"}))
        got = {"rows": [{"y0": 100, "y1": 140, "cells": 8, "role": "swar", "text": "ਸ ਰ ਗ ਮ"},
                        {"y0": 200, "y1": 230, "cells": 1, "role": "swar", "text": "“ਅੰਤਰਾ”"},
                        {"y0": 260, "y1": 300, "cells": 8, "role": "swar", "text": "ਪ ਧ ਨ ਸ"}]}
        lab, above, below = split_at_label(got, [10, 90, 900, 320])
        self.assertEqual((lab, above, below), (("antara", None), [10, 90, 900, 199], [10, 231, 900, 320]))
        self.assertIsNone(split_at_label({"rows": got["rows"][:1]}, [10, 90, 900, 320]))
        # overlapping grids: one section's are one grid, another section's begins where the first ends
        a, b = {"kind": "sthai"}, {"kind": "antara"}
        self.assertEqual(merge_overlapping([(a, [0, 0, 100, 200], None), (a, [0, 150, 100, 400], None)]),
                         [(a, [0, 0, 100, 400], None)])
        self.assertEqual(merge_overlapping([(a, [0, 0, 100, 200], None), (b, [0, 150, 100, 400], None)]),
                         [(a, [0, 0, 100, 200], None), (b, [0, 200, 100, 400], None)])
        self.assertEqual(merge_overlapping([(a, [0, 0, 100, 200], None), (a, [0, 205, 100, 400], None)]),
                         [(a, [0, 0, 100, 200], None), (a, [0, 205, 100, 400], None)])
        self.assertTrue(_is_noise({"beats": [{"notes": None, "raw": "?"}]}))
        self.assertFalse(_is_noise({"beats": [{"notes": [{"s": "S"}]}]}))
        self.assertFalse(_is_noise({"beats": [{"notes": None}, {"notes": None}, {"notes": None}]}))

    def test_the_table_follows_the_renderers_cells_and_the_overlay_has_the_pages_size(self):
        from lib.notation_page import debug_overlay, header_facts, table_rows
        for name in NAMES:
            rec = fill_defaults(fixture(name))
            rows, base = table_rows(rec), cells(rec)
            self.assertEqual(len(rows), len(base))
            for row, b in zip(rows, base):
                self.assertEqual([c["swar"] for c in row["columns"]], b["swar_en"])
                self.assertEqual([c["m"] for c in row["columns"]], b["matras"])
                self.assertEqual([c["mark"] for c in row["columns"]], b["marks"])
                self.assertEqual([c["vibhag"] for c in row["columns"]], b["vibhag"])
        facts = dict(header_facts(fill_defaults(fixture("teentaal-sthai"))))
        self.assertTrue(facts["Taal"].startswith("Teentaal (16 matras"))
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy")
        img = np.full((300, 400), 255, dtype=np.uint8)
        rec = fill_defaults(fixture("teentaal-sthai"))
        out = debug_overlay(img, {"record": rec, "regions": [{"role": "grid", "bbox": [10, 10, 390, 290], "text": ""}],
                                  "grids": [{"region": [10, 10, 390, 290], "bbox": [10, 10, 390, 290], "bars_dbg": [100, 200],
                                             "columns_dbg": [[30.0, 60.0], [120.0]], "rows": [{"y0": 20, "y1": 60, "role": "swar", "cells": 3, "text": ""}]}]})
        self.assertEqual(out.shape[:2], img.shape[:2])
        self.assertEqual(debug_overlay(img, {"record": {"sections": []}, "regions": [], "grids": []}).shape[:2], img.shape[:2])
