"""
Finding the Gurbani line shown on a video frame or a screenshot.

A recording of keertan or katha often carries the line being sung along the
bottom of the screen: the Gurmukhi line, often with a translation or a
transliteration under it. To line the audio up with the shabad, the line on
each frame is FOUND in the corpus (lib/ocr_match) and the corpus text and ids
are reported; the OCR reading only has to be good enough to be recognised
(scripture is found, never corrected).

  band      the bottom BAND of the frame, as a fraction of its height, scaled
            up UPSCALE times: subtitle text on a 480p grab is 15-25 px high,
            under the size Tesseract reads well.
  ink       a frame does not say which way round its text is, so the band is
            made black-on-white twice and both are read: (a) by the band's own
            polarity, a dark band inverted, cut at mean - 0.5 sd -- text on a
            plain strip; (b) only the brightest pixels -- white or yellow text
            with an outline straight over the picture, where (a) keeps the
            picture too. Every line of both readings is tried.
  shabad    a recording stays in one shabad for minutes, so after a line is
            found the next frames are matched inside that shabad's angs first,
            at ACCEPT_SIM, before the whole corpus, at the stricter
            GLOBAL_ACCEPT. On made-up 480p frames, a short line read with two
            letters wrong was found at 0.81 inside its ang and not at all
            across the corpus.
  shared    a heading ("ਗੂਜਰੀ ਮਹਲਾ ੫ ॥") or the invocation ("ੴ ਸਤਿਗੁਰ ਪ੍ਰਸਾਦਿ ॥")
            is the same text in many shabads, so a line whose text more than
            one shabad holds is reported with that count (`shabads`) and does
            not move the shabad; when the current shabad holds it, its own
            copy is the one reported, and otherwise only its text is (no
            line_id, shabad_id or ang: any one of them would be a guess).
  model     Tesseract's `pan` alone: with `pan+eng` the English model turned
            Gurmukhi letters of a subtitle into Latin ones ("ਸੰਗਿ" -> "Hd"),
            and on two made-up 43-second videos `pan` found more frames
            (32 and 28 of 43 against 32 and 25) in less time.
  same      a subtitle stays up for seconds; a frame whose band's ink (both
            variants, at a quarter of the size) differs from the last one read
            in under SAME_FRAC of its pixels takes that reading instead of OCR
            again. A moving picture behind the line defeats this; the frame
            is then read again, which costs time, not correctness.
  segments  consecutive frames on the same line make one segment, from the
            first frame it was seen on to the last; a frame or two without a
            line between them (a cut, a fade) does not split it, up to GAP_S.

The whole frame is never read: a lower third is where the line is, and the
picture above it is noise to an OCR engine.
"""
from __future__ import annotations
import os

import numpy as np

from lib.ocr_match import match_line
from lib.ocr_text import match_key

BAND = 0.35            # the bottom fraction of the frame that holds the subtitle
UPSCALE = 3
BRIGHT_DROP = 40       # (b): within this many grey levels of the band's 99th percentile is text
SAME_FRAC = 0.01       # share of the band's ink pixels that may differ on a frame showing the same subtitle
GAP_S = 5.0            # seconds without a line that still join two sightings of it
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def to_gray(img) -> np.ndarray:
    """A PIL image, or a numpy array (grey, or BGR as OpenCV reads a video), as uint8 grey."""
    if not hasattr(img, "shape"):
        return np.asarray(img.convert("L"), dtype=np.uint8)
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.uint8)
    b, g, r = a[..., 0].astype(np.float32), a[..., 1].astype(np.float32), a[..., 2].astype(np.float32)
    return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.uint8)


def band_of(gray: np.ndarray, band: float = BAND) -> np.ndarray:
    h = gray.shape[0]
    return gray[int(round(h * (1.0 - band))):, :]


def upscale(gray: np.ndarray, factor: int = UPSCALE) -> np.ndarray:
    from PIL import Image
    h, w = gray.shape[:2]
    return np.asarray(Image.fromarray(gray).resize((w * factor, h * factor), Image.LANCZOS), dtype=np.uint8)


def ink_variants(gray: np.ndarray) -> list[np.ndarray]:
    """The band black-on-white, (a) by its own polarity and (b) only its brightest pixels."""
    a = gray.astype(np.float32)
    plain = 255.0 - a if a.mean() < 128 else a
    cut = plain.mean() - 0.5 * plain.std()
    out = [np.where(plain < cut, 0, 255).astype(np.uint8)]
    top = float(np.percentile(a, 99))
    if top - BRIGHT_DROP > a.mean():                      # a band with nothing brighter than its mean has no (b)
        out.append(np.where(a >= top - BRIGHT_DROP, 0, 255).astype(np.uint8))
    return out


def tesseract_reader(engine, band: float = BAND):
    """read(frame) -> the OCR'd lines of its band, both ink variants, for FrameMatcher."""
    def read(img) -> list[str]:
        g = upscale(band_of(to_gray(img), band))
        texts: list[str] = []
        for v in ink_variants(g):
            h, w = v.shape
            for ln in engine.recognise_region(v, [0, 0, w, h], "pa", psm=6):
                t = (ln.get("text") or "").strip()
                if t and t not in texts:
                    texts.append(t)
        return texts
    return read


class FrameMatcher:
    """Frames in time order -> the corpus line on each, keeping to the shabad it is in."""

    def __init__(self, index, read, band: float = BAND):
        self.index = index
        self.read = read
        self.band = band
        self.shabad: int | None = None
        self._angs: dict[int, tuple[int, int]] | None = None
        self._same: dict[str, list[dict]] | None = None
        self._last_ink: list[np.ndarray] | None = None
        self._last: tuple[dict | None, list[str]] = (None, [])
        self.ocr_calls = 0

    def shabad_angs(self, shabad_id: int) -> tuple[int, int] | None:
        if self._angs is None:
            angs: dict[int, tuple[int, int]] = {}
            for ln in self.index.lines:
                if ln.get("source", "G") != "G":
                    continue
                s, a = ln["shabad_id"], int(ln["ang"])
                lo, hi = angs.get(s, (a, a))
                angs[s] = (min(lo, a), max(hi, a))
            self._angs = angs
        return self._angs.get(shabad_id)

    def holders(self, text: str) -> list[dict]:
        """Every scripture line with exactly this text."""
        if self._same is None:
            same: dict[str, list[dict]] = {}
            for ln in self.index.lines:
                if ln.get("source", "G") == "G":
                    same.setdefault(ln["text"], []).append(ln)
            self._same = same
        return self._same.get(text, [])

    def hints(self) -> dict | None:
        span = self.shabad_angs(self.shabad) if self.shabad is not None else None
        return {"ang_from": span[0], "ang_to": span[1]} if span else None

    def match_texts(self, texts: list[str]) -> dict | None:
        """The best corpus line among these OCR lines; the shabad it is in becomes the prior."""
        hints = self.hints()
        best = None
        for t in texts:
            m = match_line(match_key(t), self.index, hints)
            if m and (best is None or m["score"] > best["score"]):
                best = dict(m, ocr=t)
        if best is None:
            return None
        holders = self.holders(best["text"])
        shabads = {ln["shabad_id"] for ln in holders} or {best["shabad_id"]}
        own = next((ln for ln in holders if ln["shabad_id"] == self.shabad), None)
        if own is not None:
            best.update(line_id=own["line_id"], shabad_id=own["shabad_id"], ang=own["ang"])
        elif len(shabads) > 1:
            best.update(line_id=None, shabad_id=None, ang=None)
        best["shabads"] = len(shabads)
        if len(shabads) == 1:
            self.shabad = best["shabad_id"]
        return best

    def frame(self, img) -> tuple[dict | None, list[str]]:
        """(match or None, the OCR lines) for one frame; an unchanged band is not read again."""
        ink = ink_variants(band_of(to_gray(img), self.band)[::4, ::4])
        last = self._last_ink
        if (last is not None and len(last) == len(ink)
                and all(a.shape == b.shape and float((a != b).mean()) < SAME_FRAC for a, b in zip(ink, last))):
            return self._last
        self._last_ink = ink
        self.ocr_calls += 1
        texts = self.read(img)
        self._last = (self.match_texts(texts), texts)
        return self._last


def segments(hits: list[tuple], gap: float = GAP_S) -> list[dict]:
    """
    [(t, match or None, texts)] in time order -> one record per run of the same
    line: start, end (the last frame it was seen on), frames, and the match's
    ids, text and best score.
    """
    out: list[dict] = []
    for t, m, _texts in hits:
        if m is None:
            continue
        last = out[-1] if out else None
        if last and (last["line_id"], last["text"]) == (m["line_id"], m["text"]) and t - last["end"] <= gap:
            last["end"] = t
            last["frames"] += 1
            if m["score"] > last["score"]:
                last["score"], last["ocr"] = m["score"], m.get("ocr", "")
            continue
        out.append({"start": t, "end": t, "frames": 1, "line_id": m["line_id"], "shabad_id": m["shabad_id"],
                    "ang": m["ang"], "score": m["score"], "method": m["method"], "text": m["text"],
                    "shabads": m.get("shabads", 1), "ocr": m.get("ocr", "")})
    return out


def video_frames(path: str, every: float = 1.0):
    """(seconds, BGR frame) every `every` seconds of a video, through OpenCV."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open video: %s" % path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(every * fps)))
    i = 0
    try:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i / fps, frame
            i += 1
    finally:
        cap.release()


def kind_of(path: str) -> str | None:
    ext = os.path.splitext(path)[1].lower()
    return "image" if ext in IMAGE_EXT else "video" if ext in VIDEO_EXT else None
