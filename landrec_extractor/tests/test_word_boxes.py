"""Self-checks for interpolated word boxes. Run: python tests/test_word_boxes.py (or pytest)."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from landrec.engines.base import split_block, split_line
from landrec.engines.paddle import _regroup


def test_gaps_and_trim():
    img = np.full((40, 400), 255, np.uint8)
    img[10:30, 20:60] = 0
    for x in range(90, 200, 12):
        img[10:30, x:x + 10] = 0
    img[10:30, 260:275] = 0
    w = split_line("aa bbbbbb c", 0, 0, 400, 40, 1, 0, image=img)
    assert [(x.x0, x.x1) for x in w] == [(20, 60), (90, 208), (260, 275)]
    assert split_line("x y", 0, 0, 400, 40, 1, 0, image=np.full((40, 400), 255, np.uint8))[0].x0 == 0


def test_mixed_print_sizes():
    """Recording stamp: a large book/page number, a speck, then small text on the same row."""
    img = np.full((80, 800), 255, np.uint8)
    for i in range(4):
        img[10:70, 20 + i * 34:20 + i * 34 + 30] = 0
    img[60:62, 200:203] = 0
    x, spans = 230, []
    for word in ["REC", "MAR/01", "11:07AM", "011281", "CLERK"]:
        a = x
        for _ in word:
            img[50:65, x:x + 8] = 0
            x += 10
        spans.append((a, x - 2))
        x += 14
    w = split_line("BIGN REC MAR/01 11:07AM 011281 CLERK", 0, 0, 800, 80, 1, 0, image=img)
    assert (w[0].x0, w[0].x1) == (20, 152)
    assert [(x.x0, x.x1) for x in w[1:]] == spans


def test_block_rows():
    img = np.full((200, 400), 255, np.uint8)
    for y, (xa, xb) in zip((20, 80, 140), ((10, 390), (10, 390), (10, 200))):
        for x in range(xa, xb, 30):
            img[y:y + 30, x:x + 24] = 0
    ws = split_block("aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii jjjj", 0, 0, 400, 200, 1, 5, 0, img)
    rows = [[w.text for w in ws if w.line == ln] for ln in sorted({w.line for w in ws})]
    assert len(rows) == 3 and ws[0].line == 5 and ws[0].y0 == 20 and ws[-1].y1 == 170
    assert len(rows[2]) < len(rows[0])
    assert split_block("x", 0, 0, 400, 200, 1, 0, 0, np.full((200, 400), 255, np.uint8)) is None


def test_paddle_regroup():
    w = _regroup("Book 429, page", ["Book", "429", ",", "page"],
                 [(0, 0, 40, 10), (50, 0, 80, 10), (80, 0, 84, 10), (90, 0, 130, 10)], .9, 0)
    assert [(x.text, x.x0, x.x1) for x in w] == [("Book", 0, 40), ("429,", 50, 84), ("page", 90, 130)]
    assert _regroup("ab cd", ["ab", "x"], [(0, 0, 1, 1)] * 2, 1, 0) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
