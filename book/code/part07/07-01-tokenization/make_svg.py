"""train_book.py와 languages.py의 --json 출력으로 7.1장의 데이터 그림 두 장을 쓴다(matplotlib 없이).

    python make_svg.py vocab.json languages.json 출력폴더
"""
import json
import math
import sys
from pathlib import Path

BLUE, ORANGE, GRAY, INK = "#2b6cb0", "#dd6b20", "#a0aec0", "#1a202c"
FONT = 'font-family="sans-serif" font-size="14"'


def text(x, y, s, anchor="start", size=14, color=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')


def vocab_figure(data):
    """vocabulary 크기(가로, log)에 따른 byte/token(위)과 embedding parameter(아래)."""
    rows, smol = data["rows"], data["smollm2"]
    W, left, right = 360, 52, 16
    xs = [r["vocab"] for r in rows] + [smol["vocab"]]
    lo, hi = math.log10(200), math.log10(80000)

    def px(v):
        return left + (math.log10(v) - lo) / (hi - lo) * (W - left - right)

    out = []
    panels = [("byte/token", "bytes_per_token", 0, 4.5, [0, 1, 2, 3, 4], lambda v: f"{v:g}", 40),
              ("embedding parameter(백만, D = 576)", "emb", 0, 30e6, [0, 10e6, 20e6, 30e6],
               lambda v: f"{v / 1e6:g}", 260)]
    for title, key, y0, y1, ticks, fmt, top in panels:
        h = 150
        bottom = top + h

        def py(v):
            return bottom - (v - y0) / (y1 - y0) * h
        out.append(text(left, top - 14, title, weight="bold"))
        for t in ticks:
            out.append(f'<line x1="{left}" y1="{py(t):.1f}" x2="{W - right}" y2="{py(t):.1f}" stroke="#e2e8f0"/>')
            out.append(text(left - 6, py(t) + 5, fmt(t), anchor="end"))
        pts = " ".join(f"{px(r['vocab']):.1f},{py(r[key]):.1f}" for r in rows)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
        for r in rows:
            out.append(f'<circle cx="{px(r["vocab"]):.1f}" cy="{py(r[key]):.1f}" r="4.5" fill="{BLUE}"/>')
        sx, sy = px(smol["vocab"]), py(smol[key])
        out.append(f'<rect x="{sx - 5:.1f}" y="{sy - 5:.1f}" width="10" height="10" fill="{ORANGE}"/>')
        out.append(f'<line x1="{left}" y1="{bottom}" x2="{W - right}" y2="{bottom}" stroke="{INK}"/>')
    for v, label in [(300, "300"), (1000, "1k"), (4000, "4k"), (16000, "16k"), (49152, "49k")]:
        out.append(text(px(v), 430, label, anchor="middle"))
    out.append(text(W / 2, 452, "vocabulary 크기(log 눈금)", anchor="middle"))
    out.append(f'<circle cx="{left + 6}" cy="476" r="4.5" fill="{BLUE}"/>')
    out.append(text(left + 16, 481, "이 책 원고로 학습한 BPE"))
    out.append(f'<rect x="{left + 1}" y="493" width="10" height="10" fill="{ORANGE}"/>')
    out.append(text(left + 16, 503, "SmolLM2 tokenizer"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 515" width="{W}" height="515" '
            f'role="img" {FONT}>\n<rect width="{W}" height="515" fill="white"/>\n' + "\n".join(out) + "\n</svg>\n")


def language_figure(rows):
    """예문마다 SmolLM2와 책 BPE 4,000의 token 수(가로 막대)."""
    W, left, right, top, band = 360, 52, 44, 50, 44
    vmax = 80
    H = top + band * len(rows) + 60

    def px(v):
        return left + v / vmax * (W - left - right)
    out = [text(left, 22, "같은 뜻 예문의 token 수", weight="bold")]
    for t in [0, 20, 40, 60, 80]:
        out.append(f'<line x1="{px(t):.1f}" y1="{top - 6}" x2="{px(t):.1f}" y2="{top + band * len(rows)}" stroke="#e2e8f0"/>')
        out.append(text(px(t), top + band * len(rows) + 18, str(t), anchor="middle"))
    for i, r in enumerate(rows):
        y = top + i * band
        out.append(text(left - 6, y + 22, r["name"], anchor="end"))
        for j, (key, color) in enumerate([("smollm2", ORANGE), ("book", BLUE)]):
            yy = y + 3 + j * 18
            out.append(f'<rect x="{left}" y="{yy}" width="{px(r[key]) - left:.1f}" height="15" fill="{color}"/>')
            out.append(text(px(r[key]) + 4, yy + 13, str(r[key])))
    ly = top + band * len(rows) + 36
    out.append(f'<rect x="{left}" y="{ly}" width="12" height="12" fill="{ORANGE}"/>')
    out.append(text(left + 17, ly + 12, "SmolLM2"))
    out.append(f'<rect x="{left + 105}" y="{ly}" width="12" height="12" fill="{BLUE}"/>')
    out.append(text(left + 122, ly + 12, "책 원고 BPE 4,000"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" {FONT}>\n<rect width="{W}" height="{H}" fill="white"/>\n' + "\n".join(out) + "\n</svg>\n")


def main():
    vocab_json, lang_json, out_dir = sys.argv[1:4]
    out = Path(out_dir)
    vocab = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    langs = json.loads(Path(lang_json).read_text(encoding="utf-8"))
    (out / "07-01-vocab-size.svg").write_text(vocab_figure(vocab), encoding="utf-8")
    (out / "07-01-languages.svg").write_text(language_figure(langs), encoding="utf-8")
    print("썼다:", out / "07-01-vocab-size.svg", out / "07-01-languages.svg")


if __name__ == "__main__":
    main()
