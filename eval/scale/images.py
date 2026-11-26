"""Image makers for the scale corpus: filler photos, scanned pages, charts, diagrams, info photos.

Everything is seeded, so a rebuild gives the same pixels.  The filler "photos" are procedurally
drawn yard scenes (sky, hills, container stacks, a crane) with sensor-like noise, so every one is
unique (dedupe cannot remove it) and compresses like a real 1-2 MB JPEG.
"""
import io
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from entities import LABEL, QLABEL, UNIT, fmt_number, quarterly, date_text

_FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(os.path.join(_FONTS, name), size)


def jpeg_bytes(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _noise_layer(rng, h, w, cell, amp):
    """Smooth low-frequency brightness variation (like uneven light), resized up from a tiny grid."""
    small = rng.normal(0, 1, (max(2, h // cell), max(2, w // cell))).astype(np.float32)
    big = Image.fromarray(small).resize((w, h), Image.BICUBIC)
    return np.asarray(big, dtype=np.float32) * amp


# ---------------------------------------------------------------- filler photos

def photo(seed, quality=93):
    """A unique photo-like yard scene as JPEG bytes (roughly 1-2 MB)."""
    rng = np.random.default_rng(seed)
    pr = random.Random(seed)
    w = int(rng.integers(2000, 2700))
    h = int(w * rng.uniform(0.62, 0.74))
    horizon = int(h * rng.uniform(0.42, 0.6))
    top, bot = rng.uniform(70, 190, 3), rng.uniform(170, 250, 3)
    ground = rng.uniform(55, 130, 3)
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    sky = top + (bot - top) * np.clip(ys / (horizon / h), 0, 1)
    gnd = ground * (0.75 + 0.5 * np.clip((ys - horizon / h) / (1 - horizon / h), 0, 1))
    base = np.where(ys < horizon / h, sky, gnd) * np.ones((1, w, 1), dtype=np.float32)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    # distant hills: a smooth random skyline
    hill = np.cumsum(rng.normal(0, 3, w)); hill = hill - hill.mean()
    hill = np.convolve(hill, np.ones(60) / 60, mode="same") * 0.8
    hc = tuple(int(c) for c in rng.uniform(60, 120, 3))
    d.polygon([(0, horizon)] + [(x, horizon - 40 - hill[x]) for x in range(0, w, 8)] + [(w, horizon)], fill=hc)
    # stacks of shipping containers with corrugation lines
    palette = [(176, 58, 46), (36, 113, 163), (39, 174, 96), (212, 172, 13), (125, 60, 152), (93, 109, 126)]
    x = pr.randint(-50, 100)
    while x < w:
        cw, ch = pr.randint(int(w * 0.07), int(w * 0.12)), int(h * 0.055)
        stack = pr.randint(1, 4)
        col = pr.choice(palette)
        for s in range(stack):
            y1 = horizon + int(h * 0.12) - s * ch
            shade = tuple(max(0, min(255, c + pr.randint(-18, 18))) for c in col)
            d.rectangle([x, y1 - ch, x + cw, y1], fill=shade, outline=(25, 25, 25))
            for lx in range(x + 6, x + cw - 4, 9):
                d.line([lx, y1 - ch + 3, lx, y1 - 3], fill=tuple(int(c * 0.82) for c in shade), width=2)
        x += cw + pr.randint(10, 60)
    # a gantry crane
    cx = pr.randint(int(w * 0.2), int(w * 0.8))
    d.line([cx, horizon + int(h * 0.12), cx, int(h * 0.12)], fill=(200, 130, 20), width=14)
    d.line([cx - int(w * 0.18), int(h * 0.15), cx + int(w * 0.12), int(h * 0.15)], fill=(200, 130, 20), width=12)
    d.line([cx + int(w * 0.06), int(h * 0.15), cx + int(w * 0.06), int(h * 0.32)], fill=(40, 40, 40), width=3)
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(im, dtype=np.float32)
    arr += _noise_layer(rng, h, w, 90, 14)[:, :, None]                 # uneven light
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vign = 1 - 0.35 * (((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2)
    arr *= vign[:, :, None]
    arr += rng.normal(0, 11, (h, w, 1)).astype(np.float32)              # sensor grain (luma)
    arr += rng.normal(0, 3, (h, w, 3)).astype(np.float32)               # colour grain
    return jpeg_bytes(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), quality)


# ---------------------------------------------------------------- scanned pages

def scan_page(lines, angle, seed, size=(1654, 2339)):
    """Typewriter-style text lines on a paper page, rotated slightly, with noise and blur."""
    w, h = size
    rng = np.random.default_rng(seed)
    im = Image.new("L", (w, h), 244)
    d = ImageDraw.Draw(im)
    y = 170
    for text, sz, bold in lines:
        if text:
            d.text((150, y), text, font=font(sz, bold, mono=True), fill=28)
        y += int(sz * 1.75)
    # a punched-hole shadow and a faint stamp-like ring, as real scans have marks
    for hy in (400, h // 2, h - 400):
        d.ellipse([50, hy - 22, 94, hy + 22], fill=200)
    im = im.rotate(angle, fillcolor=210, resample=Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)
    arr += _noise_layer(rng, h, w, 120, 6)
    arr += rng.normal(0, 14, (h, w)).astype(np.float32)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    return im


# ---------------------------------------------------------------- charts and diagrams (PNG)

def _save_png(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def quarter_chart(e, field, dpi=200, size=(8, 5)):
    """Bar chart of the four quarterly values of a numeric field, every bar labelled."""
    vals = quarterly(e, field)
    fig, ax = plt.subplots(figsize=size)
    bars = ax.bar(["Q1", "Q2", "Q3", "Q4"], vals, color=["#2a7f9e", "#3d9970", "#d9822b", "#7b5ea7"])
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - (hi - lo) * 1.2 - 1e-9, hi + (hi - lo) * 0.5 + 1e-9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (hi - lo) * 0.06, fmt_number(field, v),
                ha="center", fontsize=14, fontweight="bold")
    ax.set_ylabel("%s (%s)" % (QLABEL[field], UNIT[field]))
    ax.set_title("%s: %s by quarter, 2025" % (e["name"], QLABEL[field].lower()), fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save_png(fig, dpi)


def _box(ax, cx, cy, text, w=3.0, h=1.0, fc="#e6f0f7"):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="#27536b", lw=1.5))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=13)


def org_diagram(e, dpi=150):
    """Reporting-line diagram; the site manager's name appears only here."""
    rng = random.Random("org-%d" % e["idx"])
    from entities import FIRST, LAST
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.5); ax.axis("off")
    ax.set_title("%s: reporting lines" % e["name"], fontsize=16)
    _box(ax, 5.5, 5.5, "Regional Director\nNorth-South Network", fc="#cfe3f1")
    _box(ax, 5.5, 3.6, "Site Manager\n%s" % e["manager"], w=3.6, fc="#f6dfb8")
    ax.annotate("", xy=(5.5, 4.15), xytext=(5.5, 5.0), arrowprops=dict(arrowstyle="->", lw=1.6))
    for x, role in [(1.8, "Warehouse lead"), (5.5, "Fleet lead"), (9.2, "Customer desk lead")]:
        # other people in the diagram never share the manager's surname
        who = "%s %s" % (rng.choice(FIRST), rng.choice([n for n in LAST if n != e["manager"].split()[-1]]))
        _box(ax, x, 1.6, "%s\n%s" % (role, who), w=3.2)
        ax.annotate("", xy=(x, 2.15), xytext=(5.5, 3.05), arrowprops=dict(arrowstyle="->", lw=1.4))
    fig.tight_layout()
    return _save_png(fig, dpi)


def timeline_diagram(e, dpi=150):
    """Milestone timeline; the opening date (day, month, year) appears only here."""
    d = e["opened"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(d.year - 3.5, d.year + 3.5); ax.set_ylim(-2, 2); ax.axis("off")
    ax.set_title("%s: site timeline" % e["name"], fontsize=16)
    ax.plot([d.year - 3.2, d.year + 3.2], [0, 0], color="#27536b", lw=3)
    marks = [(d.year - 2.4, "Land secured", d.year - 2), (d.year - 1.2, "Construction begins", d.year - 1),
             (d.year, "OPENING\n%s" % date_text(d), None), (d.year + 1.6, "Second racking phase", d.year + 1)]
    for i, (x, label, year) in enumerate(marks):
        y = 1.0 if i % 2 == 0 else -1.0
        ax.plot([x, x], [0, y * 0.45], color="#27536b", lw=1.5)
        ax.plot([x], [0], "o", color="#d9822b" if year is None else "#27536b", ms=11)
        txt = label if year is None else "%s\n%d" % (label, year)
        ax.text(x, y * 0.6, txt, ha="center", va="bottom" if y > 0 else "top", fontsize=13,
                fontweight="bold" if year is None else "normal",
                bbox=dict(boxstyle="round", fc="#fff3e0" if year is None else "#e6f0f7", ec="#27536b"))
    fig.tight_layout()
    return _save_png(fig, dpi)


# ---------------------------------------------------------------- info photo (jpg type)

def _texture(rng, w, h, base, cell, amp):
    arr = np.ones((h, w, 3), dtype=np.float32) * np.array(base, dtype=np.float32)
    arr += _noise_layer(rng, h, w, cell, amp)[:, :, None]
    return arr


def info_photo(e, style, seed, quality=95):
    """Photo-like picture of a printed label, receipt or sign listing the six facts of the site.

    The text is large and printed, but the card is slightly rotated and in perspective, lit
    unevenly and noisy, like a phone photo.  The facts exist only in the pixels.
    """
    rng = np.random.default_rng(seed)
    W, H = 2600, 1950
    if style == "sign":        # enamel sign on a brick-like wall
        wall = _texture(rng, W, H, (150, 82, 66), 14, 16)
        wall += (np.sin(np.arange(H) / 14.0)[:, None, None] > 0.92) * 40
        card_col, ink, head_col = (236, 238, 232), (20, 38, 80), (10, 70, 120)
        title = "SITE INFORMATION"
    elif style == "receipt":   # thermal paper receipt on a desk
        wall = _texture(rng, W, H, (110, 86, 62), 40, 22)
        card_col, ink, head_col = (250, 249, 244), (28, 28, 30), (28, 28, 30)
        title = "SITE REGISTRATION RECEIPT"
    else:                      # shipping-style label on a cardboard box
        wall = _texture(rng, W, H, (178, 140, 96), 30, 14)
        card_col, ink, head_col = (252, 252, 250), (15, 15, 15), (180, 30, 30)
        title = "SITE TRANSFER LABEL"
    base = Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8))
    cw, ch = (1900, 1500) if style != "receipt" else (1300, 1700)
    card = Image.new("RGB", (cw, ch), card_col)
    d = ImageDraw.Draw(card)
    d.rectangle([14, 14, cw - 15, ch - 15], outline=ink, width=6)
    d.text((70, 60), title, font=font(70, True), fill=head_col)
    d.text((70, 160), "Sampaguita Tidewater Logistics Inc.", font=font(40), fill=ink)
    d.text((70, 235), e["name"].upper(), font=font(92, True, mono=(style == "receipt")), fill=ink)
    rows = [("Site manager", e["manager"]), ("Opened", date_text(e["opened"])),
            ("Headcount", "%d staff" % e["headcount"]), ("Capacity", "{:,} pallet pos.".format(e["capacity"])),
            ("On-time rate", "%.1f%%" % e["ontime"]), ("Annual budget", "PHP %.1f million" % e["budget"])]
    y = 430
    step = 150 if style != "receipt" else 190
    for k, v in rows:
        if style == "receipt":
            d.text((70, y), k, font=font(46), fill=ink)
            d.text((70, y + 62), v, font=font(62, True, mono=True), fill=ink)
        else:
            d.text((70, y), k + ":", font=font(54), fill=ink)
            d.text((700, y - 6), v, font=font(66, True), fill=ink)
        y += step
    if style == "label":       # barcode-like bars
        x = 70
        for _ in range(60):
            bw = int(rng.integers(3, 14))
            d.rectangle([x, ch - 190, x + bw, ch - 70], fill=ink)
            x += bw + int(rng.integers(3, 9))
    # place the card with a small rotation and perspective, then add a soft shadow
    angle = float(rng.uniform(-3, 3))
    mask = Image.new("L", card.size, 255).rotate(angle, expand=True)      # keeps the rotated corners clean
    card = card.rotate(angle, expand=True, fillcolor=(0, 0, 0), resample=Image.BICUBIC)
    ox, oy = (W - card.width) // 2, (H - card.height) // 2
    shadow = Image.new("L", base.size, 0)
    shadow.paste(80, (ox + 25, oy + 30, ox + card.width + 25, oy + card.height + 30))
    shadow = shadow.filter(ImageFilter.GaussianBlur(30))
    base = Image.composite(Image.new("RGB", base.size, (0, 0, 0)), base, shadow)
    base.paste(card, (ox, oy), mask)
    base = base.transform(base.size, Image.PERSPECTIVE,
                          (1, float(rng.uniform(-0.02, 0.02)), 0, float(rng.uniform(-0.02, 0.02)), 1, 0,
                           float(rng.uniform(-3e-5, 3e-5)), float(rng.uniform(-3e-5, 3e-5))),
                          resample=Image.BICUBIC, fillcolor=(40, 40, 40))
    arr = np.asarray(base, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 1.08 - 0.3 * ((xx / W) * rng.uniform(0.3, 1) + (yy / H) * rng.uniform(0, 0.6))
    arr *= light[:, :, None]
    arr += rng.normal(0, 10, (H, W, 1)).astype(np.float32)
    arr += rng.normal(0, 2.5, (H, W, 3)).astype(np.float32)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    return jpeg_bytes(im, quality)
