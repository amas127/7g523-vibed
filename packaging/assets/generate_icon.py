"""Generate the desktop application icon (``.png`` and multi-size ``.ico``).

Matches the felt-green and brass-gold ``7`` motif in
``src/seven523/web/static/index.html``.  Run via::

    python packaging/assets/generate_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_icon(size: int = 512) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(size * 0.04)
    radius = int(size * 0.22)

    # Outer brass rim
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=(212, 165, 62, 255),
    )

    # Inner deep felt card table green (#0d3b29)
    inset = int(size * 0.085)
    inner_radius = int(size * 0.18)
    draw.rounded_rectangle(
        (inset, inset, size - inset, size - inset),
        radius=inner_radius,
        fill=(13, 59, 41, 255),
    )

    # Subtle inner highlight border
    rim_inset = int(size * 0.115)
    draw.rounded_rectangle(
        (rim_inset, rim_inset, size - rim_inset, size - rim_inset),
        radius=int(size * 0.15),
        outline=(244, 197, 83, 95),
        width=max(2, int(size * 0.012)),
    )

    # Bold gold "7"
    font = _load_font(int(size * 0.56))
    glyph = "7"
    bbox = draw.textbbox((0, 0), glyph, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) / 2 - bbox[0]
    ty = (size - th) / 2 - bbox[1] - size * 0.02

    # Soft drop shadow
    shadow_off = max(2, int(size * 0.02))
    draw.text((tx + shadow_off, ty + shadow_off), glyph, font=font, fill=(5, 22, 15, 190))
    draw.text((tx, ty), glyph, font=font, fill=(244, 197, 83, 255))

    # Small corner accent pips (5 / 2 / 3 nod)
    pip_r = max(3, int(size * 0.026))
    for cx, cy in (
        (size * 0.22, size * 0.22),
        (size * 0.78, size * 0.78),
    ):
        draw.ellipse(
            (cx - pip_r, cy - pip_r, cx + pip_r, cy + pip_r),
            fill=(244, 197, 83, 180),
        )
    return img


def main() -> None:
    base = render_icon(512)
    png_path = OUT_DIR / "icon.png"
    ico_path = OUT_DIR / "icon.ico"
    base.resize((256, 256), Image.Resampling.LANCZOS).save(png_path, format="PNG")
    base.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"wrote {png_path} and {ico_path}")


if __name__ == "__main__":
    main()
