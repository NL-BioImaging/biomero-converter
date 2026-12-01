"""Draw the GUI window icon: two curved arrows (conversion) around a 2x2 grid of wells, in the logo's colours.

Writes src/biomero_converter/gui/logo.png (256x256) and logo.ico (32x32 + 256x256), and docs/images/icon.png
(256x256, on a white disc so it stays visible on the docs' coloured header and on dark backgrounds). Run from anywhere:

    python scripts/make_gui_icon.py
"""
import math
import os

from PIL import Image, ImageDraw

NAVY = (0, 44, 98, 255)
BLUE = (10, 145, 208, 255)
GREEN = (74, 161, 73, 255)
ORANGE = (255, 134, 14, 255)
WELL_COLORS = [BLUE, GREEN, ORANGE, ORANGE]

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
GUI_DIR = os.path.join(REPO_DIR, 'src', 'biomero_converter', 'gui')
DOCS_ICON = os.path.join(REPO_DIR, 'docs', 'images', 'icon.png')


def draw_icon(size=1024, disc=False):
    """The icon at a large size, to be downsampled (drawing small directly gives jagged edges).
    disc: on a white disc, for coloured or dark backgrounds."""
    image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if disc:
        draw.ellipse((0, 0, size - 1, size - 1), fill=(255, 255, 255, 255))
    center = size / 2
    radius = size * 0.40        # centre line of the arrows
    width = size * 0.085        # arrow line width

    for start in (200, 20):     # two arcs, clockwise, with gaps for the arrowheads
        span = 125
        # PIL draws the arc width inward from the bounding circle: centre the line on the radius
        outer = radius + width / 2
        draw.arc((center - outer, center - outer, center + outer, center + outer),
                 start, start + span + 2, fill=NAVY, width=int(width))
        end = math.radians(start + span)            # arrowhead base at the arc end, tip further clockwise
        tip = end + math.radians(24)
        head_out, head_in = radius + width * 1.25, radius - width * 1.25
        draw.polygon([
            (center + head_out * math.cos(end), center + head_out * math.sin(end)),
            (center + radius * math.cos(tip), center + radius * math.sin(tip)),
            (center + head_in * math.cos(end), center + head_in * math.sin(end)),
        ], fill=NAVY)

    grid = size * 0.42
    step = grid / 2
    well_radius = step * 0.36
    left = center - grid / 2
    for index, color in enumerate(WELL_COLORS):
        row, col = divmod(index, 2)
        x, y = left + step * (col + 0.5), left + step * (row + 0.5)
        draw.ellipse((x - well_radius, y - well_radius, x + well_radius, y + well_radius), fill=color)
    return image


def main():
    large = draw_icon(2048).resize((256, 256), Image.LANCZOS)
    small = draw_icon(1024).resize((32, 32), Image.LANCZOS)
    large.save(os.path.join(GUI_DIR, 'logo.png'))
    draw_icon(2048, disc=True).resize((256, 256), Image.LANCZOS).save(DOCS_ICON)
    large.save(os.path.join(GUI_DIR, 'logo.ico'), sizes=[(32, 32), (256, 256)], append_images=[small])


if __name__ == '__main__':
    main()
