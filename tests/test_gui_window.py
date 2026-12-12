"""Tests for the GUI window viewer (ascii_window).

Only the pure parts (glyph-atlas renderer, input resolution) are tested;
the Tk mainloop itself is exercised manually — headless CI has no display.
"""
import os

import numpy as np

import ascii_common
import ascii_window as aw


def _pal():
    return ascii_common.palette_rgb_bgr()


def test_renderer_blackwhite_shape_and_ink():
    r = aw.WindowRenderer()
    img = r.render(" @\n  ", None, 'standard', False, None, cw=10, ch=20)
    assert img.shape == (2 * 20, 2 * 10, 3)
    # '@' cell must have bright pixels, the space cell must be pure black
    assert img[:20, :10].max() == 0
    assert img[:20, 10:20].max() > 128


def test_renderer_glyphs_tinted_by_color():
    r = aw.WindowRenderer()
    pal = _pal()
    # one '@' cell colored with palette entry 7 (a saturated color)
    colors = bytes([7])
    img = r.render("@", colors, 'standard', False, None, cw=10, ch=20)
    tinted = img[img.max(axis=2) > 30]
    assert len(tinted) > 0
    # every lit pixel must lie between black and the palette color
    assert (tinted <= pal[7]).all()
    # the fully lit stroke pixels reach the palette color itself
    assert (tinted == pal[7]).any()


def test_renderer_halfblocks_solid_rows():
    r = aw.WindowRenderer()
    pal = _pal()
    text = "ab\ncd"                                  # 2 text rows
    grid = np.array([[11, 22], [33, 44], [55, 66], [77, 88]], np.uint8)
    img = r.render(text, grid.tobytes(), 'standard', True,
                   color_height=4, cw=10, ch=20)
    assert img.shape == (4 * 10, 2 * 10, 3)          # 2h rows of ch/2 px
    assert (img[0, :10] == pal[11]).all()            # row 0 top half
    assert (img[10, :10] == pal[33]).all()           # row 0 bottom half
    assert (img[30, 10:20] == pal[88]).all()         # row 1 bottom right


def test_renderer_charset_atlas_cached_per_size():
    r = aw.WindowRenderer()
    a1 = r.atlas('standard', 10, 20)
    a2 = r.atlas('standard', 10, 20)
    a3 = r.atlas('standard', 15, 30)
    assert a1 is a2 and a1 is not a3
    tiles, charmap = a1
    assert tiles.shape[1:] == (20, 10, 3)
    assert ' ' in charmap and '@' in charmap


def test_resolve_items_prefers_ascii(tmp_path):
    import cv2
    (tmp_path / 'b.png').write_bytes(b'\x89PNG\r\n\x1a\n')
    (tmp_path / 'a.ascii').write_bytes(b'x')
    assert aw.resolve_items(str(tmp_path)) == [str(tmp_path / 'a.ascii')]
    (tmp_path / 'a.ascii').unlink()
    assert aw.resolve_items(str(tmp_path)) == [str(tmp_path / 'b.png')]


def test_status_writer_extracts_last_line():
    seen = []
    w = aw.GuiStatusWriter(seen.append)
    w.write("Saving clip_standard.ascii ...")
    assert seen == []                                # no newline yet
    w.write("\n[50%] \rSaved: clip_standard.ascii\n")
    assert seen == ["Saved: clip_standard.ascii"]
    w.write("\x1b[2J\x1b[Hframe 3\n")                # ANSI-stripped lines
    assert seen[-1] == "frame 3"
