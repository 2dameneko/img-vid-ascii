"""Tests for the ASCII desktop mirror (ascii_desktop).

Only the pure conversion source is tested here; the capture itself needs
a real screen (skipped without one), and the Tk loop is exercised manually.
"""
import numpy as np

import ascii_desktop as ad


def _synthetic():
    """Top half dark, bottom half bright — density must follow."""
    img = np.zeros((120, 200, 3), np.uint8)
    img[60:, :] = 240
    return img


def test_push_converts_and_sizes():
    src = ad.DesktopSource(width=100)
    text, colors = src.push(_synthetic())
    assert src.height >= 2
    assert src.metadata['width'] == src.width
    assert src.metadata['height'] == src.height
    lines = text.split('\n')
    assert len(lines) == src.height
    assert colors is None                       # plain mode by default
    dense = '@#%*'
    light_rows = sum(any(c in dense for c in ln) for ln in lines)
    assert light_rows >= src.height // 3        # bright half made glyphs


def test_mode_toggles():
    src = ad.DesktopSource(width=80)
    src.push(_synthetic())
    src.toggle_color()
    text, colors = src.push(_synthetic())
    assert src.has_color and colors is not None
    src.toggle_halfblocks()
    text, colors = src.push(_synthetic())
    assert src.halfblocks and src.color_height == 2 * src.height
    assert len(colors) == 2 * src.height * src.width
    src.cycle_charset()
    src.cycle_dither()
    src.toggle_smooth()
    assert src.dither != 'off' and not src.smooth
    text, _ = src.push(_synthetic())            # still converts fine
    assert text.count('\n') == src.height - 1
    assert 'charset=' in src.status_line()


def test_resize_and_exports_compat():
    src = ad.DesktopSource(width=60)
    src.resize(+40)
    assert src.width == 100
    src.resize(-1000)
    assert src.width == 20                      # clamped
    # the player export helpers must accept this source shape
    from ascii_player import ASCIIVideoPlayer
    helper = ASCIIVideoPlayer(src._path, source=src, audio_override=None)
    src.push(_synthetic())
    helper._last_shown_frame = 0
    helper._grab_txt()                          # R: writes desktop_frame.txt
    import os
    assert os.path.exists(os.path.abspath('desktop_frame.txt'))
    os.remove(os.path.abspath('desktop_frame.txt'))


def test_capture_smoke():
    """Real screen grab (skipped on headless CI)."""
    import pytest
    try:
        img = ad.grab_screen(0, 0, 64, 48)
    except Exception:
        pytest.skip('no screen available')
    if img is None:
        pytest.skip('no screen available')
    assert img.shape == (48, 64, 3)


def test_composer_smoke():
    """Flicker-free composition on a real desktop (skipped headless)."""
    import pytest
    if not ad.IS_WIN:
        pytest.skip('windows-only compositor')
    comp = ad.ScreenComposer(0)
    try:
        img = comp.capture((0, 0, 320, 200))
    except Exception as e:
        pytest.skip(f'no desktop session: {e}')
    assert img.shape == (200, 320, 3)
    comp.close()
