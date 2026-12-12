"""Tests for the optional Rust core (ascii_core)."""
import numpy as np
import pytest

ascii_core = pytest.importorskip("ascii_core")

from ascii_recorder import ASCIIVideoRecorder, prepare_frame_batch_standalone


def test_prepare_char_indices_matches_python():
    char_to_idx = {' ': 0, '#': 1, '@': 2, '.': 3}
    frames = ['#@.\n## ', '@ .\n# #', '\n#@.\n', 'unknown: XYZ#']
    w, h = 4, 3
    rust = ascii_core.prepare_char_indices(frames, w, h, char_to_idx)
    py = prepare_frame_batch_standalone(frames, w, h, char_to_idx)
    assert rust.shape == py.shape == (len(frames), h, w)
    np.testing.assert_array_equal(rust, py)


def test_render_atlas_matches_cpu_renderer():
    rng = np.random.default_rng(11)
    ch, cw = 6, 3
    font = rng.integers(0, 256, (7, ch, cw, 3), dtype=np.uint8)
    r = ASCIIVideoRecorder.__new__(ASCIIVideoRecorder)  # no __init__, just the method
    r.char_height_px, r.char_width_px = ch, cw
    r.font_array = font
    char_indices = rng.integers(-1, 7, (4, 5, 6), dtype=np.int32)
    cpu = r.render_frame_batch_cpu(char_indices)
    rust = ascii_core.render_atlas(char_indices, font)
    assert rust.shape == cpu.shape
    np.testing.assert_array_equal(rust, cpu)


def test_gray_to_ascii_matches_numpy():
    lut = " .:-=+*#%@"
    rng = np.random.default_rng(5)
    gray = rng.integers(0, 256, (20, 30), dtype=np.uint8)
    scale = 255.0 / (len(lut) - 1)
    idx = np.clip((gray / scale).astype(np.uint8), 0, len(lut) - 1)
    expected = '\n'.join(''.join(lut[i] for i in row) for row in idx.tolist())
    assert ascii_core.gray_to_ascii(gray, lut) == expected


def test_empty_batch():
    out = ascii_core.prepare_char_indices([], 4, 2, {'a': 0})
    assert out.shape[0] == 0
