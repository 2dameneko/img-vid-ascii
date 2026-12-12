"""Unit tests for ascii_recorder helpers.

Only cheap unit-level tests here; full .ascii -> mp4 recording is covered by
the round-trip integration test (marked slow) and the benchmarks.
"""
import json
import os
import sys
import zipfile

import numpy as np
import pytest

import ascii_recorder
from ascii_recorder import ASCIIVideoRecorder, is_runic_char, prepare_frame_batch_standalone


@pytest.fixture
def recorder(tmp_path):
    r = ASCIIVideoRecorder(str(tmp_path / 'in.ascii'), str(tmp_path / 'out.mp4'))
    yield r
    r.cleanup()


def test_is_runic_char():
    assert is_runic_char('ᚠ')      # Fehu
    assert not is_runic_char('A')
    assert not is_runic_char('█')


def test_calculate_output_dimensions_even_and_bounded(recorder):
    w, h = recorder.calculate_output_dimensions(300, 150)  # 3000x3000 raw
    assert w % 2 == 0 and h % 2 == 0
    assert w <= recorder.max_width and h <= recorder.max_height
    # small frame: no upscaling (scale_factor capped at 1.0)
    w, h = recorder.calculate_output_dimensions(50, 20)
    assert (w, h) == (500, 400)


def test_prepare_frame_batch_standalone_mapping():
    char_to_idx = {' ': 0, '#': 1, '@': 2}
    frames = ['#@\n##', '@ \n#@']
    idx = prepare_frame_batch_standalone(frames, 2, 2, char_to_idx)
    assert idx.shape == (2, 2, 2)
    assert idx[0, 0, 0] == 1 and idx[0, 0, 1] == 2
    assert idx[0, 1, 0] == 1 and idx[0, 1, 1] == 1
    assert idx[1, 0, 0] == 2 and idx[1, 0, 1] == 0
    # unknown chars -> -1
    idx = prepare_frame_batch_standalone(['X#'], 2, 1, char_to_idx)
    assert idx[0, 0, 0] == -1 and idx[0, 0, 1] == 1


def test_prepare_frame_batch_standalone_pads_and_truncates():
    char_to_idx = {' ': 0, '#': 1}
    idx = prepare_frame_batch_standalone(['####', '#', '##\n##\n##'], 2, 2, char_to_idx)
    # frame 0 truncated to width 2
    assert idx.shape == (3, 2, 2)
    # frame 1 short line padded with spaces (index 0)
    assert idx[1, 0, 0] == 1 and idx[1, 0, 1] == 0
    # frame 2 has 3 lines, only first 2 kept
    assert (idx[2] >= 0).all()


def test_numba_and_cpu_render_match(recorder):
    """Numba-parallel renderer must produce identical output to CPU fallback."""
    recorder.char_width_px, recorder.char_height_px = 4, 8
    n = 5
    rng = np.random.default_rng(3)
    font = rng.integers(0, 256, (n, 8, 4, 3), dtype=np.uint8)
    recorder.font_array = font
    recorder.font_array_flat = font.reshape(-1)
    char_indices = rng.integers(-1, n, (3, 6, 7), dtype=np.int32)
    cpu = recorder.render_frame_batch_cpu(char_indices)
    nb = ascii_recorder.render_chars_batch_numba(
        char_indices, recorder.font_array_flat,
        recorder.char_height_px, recorder.char_width_px,
        char_indices.shape[1], char_indices.shape[2])
    np.testing.assert_array_equal(cpu, nb)


def test_create_font_array(tmp_path):
    r = ASCIIVideoRecorder(str(tmp_path / 'in.ascii'), str(tmp_path / 'out.mp4'))
    r.char_set = " .#@"
    assert r.create_font_array()
    assert r.font_array is not None
    # space must map to an all-black (blank) tile
    sp = r.char_to_idx[' ']
    assert (r.font_array[sp] == 0).all()
    # all charset chars present
    assert set(r.char_to_idx) == {' ', '.', '#', '@'}
    r.cleanup()


def test_detect_gpu_encoder_returns_valid(recorder):
    enc = recorder.detect_gpu_encoder()
    assert enc is None or isinstance(enc, str)


def test_quality_settings_match_encoder(recorder):
    recorder.gpu_encoder = None
    s = recorder.get_ffmpeg_quality_settings()
    assert 'libx264' in s
    recorder.gpu_encoder = 'h264_nvenc'
    s = recorder.get_ffmpeg_quality_settings()
    assert 'h264_nvenc' in s


def test_extract_files_zip(tmp_path):
    """A hand-built .ascii zip must extract to (ascii_file, audio_file)."""
    payload = json.dumps({'fps': 30, 'width': 2, 'height': 1, 'total_frames': 1}) + \
        '\n##\n==\n'
    src = tmp_path / 'x.ascii'
    with zipfile.ZipFile(src, 'w') as z:
        z.writestr('video.ascii', payload)
    r = ASCIIVideoRecorder(str(src), str(tmp_path / 'out.mp4'))
    ascii_file, audio = r.extract_files()
    assert ascii_file and ascii_file.endswith('video.ascii')
    assert audio is None
    r.cleanup()
