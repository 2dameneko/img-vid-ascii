"""Tests for format v2 (binary delta frames), color, half-blocks, presets,
probe and live mode."""
import json
import os
import zipfile

import cv2
import numpy as np
import pytest

import ascii_common
import ascii_converter


@pytest.fixture()
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr(ascii_converter, 'FFMPEG_PATH', 'definitely-no-ffmpeg-xyz')


@pytest.fixture()
def gradient_png(tmp_path_factory):
    p = tmp_path_factory.mktemp('v2') / 'grad.png'
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    for i in range(240):
        img[:, i] = (i, 255 - i // 2, 128)
    cv2.imwrite(str(p), img)
    return str(p)


# ---------------------------------------------------------------- v2 core

def test_rowdelta_roundtrip():
    t1, t2 = 'AB\nCD', 'AB\nCE'
    d = ascii_common.rowdelta_encode(t2, t1)
    assert ascii_common.rowdelta_decode(d, t1) == t2
    # first frame / no prev
    d0 = ascii_common.rowdelta_encode(t1, None)
    assert ascii_common.rowdelta_decode(d0, '') == t1
    # unicode + long rows
    t3 = '▀' * 300 + '\n' + 'x' * 400
    assert ascii_common.rowdelta_decode(
        ascii_common.rowdelta_encode(t3, t2), t2) == t3


def test_v2_record_roundtrip_raw_and_delta():
    text1, text2 = 'AB\nCD', 'AB\nCE'
    rec1 = ascii_common.encode_frame_record(text1.encode(), None, ascii_common.MODE_KEY)
    delta = ascii_common.rowdelta_encode(text2, text1)
    rec2 = ascii_common.encode_frame_record(delta, None, ascii_common.MODE_DELTA)
    buf = rec1 + rec2
    pos, mode, payload, colors = ascii_common.decode_frame_record(buf, 0)
    assert mode == ascii_common.MODE_KEY and payload.decode() == text1
    pos2, mode2, payload2, _ = ascii_common.decode_frame_record(buf, pos)
    assert mode2 == ascii_common.MODE_DELTA
    assert ascii_common.rowdelta_decode(payload2, text1) == text2


def test_image_to_v2_and_back(tmp_path, gradient_png, no_ffmpeg):
    out = str(tmp_path / 'v2.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, fmt=2)
    assert zipfile.is_zipfile(out)
    with zipfile.ZipFile(out) as z:
        assert z.getinfo('video.ascii').compress_type == zipfile.ZIP_DEFLATED
    src = ascii_common.load_ascii(out)
    assert src.format == 2
    assert src.count == 1
    text, colors = src.frame(0)
    assert len(text.split('\n')) == src.height
    assert all(len(l) == src.width for l in text.split('\n'))


@pytest.fixture(scope='module')
def moving_video(tmp_path_factory):
    p = tmp_path_factory.mktemp('v2vid') / 'move.mp4'
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 24.0, (200, 100))
    for i in range(60):
        img = np.full((100, 200, 3), 40, dtype=np.uint8)
        cv2.rectangle(img, (i * 2, 20), (i * 2 + 40, 80), (220, 220, 220), -1)
        vw.write(img)
    vw.release()
    return str(p)


def test_v2_video_keyframes_seek_and_random_access(tmp_path, moving_video, no_ffmpeg):
    out = str(tmp_path / 'v2v.ascii')
    ascii_converter.video_to_ascii(moving_video, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, fmt=2,
                                   keyframe_interval=10)
    src = ascii_common.load_ascii(out)
    assert src.count == 60
    assert src.metadata['keyframe_interval'] == 10
    assert [kf for kf, _ in src.metadata['seek_table']] == list(range(0, 60, 10))

    # sequential and random access must agree
    seq = [src.frame(i)[0] for i in range(60)]
    for i in [59, 0, 25, 25, 10, 55, 33]:
        assert src.frame(i)[0] == seq[i], f'random access frame {i} mismatch'


def test_v2_v1_sizes_shrink_with_delta(tmp_path, moving_video, no_ffmpeg):
    out1 = str(tmp_path / 'v1.ascii')
    out2 = str(tmp_path / 'v2.ascii')
    kw = dict(ascii_width=40, extract_audio_flag=False)
    ascii_converter.video_to_ascii(moving_video, output_path=out1, **kw)
    ascii_converter.video_to_ascii(moving_video, output_path=out2, fmt=2, **kw)
    s1, s2 = os.path.getsize(out1), os.path.getsize(out2)
    # v2 row-copy delta shrinks the *uncompressed* body by >50%; after the
    # final DEFLATE both are saturating, v2 pays only for seek table/metadata
    r1 = len(zipfile.ZipFile(out1).read('video.ascii'))
    r2 = len(zipfile.ZipFile(out2).read('video.ascii'))
    assert r2 < r1 * 0.75, f'v2 body ({r2}) should be much smaller than v1 ({r1})'
    assert s2 <= s1 * 1.10, f'v2 file ({s2}) should be close to v1 ({s1})'


# ---------------------------------------------------------------- color

def test_color_roundtrip(tmp_path, gradient_png, no_ffmpeg):
    out = str(tmp_path / 'c.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, fmt=2, color=True)
    src = ascii_common.load_ascii(out)
    assert src.has_color
    text, colors = src.frame(0)
    assert colors is not None
    assert len(colors) == src.width * src.height
    assert src.color_height == src.height
    # palette indices must be valid
    assert max(colors) < 216


def test_halfblocks_roundtrip(tmp_path, gradient_png, no_ffmpeg):
    out = str(tmp_path / 'h.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, fmt=2, halfblocks=True)
    src = ascii_common.load_ascii(out)
    assert src.halfblocks and src.has_color
    text, colors = src.frame(0)
    assert set(text.replace('\n', '')) == {'▀'}
    assert len(colors) == src.width * src.height * 2  # two half-cells per row


# ---------------------------------------------------------------- dither

def test_dither_bayer_and_fs(tmp_path, gradient_png, no_ffmpeg):
    for mode in ('fs', 'bayer'):
        out = str(tmp_path / f'd_{mode}.ascii')
        ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                       extract_audio_flag=False, dither=mode)
        src = ascii_common.load_ascii(out)
        text, _ = src.frame(0)
        assert len(text.split('\n')) == src.height


def test_apply_dither_output_in_range():
    gray = np.arange(0, 256, 4, dtype=np.uint8).reshape(8, 8)
    for mode in ('fs', 'bayer'):
        out = ascii_converter.apply_dither(gray, 10, mode)
        assert out.min() >= 0 and out.max() <= 255


def test_fs_dither_rust_matches_python():
    """The Rust error diffusion must equal the Python reference loop."""
    ascii_core = pytest.importorskip('ascii_core')
    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    step = 255.0 / 9
    g = gray.astype(np.float32).copy()
    out = g.copy()
    for y in range(g.shape[0]):
        for x in range(g.shape[1]):
            old = g[y, x]
            q = min(255.0, max(0.0, round(old / step) * step))
            out[y, x] = q
            err = old - q
            if x + 1 < g.shape[1]:
                g[y, x + 1] += err * 7 / 16
            if y + 1 < g.shape[0]:
                if x > 0:
                    g[y + 1, x - 1] += err * 3 / 16
                g[y + 1, x] += err * 5 / 16
                if x + 1 < g.shape[1]:
                    g[y + 1, x + 1] += err * 1 / 16
    rust = np.asarray(ascii_core.fs_dither(np.ascontiguousarray(gray), 10))
    assert np.abs(rust - out).max() < 1e-4


# ---------------------------------------------------------------- probe / live

def test_probe_output(tmp_path, gradient_png, no_ffmpeg):
    out = str(tmp_path / 'p.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                   extract_audio_flag=False)
    text = ascii_common.probe(out)
    assert 'Frames: 1' in text
    assert 'Charset: standard' in text


def test_live_mode_streaming(tmp_path, moving_video, no_ffmpeg):
    out = str(tmp_path / 'live.ascii')
    ascii_converter.video_to_ascii(moving_video, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, live=True)
    # plain text file, header says live, all frames present
    assert not zipfile.is_zipfile(out)
    src = ascii_common.load_ascii(out)
    assert src.count == 60
    assert src.metadata['total_frames'] == -1


# ---------------------------------------------------------------- presets

def test_preset_share_produces_color_v2(tmp_path, gradient_png, no_ffmpeg):
    from ascii_converter import PRESETS
    preset = dict(PRESETS['share'])
    ascii_converter.video_to_ascii(gradient_png, output_path=str(tmp_path / 's.ascii'),
                                   ascii_width=preset['width'],
                                   extract_audio_flag=False, fmt=preset['fmt'],
                                   color=preset['color'], dither=preset['dither'])
    src = ascii_common.load_ascii(str(tmp_path / 's.ascii'))
    assert src.format == 2 and src.has_color


# ---------------------------------------------------------------- recorder color

def test_color_flag_implies_format_v2(tmp_path, gradient_png, no_ffmpeg, monkeypatch):
    out = str(tmp_path / 'auto2.ascii')
    monkeypatch.setattr('sys.argv', ['prog', gradient_png, '-o', out, '--color',
                                     '--no-audio'])
    ascii_converter.main()
    src = ascii_common.load_ascii(out)
    assert src.format == 2 and src.has_color


def test_api_color_implies_format_v2(tmp_path, gradient_png, no_ffmpeg):
    """video_to_ascii(color=True) must not silently drop the color layer."""
    out = str(tmp_path / 'api2.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=out, ascii_width=40,
                                   extract_audio_flag=False, color=True)
    src = ascii_common.load_ascii(out)
    assert src.format == 2 and src.has_color


def test_recorder_color_and_halfblocks(tmp_path, gradient_png, no_ffmpeg):
    import ascii_recorder
    ascii_path = str(tmp_path / 'col.ascii')
    ascii_converter.video_to_ascii(gradient_png, output_path=ascii_path, ascii_width=40,
                                   extract_audio_flag=False, fmt=2, color=True)
    rec = ascii_recorder.ASCIIVideoRecorder(ascii_path, str(tmp_path / 'col_out'))
    assert rec.record()
    png = str(tmp_path / 'col_out.png')
    assert os.path.exists(png)
    img = cv2.imread(png)
    # colored output must not be grayscale (r != g somewhere)
    diff = np.abs(img[..., 0].astype(int) - img[..., 2].astype(int))
    assert diff.max() > 20


def test_recorder_halfblocks_video_path(tmp_path, moving_video, no_ffmpeg):
    """Multi-frame half-blocks uses the streaming pipeline (no glyph atlas)."""
    import ascii_recorder
    ascii_path = str(tmp_path / 'hb.ascii')
    ascii_converter.video_to_ascii(moving_video, output_path=ascii_path, ascii_width=40,
                                   extract_audio_flag=False, fmt=2, halfblocks=True)
    out = str(tmp_path / 'hb.mp4')
    rec = ascii_recorder.ASCIIVideoRecorder(ascii_path, out)
    assert rec.record()
    assert os.path.exists(out) and os.path.getsize(out) > 1000
