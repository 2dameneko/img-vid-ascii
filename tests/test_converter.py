"""Unit tests for ascii_converter functions (no ffmpeg required)."""
import json
import os
import zipfile

import numpy as np
import cv2
import pytest

import ascii_converter
from charsets import CHAR_SETS, DEFAULT_CHAR_SET


def test_get_char_set_known_and_unknown():
    cs = ascii_converter.get_char_set('blocks')
    assert cs is CHAR_SETS['blocks']
    # unknown name falls back to default
    cs = ascii_converter.get_char_set('no_such_charset')
    assert cs is CHAR_SETS[DEFAULT_CHAR_SET]


def test_get_default_output_filename():
    out = ascii_converter.get_default_output_filename(os.path.join('a', 'b', 'video.mp4'), 'blocks')
    assert os.path.basename(out) == 'video_blocks.ascii'
    assert os.path.dirname(out) == os.path.join('a', 'b')


def test_get_optimal_ascii_dimensions():
    w, h = ascii_converter.get_optimal_ascii_dimensions(1920, 1080)
    assert w >= 20 and h >= 10
    # portrait video
    w, h = ascii_converter.get_optimal_ascii_dimensions(1080, 1920)
    assert w >= 20 and h >= 10


def test_process_frame_direct_shape():
    """ASCII frame must have exactly height rows of width chars."""
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (700, 400), (255, 255, 255), -1)
    cs = ascii_converter.get_char_set('standard')
    width = 80
    height_ratio = 480 / 854 / 2
    art = ascii_converter.process_frame_direct(frame, width, height_ratio, cs)
    lines = art.split('\n')
    assert len(lines) == int(width * height_ratio)
    assert all(len(line) == width for line in lines)
    # white box -> dense chars, black border -> spaces
    assert ' ' in lines[0]
    assert any('#' in line or '%' in line or '@' in line for line in lines)


def test_process_frame_direct_uses_only_charset_chars():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (200, 400, 3), dtype=np.uint8)
    cs = ascii_converter.get_char_set('blocks')
    art = ascii_converter.process_frame_direct(frame, 50, 200 / 400 / 2, cs)
    allowed = set(cs['chars']) | {'\n'}
    assert set(art) <= allowed


def test_process_frame_direct_deterministic():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (200, 400, 3), dtype=np.uint8)
    cs = ascii_converter.get_char_set('standard')
    a = ascii_converter.process_frame_direct(frame, 60, 200 / 400 / 2, cs)
    b = ascii_converter.process_frame_direct(frame.copy(), 60, 200 / 400 / 2, cs)
    assert a == b


@pytest.fixture(scope='module')
def synthetic_png(tmp_path_factory):
    p = tmp_path_factory.mktemp('img') / 'synth.png'
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (550, 250), (240, 30, 30), -1)
    cv2.circle(img, (300, 150), 80, (20, 220, 20), -1)
    cv2.imwrite(str(p), img)
    return str(p)


@pytest.fixture(scope='module')
def synthetic_video(tmp_path_factory):
    p = tmp_path_factory.mktemp('vid') / 'synth.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(str(p), fourcc, 24.0, (320, 180))
    rng = np.random.default_rng(1)
    for i in range(24):
        img = np.full((180, 320, 3), 30 + i * 4, dtype=np.uint8)
        cv2.circle(img, (int(160 + 100 * np.cos(i / 3)), 90), 40,
                   (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    assert os.path.getsize(str(p)) > 0
    return str(p)


@pytest.fixture()
def no_ffmpeg(monkeypatch):
    """Force audio extraction to fail so tests do not need ffmpeg."""
    monkeypatch.setattr(ascii_converter, 'FFMPEG_PATH',
                        'definitely-no-ffmpeg-xyz')


def test_image_to_ascii_format(tmp_path, synthetic_png, no_ffmpeg):
    """Output must be a ZIP with video.ascii: JSON header + '='-separated frames."""
    out = str(tmp_path / 'out.ascii')
    ascii_converter.video_to_ascii(synthetic_png, output_path=out,
                                   ascii_width=48, extract_audio_flag=False)
    assert zipfile.is_zipfile(out)
    with zipfile.ZipFile(out) as z:
        assert 'video.ascii' in z.namelist()
        data = z.read('video.ascii').decode('utf-8')
    first, rest = data.split('\n', 1)
    meta = json.loads(first)
    assert meta['width'] == 48
    assert meta['height'] == int(48 * 300 / 600 / 2)
    assert meta['total_frames'] == 1
    assert meta['has_audio'] is False
    assert meta['char_set'] == 'standard'
    frames = [f for f in rest.split('=' * 48) if f.strip()]
    assert len(frames) == 1
    # frame content: strip surrounding newlines of the batch separator format
    body = frames[0].strip('\n')
    assert len(body.split('\n')) == meta['height']


def test_video_to_ascii_roundtrip_frames(tmp_path, synthetic_video, no_ffmpeg):
    out = str(tmp_path / 'v.ascii')
    ascii_converter.video_to_ascii(synthetic_video, output_path=out,
                                   ascii_width=40, extract_audio_flag=False)
    with zipfile.ZipFile(out) as z:
        data = z.read('video.ascii').decode('utf-8')
    first, rest = data.split('\n', 1)
    meta = json.loads(first)
    assert meta['total_frames'] == 24
    assert meta['fps'] == pytest.approx(24.0, abs=0.5)
    # line-based parse (robust against '=' runs inside content)
    h = meta['height']
    sep = '=' * 40
    lines = [ln.rstrip('\r') for ln in rest.split('\n')]
    assert lines[h - 1] != ''  # sanity: frame has content lines
    for i in range(24):
        assert lines[i * (h + 1) + h] == sep, f'missing separator after frame {i}'


def test_video_to_ascii_charset_option(tmp_path, synthetic_png, no_ffmpeg):
    out = str(tmp_path / 'b.ascii')
    ascii_converter.video_to_ascii(synthetic_png, output_path=out,
                                   ascii_width=48, char_set_name='blocks',
                                   extract_audio_flag=False)
    with zipfile.ZipFile(out) as z:
        data = z.read('video.ascii').decode('utf-8')
    meta = json.loads(data.split('\n', 1)[0])
    assert meta['char_set'] == 'blocks'
    body = data.split('\n', 1)[1]
    # legacy files may contain CRLF line endings
    assert set(body) <= set(CHAR_SETS['blocks']['chars']) | {'=', '\n', '\r'}


def test_no_compress_writes_plain_file(tmp_path, synthetic_png, no_ffmpeg):
    """--no-compress must produce a readable plain (non-ZIP) .ascii file."""
    import ascii_common
    out = str(tmp_path / 'plain.ascii')
    ascii_converter.video_to_ascii(synthetic_png, output_path=out, ascii_width=48,
                                   extract_audio_flag=False, compress_flag=False)
    assert not zipfile.is_zipfile(out)
    text, _ = ascii_common.read_ascii_payload(out)
    meta, body = ascii_common.parse_header(text)
    assert meta['width'] == 48
    assert body.strip()


def test_lf_line_endings_in_container(tmp_path, synthetic_png, no_ffmpeg):
    """New files must store LF (not CRLF) inside the container."""
    out = str(tmp_path / 'lf.ascii')
    ascii_converter.video_to_ascii(synthetic_png, output_path=out, ascii_width=48,
                                   extract_audio_flag=False)
    with zipfile.ZipFile(out) as z:
        raw = z.read('video.ascii')
    assert b'\r' not in raw


def test_write_frames_batch_format(tmp_path):
    p = tmp_path / 'f.ascii'
    p.write_text('META\n', encoding='utf-8')
    ascii_converter.write_frames_batch(str(p), ['AB\nCD', 'EF\nGH'], 2)
    content = p.read_text(encoding='utf-8')
    assert content == 'META\nAB\nCD\n==\nEF\nGH\n==\n'


def test_frame_shift_bug():
    """Regression: recorder-side parsing of a frame part as the file stores it.

    In a .ascii body, every frame after the first is stored between separators as
    '\\n<ascii>\\n'.  prepare_frame_batch_standalone must not let that leading
    newline shift frame rows down and drop the bottom line.
    """
    from ascii_recorder import prepare_frame_batch_standalone
    cs = {c: i for i, c in enumerate(' .:-=+*#%@')}
    ascii_art = '.:---\n..::.\n**##\n####\n%%%%'
    part = '\n' + ascii_art + '\n'
    idx = prepare_frame_batch_standalone([part], 5, 5, cs)
    lines = ascii_art.split('\n')
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            assert idx[0, y, x] == cs.get(ch, -1), f'row {y} col {x} shifted'
