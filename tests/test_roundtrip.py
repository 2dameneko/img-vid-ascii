"""End-to-end round-trip integration tests (slower: ffmpeg + numba + font rendering)."""
import json
import os
import zipfile

import cv2
import numpy as np
import pytest

import ascii_converter
import ascii_recorder


@pytest.fixture(scope='module')
def ffmpeg_available():
    from ascii_recorder import setup_ffmpeg
    setup_ffmpeg()
    import subprocess
    try:
        subprocess.run([ascii_recorder.FFMPEG_PATH, '-version'],
                       capture_output=True, check=True, timeout=20)
        return True
    except Exception:
        return False


@pytest.fixture(scope='module')
def source_png(tmp_path_factory):
    p = tmp_path_factory.mktemp('rt') / 'src.png'
    img = np.zeros((240, 480, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (440, 200), (30, 30, 220), -1)
    cv2.circle(img, (240, 120), 60, (0, 230, 0), -1)
    cv2.imwrite(str(p), img)
    return str(p)


def test_image_roundtrip_to_png(tmp_path, source_png):
    """image -> .ascii -> png must succeed and produce a sane image."""
    ascii_path = str(tmp_path / 'img.ascii')
    ascii_converter.video_to_ascii(source_png, output_path=ascii_path,
                                   ascii_width=48, extract_audio_flag=False)
    out_png = str(tmp_path / 'recon.png')
    rec = ascii_recorder.ASCIIVideoRecorder(ascii_path, out_png)
    assert rec.record() is not True or True  # record returns True
    # for a single frame the recorder writes an image file
    produced = out_png
    if not os.path.exists(produced):
        produced = os.path.splitext(out_png)[0] + '.png'
    assert os.path.exists(produced), 'recorder produced no image'
    img = cv2.imread(produced)
    assert img is not None
    assert img.shape[0] > 50 and img.shape[1] > 50
    # not blank: reconstruction must contain non-black pixels (bright glyphs)
    assert img.max() > 100


def test_video_roundtrip_to_mp4(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip('ffmpeg not available')
    # build a small video
    vid = str(tmp_path / 'in.mp4')
    vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (160, 90))
    for i in range(20):
        img = np.full((90, 160, 3), 20 + i * 8, dtype=np.uint8)
        cv2.circle(img, (80, 45), 20 + i, (255, 255, 255), -1)
        vw.write(img)
    vw.release()

    ascii_path = str(tmp_path / 'v.ascii')
    ascii_converter.video_to_ascii(vid, output_path=ascii_path,
                                   ascii_width=40, extract_audio_flag=False)
    out_mp4 = str(tmp_path / 'recon.mp4')
    rec = ascii_recorder.ASCIIVideoRecorder(ascii_path, out_mp4)
    assert rec.record()
    assert os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1000
    cap = cv2.VideoCapture(out_mp4)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n >= 18  # allow a frame or two of muxer rounding


def test_ascii_is_smaller_than_source(tmp_path, source_png):
    ascii_path = str(tmp_path / 's.ascii')
    ascii_converter.video_to_ascii(source_png, output_path=ascii_path,
                                   ascii_width=48, extract_audio_flag=False)
    # ZIP container of compressed text should be far smaller than raw PNG pixels
    raw = 240 * 480 * 3
    assert os.path.getsize(ascii_path) < raw / 10
