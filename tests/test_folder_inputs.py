"""Tests for recursive folder inputs (converter / recorder / player)."""
import os

import cv2
import numpy as np

import ascii_common
import ascii_converter
import pytest


def test_unicode_paths(tmp_path):
    """cv2 on Windows chokes on non-ASCII paths; helpers must not."""
    folder = tmp_path / 'フォルダ with spaces_1'
    folder.mkdir()
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, 40:] = (90, 200, 30)
    p = str(folder / '映像.png')
    assert ascii_common.imwrite_unicode(p, img)
    back = ascii_common.imread_unicode(p)
    assert back is not None and back.shape == img.shape
    assert np.array_equal(back, img)


def test_unicode_end_to_end(tmp_path, no_ffmpeg):
    """video -> .ascii -> video, all filenames non-ASCII."""
    import ascii_recorder
    src = str(tmp_path / '映像.mp4')
    vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*'mp4v'), 24.0, (160, 80))
    for i in range(8):
        img = np.full((80, 160, 3), 20 + i * 20, np.uint8)
        cv2.rectangle(img, (i * 15, 10), (i * 15 + 30, 60), (240, 180, 40), -1)
        vw.write(img)
    vw.release()
    a = str(tmp_path / '映像.ascii')
    ascii_converter.video_to_ascii(src, output_path=a, ascii_width=40,
                                   extract_audio_flag=False, color=True)
    out = str(tmp_path / '映像 video.mp4')
    assert ascii_recorder.ASCIIVideoRecorder(a, out).record()
    assert os.path.exists(out) and os.path.getsize(out) > 1000


@pytest.fixture()
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr(ascii_converter, 'FFMPEG_PATH', 'definitely-no-ffmpeg-xyz')


def _png(path, value):
    img = np.full((60, 120, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_expand_inputs_recursive(tmp_path):
    _png(tmp_path / 'a.png', 90)
    sub = tmp_path / 'deep' / 'deeper'
    sub.mkdir(parents=True)
    _png(sub / 'b.png', 128)
    _png(sub / 'c.jpg', 30)
    (sub / 'notes.txt').write_text('ignore me')
    out = ascii_common.expand_inputs([str(tmp_path)], ('.png', '.jpg'))
    names = [os.path.basename(p) for p in out]
    assert names == ['a.png', 'b.png', 'c.jpg']     # sorted, recursive, txt skipped
    # plain file passes through
    assert ascii_common.expand_inputs([str(sub / 'b.png')], ('.png',)) == [str(sub / 'b.png')]
    # strict mode: wrong-extension files are filtered (player/recorder .ascii gate)
    assert ascii_common.expand_inputs([str(sub / 'notes.txt')], ('.ascii',), strict=True) == []
    assert ascii_common.expand_inputs([str(sub / 'notes.txt')], ('.ascii',)) == [str(sub / 'notes.txt')]
    # missing path is skipped with a message
    assert ascii_common.expand_inputs([str(tmp_path / 'nope')], ('.png',)) == []


def test_converter_folder_batch(tmp_path, no_ffmpeg, monkeypatch, capsys):
    root = tmp_path / 'inbox'
    (root / 'nested').mkdir(parents=True)
    _png(root / 'one.png', 40)
    _png(root / 'nested' / 'two.jpg', 200)
    (root / 'readme.md').write_text('skip')
    monkeypatch.setattr('sys.argv', ['prog', str(root), '-w', '32', '--no-audio'])
    ascii_converter.main()
    assert (root / 'one_standard.ascii').exists()
    assert (root / 'nested' / 'two_standard.ascii').exists()
    out = capsys.readouterr().out
    assert 'Batch mode: 2' in out


def test_recorder_folder_batch(tmp_path, no_ffmpeg, monkeypatch):
    # a tiny 4-frame video -> two v2 color .ascii files in a folder + subfolder
    vid = tmp_path / 'src.mp4'
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*'mp4v'), 24.0, (120, 60))
    for i in range(4):
        img = np.full((60, 120, 3), 30 + i * 50, dtype=np.uint8)
        cv2.rectangle(img, (i * 20, 10), (i * 20 + 30, 50), (200, 200, 200), -1)
        vw.write(img)
    vw.release()
    src = tmp_path / 'clips'
    (src / 'deep').mkdir(parents=True)
    a = str(src / 'a.ascii')
    b = str(src / 'deep' / 'b.ascii')
    kw = dict(ascii_width=32, extract_audio_flag=False, fmt=2, color=True)
    ascii_converter.video_to_ascii(str(vid), output_path=a, **kw)
    ascii_converter.video_to_ascii(str(vid), output_path=b, **kw)
    out_dir = tmp_path / 'vids'
    import ascii_recorder
    monkeypatch.setattr('sys.argv', ['prog', str(src), str(out_dir)])
    ascii_recorder.main()
    assert (out_dir / 'a.mp4').exists()
    assert (out_dir / 'b.mp4').exists()
