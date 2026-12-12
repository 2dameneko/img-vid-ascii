"""Live ASCII playback of normal video files (player live mode)."""
import os
import time

import cv2
import numpy as np
import pytest

import ascii_player


@pytest.fixture(scope='module')
def tiny_video(tmp_path_factory):
    p = tmp_path_factory.mktemp('live') / 'tiny.mp4'
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (160, 80))
    for i in range(40):
        img = np.full((80, 160, 3), i * 5, dtype=np.uint8)
        cv2.rectangle(img, (i * 3, 10), (i * 3 + 25, 60), (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    return str(p)


def test_live_source_sequential_and_seek(tiny_video):
    src = ascii_player.LiveVideoSource(tiny_video, width=40)
    assert src.count == 40
    first, _ = src.frame(0)
    assert len(first.split('\n')) == src.height
    assert all(len(l) <= src.width for l in first.split('\n'))
    texts = [src.frame(i)[0] for i in range(1, src.count)]
    assert texts[10] != texts[0]          # content actually changes
    again, _ = src.frame(0)               # backward seek path
    assert again == first
    src.close()


def test_live_source_color(tiny_video):
    src = ascii_player.LiveVideoSource(tiny_video, width=40, color=True)
    assert src.has_color
    text, colors = src.frame(3)
    assert colors is not None and len(colors) == src.width * src.height
    src.close()


def test_live_source_image(tmp_path):
    from ascii_common import imwrite_unicode
    p = str(tmp_path / '映像.png')
    assert imwrite_unicode(p, np.random.default_rng(3).integers(0, 256, (60, 120, 3),
                                                                dtype=np.uint8))
    src = ascii_player.LiveVideoSource(p, width=32)
    assert src.count == 1
    text, _ = src.frame(0)
    assert text
    src.close()


def test_live_source_hotkey_reconfig(tiny_video):
    """Hotkeys re-render the pending frame instantly, no re-decode."""
    src = ascii_player.LiveVideoSource(tiny_video, width=60)
    text0, _ = src.frame(0)
    src.cycle_charset()                       # N
    assert src.char_set_name != 'standard'
    assert src.frame(src.count - 1)[0] != text0   # same frame, new charset
    src.cycle_dither()                        # D
    assert src.dither == 'bayer'
    src.toggle_color()                        # C
    assert src.has_color
    t, colors = src.frame(src.count - 1)
    assert colors is not None
    src.toggle_halfblocks()                   # T
    assert src.halfblocks and src.color_height == 2 * src.height
    assert set(src.frame(src.count - 1)[0].replace('\n', '')) == {'▀'}
    src.toggle_color()                        # C off -> half-blocks drop too
    assert not src.halfblocks and not src.has_color
    w, h = src.width, src.height
    src.resize(-20)                           # -
    assert src.width == w - 20 and src.height < h
    assert len(src.frame(src.count - 1)[0].split('\n')[0]) <= src.width
    src.toggle_smooth()                       # S
    assert not src.smooth
    src.close()


def test_player_live_key_routing(tiny_video):
    src = ascii_player.LiveVideoSource(tiny_video, width=40)
    player = ascii_player.ASCIIVideoPlayer(tiny_video, source=src,
                                           audio_override=None)
    assert player.live_source is src
    assert player._live_key('x') is False          # unknown key: not handled
    assert player._live_key('d') is True           # dither cycles
    assert src.dither == 'bayer'
    assert player._color_enabled is False
    player._live_key('c')
    assert src.has_color and player._color_enabled
    src.close()


def test_save_live_matches_screen(tmp_path):
    """W saves the whole clip with the exact live settings (color -> v2)."""
    import ascii_common
    import ascii_converter
    img = np.random.default_rng(7).integers(0, 256, (80, 160, 3), dtype=np.uint8)
    p = str(tmp_path / '映像.png')
    assert ascii_common.imwrite_unicode(p, img)
    src = ascii_player.LiveVideoSource(p, width=32, color=True, dither='bayer')
    player = ascii_player.ASCIIVideoPlayer(p, source=src)
    player._last_shown_frame = 0
    player._save_live()
    out = ascii_converter.get_default_output_filename(p, src.char_set_name)
    assert os.path.exists(out)
    saved = ascii_common.load_ascii(out)
    assert saved.format == 2 and saved.has_color
    assert saved.metadata['width'] == 32
    src.close()


def _fake_msvcrt(monkeypatch, codes):
    """Pretend these key codes are in the Windows keyboard buffer."""
    it = iter(codes)

    class FakeM:
        @staticmethod
        def kbhit():
            return True

        @staticmethod
        def getwch():
            return next(it)

    monkeypatch.setattr(ascii_player, 'msvcrt', FakeM)

    class FakeSelect:
        @staticmethod
        def select(*a, **k):
            raise OSError        # force the msvcrt branch

    monkeypatch.setattr(ascii_player, 'select', FakeSelect)


def test_extended_key_decoding(monkeypatch):
    """Windows arrow/PgUp/F1 codes map to player action tokens."""
    _fake_msvcrt(monkeypatch, ['\xe0', 'M'])
    p = ascii_player.ASCIIVideoPlayer('x')
    assert p.check_for_keypress() == 'seek_right'       # -> arrow
    _fake_msvcrt(monkeypatch, ['\xe0', 'K'])
    assert p.check_for_keypress() == 'seek_left'        # <- arrow
    _fake_msvcrt(monkeypatch, ['\xe0', 'I'])
    assert p.check_for_keypress() == 'pgup'
    _fake_msvcrt(monkeypatch, ['\xe0', 'Q'])
    assert p.check_for_keypress() == 'pgdn'
    _fake_msvcrt(monkeypatch, ['\x00', ';'])
    assert p.check_for_keypress() == 'f1'


def test_help_toggle(tiny_video):
    player = ascii_player.ASCIIVideoPlayer('x')
    player.source = type('S', (), {'height': 5})()
    player._toggle_help()
    assert player._help_on
    player._toggle_help()
    assert not player._help_on


def test_pause_seek_resume_keeps_tempo():
    """Clock must stay anchored to the displayed frame across pause,
    paused-seek and resume: no slow-motion then fast-forward afterwards."""
    import time as _t
    pl = ascii_player.ASCIIVideoPlayer('x')
    pl.fps = 30.0
    pl.start_playback_time = _t.time() - 60 / 30.0
    pl._last_shown_frame = 60

    def elapsed_frames():
        e = (_t.time() - pl.start_playback_time) - pl.total_pause_time
        return e * pl.fps

    assert abs(elapsed_frames() - 60) < 1.5
    pl.toggle_pause()                      # pause
    _t.sleep(0.25)
    # <-/-> while paused moves the picture
    pl._anchor(150)
    pl._last_shown_frame = 150
    assert abs(elapsed_frames() - 150) < 1.5
    pl.toggle_pause()                      # resume
    assert abs(elapsed_frames() - 150) < 1.5   # stays at the new position
    _t.sleep(0.2)
    assert abs(elapsed_frames() - 156) < 3.0   # advances at true 30fps
    # a plain seek after a pause must not inherit the pause offset either
    pl._anchor(300)
    assert abs(elapsed_frames() - 300) < 1.5


def test_repeat_reanchors_clock():
    pl = ascii_player.ASCIIVideoPlayer('x')
    pl.fps = 25.0
    pl.total_pause_time = 7.0
    pl.total_pause_time = 0
    pl._anchor(0)
    e = (time.time() - pl.start_playback_time) - pl.total_pause_time
    assert abs(e * pl.fps) < 1.0


def test_grab_frame_live(tmp_path):
    """G saves the current live frame as a playable one-frame .ascii;
    P additionally renders a .png."""
    import ascii_common
    img = np.random.default_rng(11).integers(0, 256, (80, 160, 3), dtype=np.uint8)
    p = str(tmp_path / '映像.png')
    assert ascii_common.imwrite_unicode(p, img)
    src = ascii_player.LiveVideoSource(p, width=32, color=True)
    pl = ascii_player.ASCIIVideoPlayer(p, source=src)
    pl._last_shown_frame = 0
    pl._export_key('g')
    fa = str(tmp_path / '映像_frame.ascii')
    assert os.path.exists(fa)
    saved = ascii_common.load_ascii(fa)
    assert saved.format == 2 and saved.has_color
    assert saved.count == 1 and saved.metadata['width'] == 32
    pl._export_key('p')
    assert os.path.exists(str(tmp_path / '映像_frame.png'))
    pl._export_key('r')
    txt = str(tmp_path / '映像_frame.txt')
    assert os.path.exists(txt)
    with open(txt, encoding='utf-8') as fh:
        rows = fh.read().splitlines()
    assert len(rows) == src.height and all(len(r) <= src.width for r in rows)
    src.close()


def test_grab_frame_plain_v1(tiny_video):
    """G on a black-and-white source must not crash (v1 frames are text)."""
    import ascii_common
    src = ascii_player.LiveVideoSource(tiny_video, width=32)
    src.frame(1)
    pl = ascii_player.ASCIIVideoPlayer(tiny_video, source=src)
    pl._last_shown_frame = 1
    pl._export_key('g')
    fa = os.path.splitext(tiny_video)[0] + '_frame.ascii'
    assert os.path.exists(fa)
    saved = ascii_common.load_ascii(fa)
    assert saved.format == 1 and saved.count == 1
    text, _ = saved.frame(0)
    assert text.strip()
    src.close()


def test_quit_while_paused(tiny_video):
    """Q/Esc must stop the player from the paused state too."""
    src = ascii_player.LiveVideoSource(tiny_video, width=40)
    pl = ascii_player.ASCIIVideoPlayer(tiny_video, source=src)
    keys = iter([' ', 'q'])                    # pause, then Q
    pl.check_for_keypress = lambda: next(keys, None)
    pl.play()                                  # would hang without the fix
    assert pl.quit_all


def test_export_v_file_mode(tmp_path, monkeypatch):
    """V over a plain .ascii renders it to mp4 through the recorder."""
    import ascii_common
    import ascii_converter
    ip = str(tmp_path / 'src.png')
    assert ascii_common.imwrite_unicode(
        ip, np.random.default_rng(5).integers(0, 256, (60, 120, 3), dtype=np.uint8))
    a = str(tmp_path / 'src.ascii')
    ascii_converter.video_to_ascii(ip, output_path=a, ascii_width=32,
                                   extract_audio_flag=False, color=True)
    import ascii_recorder

    class FakeRecorder:
        def __init__(self, src, out, **kw):
            self.out = out

        def record(self):
            open(self.out, 'wb').write(b'\x00')     # pretend
            return True

    monkeypatch.setattr(ascii_recorder, 'ASCIIVideoRecorder', FakeRecorder)
    pl = ascii_player.ASCIIVideoPlayer(a)
    pl.source = ascii_common.load_ascii(a)
    pl.adopt_source()
    pl._last_shown_frame = 0
    assert pl._export_key('v')
    assert os.path.exists(str(tmp_path / 'src_video.mp4'))
    # G works in file mode too: grabbed frame is a valid .ascii
    pl._export_key('g')
    g = ascii_common.load_ascii(str(tmp_path / 'src_frame.ascii'))
    assert g.has_color and g.count == 1


def _make_folder(tmp_path, names):
    import ascii_common
    import ascii_converter
    folder = tmp_path / 'pl'
    folder.mkdir()
    for n in names:
        p = str(folder / (n + '.ascii'))
        img = np.full((40, 80, 3), 60, np.uint8)
        ip = str(tmp_path / (n + '.png'))
        assert ascii_common.imwrite_unicode(ip, img)
        ascii_converter.video_to_ascii(ip, output_path=p, ascii_width=20,
                                       extract_audio_flag=False)
    return folder


def test_playlist_folder_cycles(monkeypatch, tmp_path):
    """Folder input loops the file list 1=>2=>3=>1... ; --no-repeat: once."""
    folder = _make_folder(tmp_path, ['a', 'b', 'c'])
    played = []

    def fake_play(self):
        played.append(os.path.basename(self.file_path))
        self.quit_all = len(played) >= 6       # stop after two full rounds

    monkeypatch.setattr(ascii_player.ASCIIVideoPlayer, 'play', fake_play)
    monkeypatch.setattr('sys.argv', ['prog', str(folder)])
    ascii_player.main()
    assert played == ['a.ascii', 'b.ascii', 'c.ascii',
                      'a.ascii', 'b.ascii', 'c.ascii']

    played.clear()

    def fake_play_once(self):
        played.append(os.path.basename(self.file_path))

    monkeypatch.setattr(ascii_player.ASCIIVideoPlayer, 'play', fake_play_once)
    monkeypatch.setattr('sys.argv', ['prog', str(folder), '--no-repeat'])
    ascii_player.main()
    assert played == ['a.ascii', 'b.ascii', 'c.ascii']


def test_playlist_pgdn_skips(monkeypatch, tmp_path):
    """PgDn jumps to the next file, PgUp back — player.skip drives main()."""
    folder = _make_folder(tmp_path, ['a', 'b', 'c'])
    played = []

    def fake_play(self):
        played.append(os.path.basename(self.file_path))
        if len(played) == 1:
            self.skip = 2            # double PgDn on file a -> skip to c
        elif len(played) == 2:
            self.skip = -1           # PgUp on file c -> back to b
        self.quit_all = len(played) >= 3

    monkeypatch.setattr(ascii_player.ASCIIVideoPlayer, 'play', fake_play)
    monkeypatch.setattr('sys.argv', ['prog', str(folder), '--no-repeat'])
    ascii_player.main()
    assert played == ['a.ascii', 'c.ascii', 'b.ascii']


def test_playlist_image_folder(monkeypatch, tmp_path):
    """A folder of .png files plays as a live ASCII slideshow playlist."""
    import ascii_common
    for n in ('x.png', 'y.png'):
        assert ascii_common.imwrite_unicode(
            str(tmp_path / n),
            np.random.default_rng(2).integers(0, 256, (40, 80, 3), dtype=np.uint8))
    played = []

    def fake_play(self):
        played.append(os.path.basename(self.file_path))
        assert self.live_source is not None        # live-mode item
        self.quit_all = len(played) >= 2

    monkeypatch.setattr(ascii_player.ASCIIVideoPlayer, 'play', fake_play)
    monkeypatch.setattr('sys.argv', ['prog', str(tmp_path)])
    ascii_player.main()
    assert played == ['x.png', 'y.png']
