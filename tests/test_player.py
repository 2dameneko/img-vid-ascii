"""Unit tests for ascii_player helpers (no terminal playback here)."""
import pytest

from ascii_player import ASCIIVideoPlayer


def make_player():
    return ASCIIVideoPlayer('dummy.ascii')


def test_get_current_frame_vfr():
    p = make_player()
    p.frame_timestamps = [0.0, 0.1, 0.2, 0.5, 1.0]
    assert p.get_current_frame_vfr(-0.5) == 0
    assert p.get_current_frame_vfr(0.0) == 0
    assert p.get_current_frame_vfr(0.05) == 0
    assert p.get_current_frame_vfr(0.1) == 1
    assert p.get_current_frame_vfr(0.35) == 2
    assert p.get_current_frame_vfr(0.5) == 3
    assert p.get_current_frame_vfr(99.0) == len(p.frame_timestamps) - 1


def test_get_current_frame_vfr_empty():
    p = make_player()
    p.frame_timestamps = []
    assert p.get_current_frame_vfr(5.0) == 0


def test_default_state():
    p = make_player()
    assert p.fps == 30.0
    assert not p.paused
    assert not p.is_variable_fps
