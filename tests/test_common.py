"""Tests for the shared format module ascii_common."""
import json
import os
import zipfile

import pytest

import ascii_common


def test_encode_parse_header_roundtrip():
    meta = {'fps': 24.0, 'width': 10, 'height': 5, 'total_frames': 2,
            'char_set': 'blocks'}
    text = ascii_common.encode_header(meta) + '##\n##\n==\n..\n..\n=='
    parsed, body = ascii_common.parse_header(text)
    assert parsed == meta
    assert body == '##\n##\n==\n..\n..\n=='


def test_parse_header_invalid():
    with pytest.raises(ValueError):
        ascii_common.parse_header('no json here')
    with pytest.raises(ValueError):
        ascii_common.parse_header('{"a": 1}')  # no body


def test_split_frames_basic():
    body = 'AB\nCD\n==\nEF\nGH\n==\n'
    frames = ascii_common.split_frames(body, 2, 2)
    assert frames == ['AB\nCD', 'EF\nGH']


def test_split_frames_equals_in_content():
    """A content line of '=' must not break parsing when it is mid-frame."""
    # width 4, height 3: frame content contains '====' line inside
    body = '====\nAB==\n====\n====\n'
    frames = ascii_common.split_frames(body, 4, 3)
    assert frames == ['====\nAB==\n====']


def test_split_frames_padding_and_truncation():
    body = 'AB\nCD\n==\nEF\nGH\n==\n'
    frames = ascii_common.split_frames(body, 2, 2, expected_count=4)
    assert len(frames) == 4
    assert frames[0] == 'AB\nCD'
    assert frames[3] == '\n'  # blank frame of 2 lines
    frames = ascii_common.split_frames(body, 2, 2, expected_count=1)
    assert len(frames) == 1


def test_read_ascii_payload_zip_and_plain(tmp_path):
    payload = '{"x": 1}\nAA\n==\n'
    zpath = tmp_path / 'z.ascii'
    with zipfile.ZipFile(zpath, 'w') as z:
        z.writestr('video.ascii', payload.replace('\n', '\r\n'))  # legacy CRLF
    text, is_zip = ascii_common.read_ascii_payload(str(zpath))
    assert is_zip
    assert text == payload  # CRLF normalized
    ppath = tmp_path / 'p.ascii'
    ppath.write_text(payload, encoding='utf-8')
    text, is_zip = ascii_common.read_ascii_payload(str(ppath))
    assert text == payload
    assert not is_zip


def test_write_container_plain_and_zip(tmp_path):
    src = tmp_path / 'body.ascii'
    src.write_text('{"a":1}\nBB\n==\n', encoding='utf-8')
    out_zip = tmp_path / 'out.ascii'
    assert ascii_common.write_container(str(src), str(out_zip), compress=True)
    with zipfile.ZipFile(out_zip) as z:
        assert 'video.ascii' in z.namelist()
    out_plain = tmp_path / 'out2.ascii'
    assert ascii_common.write_container(str(src), str(out_plain), compress=False)
    assert out_plain.read_text(encoding='utf-8') == '{"a":1}\nBB\n==\n'


def test_write_container_with_audio(tmp_path):
    src = tmp_path / 'b.ascii'
    src.write_text('m\n', encoding='utf-8')
    aud = tmp_path / 'a.aac'
    aud.write_bytes(b'\xff\xf1' + b'\x00' * 100)
    out = tmp_path / 'o.ascii'
    assert ascii_common.write_container(str(src), str(out), str(aud), compress=True)
    with zipfile.ZipFile(out) as z:
        assert set(z.namelist()) == {'video.ascii', 'audio.aac'}


def test_extract_container_plain_file(tmp_path):
    plain = tmp_path / 'p.ascii'
    plain.write_text('{"total_frames": 1}\nAA\n==\n', encoding='utf-8')
    td = tmp_path / 'td'
    td.mkdir()
    ascii_file, audio = ascii_common.extract_container(str(plain), str(td))
    assert ascii_file == str(plain)
    assert audio is None
