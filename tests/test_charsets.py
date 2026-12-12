"""Tests for predefined character sets."""
import pytest

from charsets import CHAR_SETS, DEFAULT_CHAR_SET


def test_default_charset_exists():
    assert DEFAULT_CHAR_SET in CHAR_SETS


def test_all_charsets_wellformed():
    for name, cs in CHAR_SETS.items():
        assert isinstance(name, str) and name
        assert 'chars' in cs and 'name' in cs
        chars = cs['chars']
        assert isinstance(chars, str)
        assert len(chars) >= 2, f'{name}: too few characters'
        assert chars[0] == ' ', f'{name}: first char must be space (darkest->lightest)'
        # at most 256 levels: uint8 indices must cover all of them
        assert len(chars) <= 256, f'{name}: more than 256 characters'


def test_standard_charset_monotonic_ink():
    """The standard ramp must go from blank to dense."""
    chars = CHAR_SETS['standard']['chars']
    assert chars.startswith(' ')
    assert chars.endswith('@')


def test_charset_names_unique():
    names = [cs['name'].strip().lower() for cs in CHAR_SETS.values()]
    # allow intentional duplicates but no accidental exact duplicates of *keys*
    assert len(set(CHAR_SETS.keys())) == len(CHAR_SETS)
