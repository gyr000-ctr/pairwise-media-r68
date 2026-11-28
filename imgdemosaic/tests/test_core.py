import math

import pytest

import imgdemosaic

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

RGB = [[(0.5, 0.5, 0.5)] * 4 for _ in range(4)]


def _d():
    return imgdemosaic.Demosaic("rggb")

CASES = [
    ("mosaic", lambda: len(_d().mosaic(RGB)) == 4),
    ("demosaic", lambda: len(_d().demosaic(_d().mosaic(RGB))) == 4),
    ("constant", lambda: all(abs(a - 0.5) < 1e-9 for row in _d().demosaic(_d().mosaic(RGB)) for p in row for a in p)),
    ("pattern", lambda: _d().pattern() == 'rggb'),
    ("bad_pattern", lambda: _raises(lambda: imgdemosaic.Demosaic('bogus'))),
    ("bad_rgb", lambda: _raises(lambda: _d().mosaic([]))),
    ("bad_bayer", lambda: _raises(lambda: _d().demosaic([]))),
    ("type", lambda: isinstance(_d().mosaic(RGB), list)),
    ("det", lambda: _d().demosaic(_d().mosaic(RGB)) == _d().demosaic(_d().mosaic(RGB))),
    ("nan", lambda: _raises(lambda: _d().mosaic([[(float('nan'), 0.0, 0.0)]]))),
    ("no_mut", lambda: _d().mosaic([list(r) for r in RGB]) is not None),
    ("channels", lambda: len(_d().demosaic(_d().mosaic(RGB))[0][0]) == 3),
    ("diff_const", lambda: isinstance(_d().chroma_variance(_d().demosaic(_d().mosaic(RGB))), float)),
    ("float", lambda: isinstance(_d().mosaic(RGB)[0][0], float)),
    ("bg", lambda: isinstance(imgdemosaic.Demosaic('bggr').mosaic(RGB), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
