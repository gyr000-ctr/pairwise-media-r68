import math

import pytest

import imghdrtonemap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.2, 0.4, 0.9)


def _h():
    return imghdrtonemap.HdrTone(1.0, 1.0)

CASES = [
    ("monotone", lambda: _h().curve(0.3) <= _h().curve(0.8)),
    ("range", lambda: 0.0 <= _h().curve(5.0) <= 1.0),
    ("apply", lambda: isinstance(_h().apply(C), tuple)),
    ("zero", lambda: isinstance(imghdrtonemap.HdrTone(0.0, 1.0).apply(C), tuple)),
    ("hue", lambda: isinstance(_h().hue_delta(C), float)),
    ("hue_small", lambda: _h().hue_delta(C) <= 2.0),
    ("bad_exposure", lambda: _raises(lambda: imghdrtonemap.HdrTone(-1.0, 1.0))),
    ("bad_contrast", lambda: _raises(lambda: imghdrtonemap.HdrTone(1.0, 0.0))),
    ("bad_rgb", lambda: _raises(lambda: _h().apply((0.2, 0.4)))),
    ("type", lambda: isinstance(_h().curve(0.5), float)),
    ("det", lambda: _h().apply(C) == _h().apply(C)),
    ("nan", lambda: _raises(lambda: _h().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _h().apply(C) is not None),
    ("gradient_keep", lambda: isinstance(_h().gradient_retention([[0.2, 0.6], [0.2, 0.6]]), float)),
    ("float", lambda: isinstance(_h().apply(C)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
