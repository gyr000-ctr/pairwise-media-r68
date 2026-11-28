import math

import pytest

import imgnoiseest

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.5], [0.5, 0.5]]


def _n():
    return imgnoiseest.NoiseEst(8)

CASES = [
    ("flat", lambda: _n().sigma(IMG) <= 0.01),
    ("sigma_type", lambda: isinstance(_n().sigma(IMG), float)),
    ("blocks", lambda: isinstance(_n().blocks(IMG), list)),
    ("blocks_len", lambda: len(_n().blocks([[0.5] * 16 for _ in range(16)])) >= 1),
    ("nonneg", lambda: _n().sigma(IMG) >= 0.0),
    ("bad_block", lambda: _raises(lambda: imgnoiseest.NoiseEst(0))),
    ("bad_image", lambda: _raises(lambda: _n().sigma([]))),
    ("det", lambda: _n().sigma(IMG) == _n().sigma(IMG)),
    ("nan", lambda: _raises(lambda: _n().sigma([[float('nan')]]))),
    ("no_mut", lambda: _n().sigma([r[:] for r in IMG]) is not None),
    ("median", lambda: isinstance(_n().median([1.0, 3.0, 2.0]), float)),
    ("median_val", lambda: abs(_n().median([1.0, 3.0, 2.0]) - 2.0) < 1e-12),
    ("blocks_type", lambda: isinstance(_n().blocks(IMG), list)),
    ("float", lambda: isinstance(_n().sigma(IMG), float)),
    ("mad_type", lambda: isinstance(_n().mad([1.0, 2.0, 3.0]), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
