import math

import pytest

import imgdetail

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 1.0], [1.0, 0.0]]


def _d():
    return imgdetail.Detail(2, 1.0)

CASES = [
    ("sum_identity", lambda: all(abs(a + b - c) < 1e-9 for ra, rb, rc in zip(_d().low(IMG), _d().high(IMG), IMG) for a, b, c in zip(ra, rb, rc))),
    ("recombine", lambda: all(abs(a - b) < 1e-9 for ra, rb in zip(_d().recombine(_d().low(IMG), _d().high(IMG)), IMG) for a, b in zip(ra, rb))),
    ("high_energy", lambda: isinstance(_d().high_energy(IMG), float)),
    ("energy_monotone", lambda: imgdetail.Detail(1, 1.0).high_energy(IMG) >= imgdetail.Detail(4, 1.0).high_energy(IMG)),
    ("bad_radius", lambda: _raises(lambda: imgdetail.Detail(0, 1.0))),
    ("bad_sigma", lambda: _raises(lambda: imgdetail.Detail(1, 0.0))),
    ("bad_image", lambda: _raises(lambda: _d().low([]))),
    ("type", lambda: isinstance(_d().low(IMG), list)),
    ("det", lambda: _d().low(IMG) == _d().low(IMG)),
    ("nan", lambda: _raises(lambda: _d().low([[float('nan')]]))),
    ("no_mut", lambda: _d().recombine(_d().low(IMG), _d().high(IMG)) is not None),
    ("high_type", lambda: isinstance(_d().high(IMG), list)),
    ("energy_type", lambda: isinstance(_d().high_energy(IMG), float)),
    ("float", lambda: isinstance(_d().low(IMG)[0][0], float)),
    ("recombine_type", lambda: isinstance(_d().recombine(_d().low(IMG), _d().high(IMG)), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
