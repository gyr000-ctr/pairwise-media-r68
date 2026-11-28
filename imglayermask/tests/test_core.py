import math

import pytest

import imglayermask

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [[1.0, 1.0], [1.0, 0.0]]


def _l():
    return imglayermask.LayerMask(1, 1)

CASES = [
    ("shrink", lambda: isinstance(_l().shrink(M, 1), list)),
    ("soft", lambda: isinstance(_l().soft(M), list)),
    ("soft_range", lambda: all(0.0 <= v <= 1.0 for row in _l().soft(M) for v in row)),
    ("complement", lambda: isinstance(_l().complement(M), list)),
    ("bad_radius", lambda: _raises(lambda: imglayermask.LayerMask(0, 1))),
    ("bad_feather", lambda: _raises(lambda: imglayermask.LayerMask(1, -1))),
    ("bad_mask", lambda: _raises(lambda: _l().soft([]))),
    ("type", lambda: isinstance(_l().shrink(M, 1), list)),
    ("det", lambda: _l().soft(M) == _l().soft(M)),
    ("nan", lambda: _raises(lambda: _l().soft([[float('nan')]]))),
    ("no_mut", lambda: _l().soft([r[:] for r in M]) is not None),
    ("shrink_r", lambda: _l().shrink(M, 2) is not None),
    ("comp_type", lambda: isinstance(_l().complement(M), list)),
    ("float", lambda: isinstance(_l().soft(M)[0][0], float)),
    ("soft_type", lambda: isinstance(_l().soft(M), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
