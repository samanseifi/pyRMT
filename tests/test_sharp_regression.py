"""The sharp-interface drivers reproduce their recorded results (see tests/sharp_regression_cases.py)."""
import json
import numpy as np
import pytest
import sharp_regression_cases as R

REF = json.load(open(R.DATA))


@pytest.mark.parametrize("name", sorted(R.CASES))
def test_sharp_case_unchanged(name):
    got = np.array(R.CASES[name]())
    ref = np.array(REF[name])
    assert got.shape == ref.shape
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-14), (name, got - ref)
