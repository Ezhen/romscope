import numpy as np

from romscope.plot.mud_content import (
    classify_bed_type,
    BED_TYPE_NONCOHESIVE,
    BED_TYPE_TRANSITIONAL,
    BED_TYPE_COHESIVE,
    MUD_NONCOHESIVE_MAX_PCT,
    MUD_COHESIVE_MIN_PCT,
)


def test_classify_bed_type_boundaries():
    vals = np.array([0, 5, 9.9, 10.0, 20.0, 29.9, 30.0, 30.1, 100.0])
    expected = np.array([
        BED_TYPE_NONCOHESIVE, BED_TYPE_NONCOHESIVE, BED_TYPE_NONCOHESIVE,
        BED_TYPE_TRANSITIONAL, BED_TYPE_TRANSITIONAL, BED_TYPE_TRANSITIONAL,
        BED_TYPE_COHESIVE, BED_TYPE_COHESIVE, BED_TYPE_COHESIVE,
    ])
    result = classify_bed_type(vals)
    np.testing.assert_array_equal(result, expected)


def test_classify_bed_type_exact_30_is_cohesive():
    """Regression test for the original script's boundary bug: the
    sequential overwrite (av[av<10]=0.5; av[av>30]=2.5; av[av>2.5]=1.5)
    put exactly 30.0% in the 'transitional' bin instead of 'cohesive',
    because step 2 used strict '>' and step 3's '>2.5' then swept the
    untouched 30.0 value into transitional.
    """
    result = classify_bed_type(np.array([MUD_COHESIVE_MIN_PCT]))
    assert result[0] == BED_TYPE_COHESIVE


def test_classify_bed_type_nan_passthrough():
    result = classify_bed_type(np.array([5.0, np.nan, 50.0]))
    assert np.isnan(result[1])
    assert result[0] == BED_TYPE_NONCOHESIVE
    assert result[2] == BED_TYPE_COHESIVE
