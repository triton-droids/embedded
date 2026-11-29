import numpy as np
import pytest

from humanoid_localization.field_model import (GOALPOST, L_CROSS, PENALTY_MARK, T_CROSS, X_CROSS,
                                               FieldDimensions, load_field)


@pytest.mark.parametrize('name, half_length', [('kidsize', 4.5), ('adultsize', 7.0)])
def test_landmark_counts_and_symmetry(name, half_length):
    f = load_field(name)
    counts = {c: len(v) for c, v in f.landmarks.items()}
    assert counts == {GOALPOST: 4, L_CROSS: 12, T_CROSS: 10, X_CROSS: 2, PENALTY_MARK: 2}
    assert f.half_length == half_length
    for pts in f.landmarks.values():  # Point symmetric about the centre mark.
        mirrored = {tuple(np.round(-p, 6)) for p in pts}
        assert mirrored == {tuple(np.round(p, 6)) for p in pts}


def test_landmarks_lie_on_lines():
    f = load_field('kidsize')
    for cls in (L_CROSS, T_CROSS, X_CROSS):
        assert np.all(f.line_distance(f.landmarks[cls]) < 1e-9)
    assert f.line_distance(np.array([[0.0, 0.0]]))[0] == pytest.approx(0.0)       # halfway line
    assert f.line_distance(np.array([[1.0, 0.4]]))[0] == pytest.approx(0.3270, abs=1e-3)  # circle: |1.077 - 0.75|


def test_grid_matches_exact_distance():
    f = load_field('kidsize')
    pts = np.random.default_rng(1).uniform([-5, -3.5], [5, 3.5], (500, 2))
    assert np.max(np.abs(f.line_distance_lookup(pts) - f.line_distance(pts))) < 0.04


def test_unknown_dimension_rejected():
    with pytest.raises(ValueError):
        FieldDimensions.from_dict({'length': 9.0, 'lenght': 9.0})
