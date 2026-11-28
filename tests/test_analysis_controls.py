import numpy as np

from clipfam.analysis import controls


def test_norm_and_unit_centroid_keep_vector_roles_distinct():
    raw = np.array([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]])
    np.testing.assert_allclose(controls.embedding_norm(raw), [3, 4, 0])
    np.testing.assert_allclose(
        controls.centroid_proximity(raw), [2**-0.5, 2**-0.5, 0]
    )
    np.testing.assert_array_equal(
        controls.centroid_proximity(np.eye(2) - np.eye(2)[::-1]), [0, 0]
    )
