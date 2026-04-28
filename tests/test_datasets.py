from __future__ import annotations

import numpy as np

from lptest.datasets import angles_degrees_from_circular_dataset, circular_uniforms_from_degrees


def test_angles_from_dataframe_prefers_arrival_column() -> None:
    import pandas as pd

    df = pd.DataFrame({"id": [1, 2, 3], "arrival": [350.0, 10.0, 45.0]})
    angles = angles_degrees_from_circular_dataset(df)
    np.testing.assert_allclose(angles, [350.0, 10.0, 45.0])


def test_circular_uniforms_from_degrees_wraps_modulo_360() -> None:
    u = circular_uniforms_from_degrees(np.array([-90.0, 0.0, 360.0, 450.0]))
    np.testing.assert_allclose(u, [0.75, 0.0, 0.0, 0.25])
