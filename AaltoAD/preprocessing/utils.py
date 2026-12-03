"""
Functionality shared between multiple dataset preprocessing modules 
"""

import numpy as np
from AaltoAD.constants import DEFAULT_OUTPUT_FOLDER


def normalize(a, min_a=None, max_a=None, eps=1e-4, shared=False):
    """Min-max scale an array: (a - min_a) / (max_a - min_a + eps).

    Values from the data the minimum and maximum were taken from fall in
    about [0, 1]; other data scaled with the same min_a and max_a can fall
    outside it.

    Args:
            a (np.ndarray): Input array of any shape.
            min_a (float or np.ndarray): Minimum to scale with. If None, the
                    NaN-ignoring minimum of `a`, per column for 2-D or higher input.
            max_a (float or np.ndarray): Maximum to scale with. If None, the
                    NaN-ignoring maximum of `a`, per column for 2-D or higher input.
            eps (float): Small value to avoid division by zero.
            shared (bool): Take a single minimum and maximum over the whole
                    array instead of one per column.

    Returns:
            tuple: The scaled array (same shape as `a`), min_a and max_a.
    """

    axis = None if shared or np.ndim(a) < 2 else 0
    if min_a is None:
        min_a = np.nanmin(a, axis=axis)
    if max_a is None:
        max_a = np.nanmax(a, axis=axis)
    a = (a - min_a) / (max_a - min_a + eps)
    return a, min_a, max_a



