"""Exact comparisons for scientific product arrays."""


def bitwise_equal(left, right):
    """Compare dtype, shape and C-order element bits, including signed zeros and NaN payloads."""
    import numpy as np
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left_bytes = np.ascontiguousarray(left).view(np.uint8)
    right_bytes = np.ascontiguousarray(right).view(np.uint8)
    return np.array_equal(left_bytes, right_bytes)
