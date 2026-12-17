"""Rainflow equivalent moment range on a finite, signed time history."""
import numpy as np


def cycles(signal):
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite time series")
    x = x[np.r_[True, np.diff(x) != 0]]
    if len(x) < 2:
        return
    slopes = np.sign(np.diff(x))
    stack = []
    for point in x[np.r_[True, slopes[:-1] != slopes[1:], True]]:
        stack.append(float(point))
        while len(stack) >= 3:
            previous = abs(stack[-2] - stack[-3])
            if abs(stack[-1] - stack[-2]) < previous:
                break
            if len(stack) == 3:
                yield previous, 0.5
                del stack[0]
            else:
                yield previous, 1.0
                del stack[-3:-1]
    for a, b in zip(stack, stack[1:]):
        yield abs(a-b), 0.5


def equivalent_range(signal, duration, exponent, frequency):
    if min(duration, exponent, frequency) <= 0:
        raise ValueError("Duration, exponent and reference frequency must be positive")
    damage_sum = sum(n * value**exponent for value, n in cycles(signal))
    return (damage_sum / (frequency * duration)) ** (1 / exponent)


def model_checks():
    # MathWorks rainflow example, https://www.mathworks.com/help/signal/ref/rainflow.html
    expected = [(3,.5), (4,.5), (4,1), (8,.5), (9,.5), (8,.5), (6,.5)]
    if list(cycles([-2,1,-3,5,-1,3,-4,4,-2])) != expected:
        raise ValueError("Rainflow reference mismatch")
    if equivalent_range([2,-2,-2,2,-2,2], 2, 4, 1) != 4:
        raise ValueError("Repeated cycle check failed")
    return [{"name":"Cycle counts and normalization", "passed":True,
             "detail":"Matched the MathWorks reversal example and a constant-range signal with a plateau."}]
