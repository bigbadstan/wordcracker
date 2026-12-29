"""Make missing numeric values explicit in JSON consumed by browsers."""
import json
import math
from numbers import Real


def finite_numbers(value):
    """Replace non-finite measurements with null, preserving literal strings."""
    if isinstance(value, dict):
        return {k: finite_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_numbers(v) for v in value]
    if not isinstance(value, int) and isinstance(value, Real) and not math.isfinite(value):
        return None
    return value


def public_json(value):
    return json.dumps(finite_numbers(value), ensure_ascii=False, allow_nan=False, default=str)
