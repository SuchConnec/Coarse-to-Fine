"""Shared input-only comparator, factored from geometry_validation_v03/validate.py.

Raw hashes and LF-normalized hashes are reported independently of numerical
equivalence. Non-numeric tokens and integer tokens must match exactly.
"""
from pathlib import Path
import hashlib
import re
import numpy as np


def compare_inputs(source, rebuilt, atol=1e-12, rtol=1e-10):
    a, b = Path(source).read_bytes(), Path(rebuilt).read_bytes()
    lf_a, lf_b = a.replace(b'\r\n', b'\n'), b.replace(b'\r\n', b'\n')
    ta, tb = lf_a.decode('ascii').split(), lf_b.decode('ascii').split()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    result = dict(source_sha256=digest(a), rebuilt_sha256=digest(b),
        byte_equal=a == b, lf_equal=lf_a == lf_b,
        source_lf_sha256=digest(lf_a), rebuilt_lf_sha256=digest(lf_b),
        source_bytes=len(a), rebuilt_bytes=len(b), atol=atol, rtol=rtol,
        token_count_equal=len(ta) == len(tb), literal_tokens_equal=True,
        integer_tokens_equal=True, passed=False)
    av, bv = [], []
    for x, y in zip(ta, tb):
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            result['literal_tokens_equal'] &= x == y
        else:
            if re.fullmatch(r'[+-]?\d+', x) and re.fullmatch(r'[+-]?\d+', y):
                result['integer_tokens_equal'] &= int(x) == int(y)
            av.append(fx); bv.append(fy)
    av, bv = np.asarray(av), np.asarray(bv)
    finite = bool(np.isfinite(av).all() and np.isfinite(bv).all())
    result['numeric_tokens'] = len(av)
    result['finite'] = finite
    result['max_abs_difference'] = (float(np.max(np.abs(av-bv))) if len(av) else 0.) if finite else None
    result['numerically_equal'] = bool(finite and np.allclose(av, bv, atol=atol, rtol=rtol))
    result['passed'] = all(result[k] for k in ('token_count_equal', 'literal_tokens_equal',
                                            'integer_tokens_equal', 'numerically_equal'))
    return result
