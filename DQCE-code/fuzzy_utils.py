def fuzzy_add(z, t):
    """
    Adding two triangular fuzzy numbers.
    z, t: [l, m, u] format fuzzy numbers
    Returns: [l1+l2, m1+m2, u1+u2]
    """
    return (z[0] + t[0], z[1] + t[1], z[2] + t[2])

def fuzzy_rank(fuzzy1, fuzzy2):
    """
    Compare two triangular fuzzy numbers, return 1 if fuzzy1 > fuzzy2, 0 otherwise.
    fuzzy1, fuzzy2: [l, m, u] format fuzzy numbers
    Uses possibility degree method consistent with pareto function.
    """
    l1, m1, u1 = fuzzy1
    l2, m2, u2 = fuzzy2
    denominator = max(u1 - l1, u2 - l2, m1 - m2) if max(u1 - l1, u2 - l2, m1 - m2) > 0 else 1e-10
    p_degree = max(1 - max((m2 - m1) / denominator, 0), 0)
    return 1 if p_degree > 0.5 else 0

def fuzzy_max(z, t):
    """
    Return the maximum of two triangular fuzzy numbers based on fuzzy rank.
    z, t: [l, m, u] format fuzzy numbers
    """
    if fuzzy_rank(z, t) == 1:
        return z
    elif fuzzy_rank(z, t) == 0 and fuzzy_rank(t, z) == 0:
        return z if z[1] > t[1] else t
    return t

def fuzzy_subtract(z, t):
    """
    Subtract two triangular fuzzy numbers.
    z, t: [l, m, u] format fuzzy numbers
    Returns: [l1-l2, m1-m2, u1-u2]
    """
    return (z[0] - t[2], z[1] - t[1], z[2] - t[0])