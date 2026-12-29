"""Check the integral fixed-alphabet construction with exact words.

The word sums are evaluated by ordinary matrix multiplication.
The test computes the full matrix at each vertex in both directions.
"""
from functools import lru_cache


def ceiling_log(x, q):
    k, v = 0, 1
    while v < x:
        k, v = k + 1, q * v
    return k


def path(k):
    """Diagonal entries and adjacent upper/lower entries of the path."""
    if k == 1:
        return [0], [], []
    d, u, v = path(k // 2)
    if k % 2:
        return (d + [0] + d[::-1], u + [1, 1] + v[::-1],
                v + [1, -1] + u[::-1])
    return (d[:-1] + [d[-1] + 1, d[-1] - 1] + d[:-1][::-1],
            u + [1] + v[::-1], v + [-1] + u[::-1])


def test_path(k):
    d, u, v = path(k)
    assert len(d) == k and len(u) == len(v) == k - 1
    assert all(abs(x) == 1 for x in u+v)
    # Leading principal minors of tI-B, in ascending powers of t.
    a, b = [], [1]
    for i, x in enumerate(d):
        f = [0] + b
        for j, z in enumerate(b):
            f[j] -= x*z
        for j, z in enumerate(a):
            f[j] -= u[i-1]*v[i-1]*z
        a, b = b, f
    assert b == [0]*k + [1]


def tree(n, q):
    h = 1 + ceiling_log(2*n, q)
    length = ceiling_log(2*h, q)
    vertices = [()]
    for w in vertices:
        if len(vertices) == n:
            break
        for a in range(q) if w else (1,):
            child = w+(a,)
            if child[-length:] != (0,)*length:
                vertices.append(child)
            if len(vertices) == n:
                break
    assert len(vertices) == n and len(vertices[-1]) <= h
    index = {w: i for i, w in enumerate(vertices)}
    matrix = [{} for _ in range(q)]
    matrix[0][0, 0] = 1
    for i, w in enumerate(vertices[1:], 1):
        if w[-1]:
            j = index[w[:-1]]
            matrix[w[-1]][i, j] = matrix[w[-1]][j, i] = 1
            chain = [i]
            while w+(0,) in index:
                w += (0,)
                chain.append(index[w])
            assert len(chain) <= length
            d, u, v = path(len(chain))
            for x, a in zip(chain, d):
                if a:
                    matrix[0][x, x] = a
            for x, y, a, b in zip(chain, chain[1:], u, v):
                matrix[0][x, y], matrix[0][y, x] = a, b
    return vertices, index, matrix, h, length


def accumulate(p, v, f):
    if not f:
        return
    for x, y in v.items():
        new = p.get(x, 0) + f*y
        if new:
            p[x] = new
        else:
            p.pop(x, None)


def check(n, q):
    vertices, index, matrices, h, length = tree(n, q)

    @lru_cache(None)
    def word(w):
        if not w:
            return {(i, i): 1 for i in range(n)}
        z = {}
        tail = word(w[1:])
        rows = {}
        for (i, j), x in tail.items():
            rows.setdefault(i, []).append((j, x))
        for (i, k), a in matrices[w[0]].items():
            for j, b in rows.get(k, ()):
                z[i, j] = z.get((i, j), 0)+a*b
        return {k: v for k, v in z.items() if v}

    max_deg, max_terms = 0, 0
    assert word((0,)*length) == {(0, 0): 1}
    for side in (0, 1):
        polynomials = [{(0,)*length: 1}]
        for i, w in enumerate(vertices[1:], 1):
            j = index[w[:-1]]
            a = w[-1]
            step = matrices[a]

            def entry(u, v):
                return step.get((u, v) if side == 0 else (v, u), 0)

            z = {((a,)+t if side == 0 else t+(a,)): b
                 for t, b in polynomials[j].items()}
            accumulate(z, polynomials[j], -entry(j, j))
            if j:
                k = index[w[:-2]]
                accumulate(z, polynomials[k], -entry(k, j))
            assert abs(entry(i, j)) == 1
            z = {t: b*entry(i, j) for t, b in z.items()}
            polynomials.append(z)
            result = {}
            for t, b in z.items():
                assert 1 <= len(t) <= length+len(w) <= length+h
                accumulate(result, word(t), b)
                max_deg = max(max_deg, len(t))
            max_terms = max(max_terms, len(z))
            assert result == {((i, 0) if side == 0 else (0, i)): 1}
    return max_deg, max_terms


def main():
    for k in range(1, 129):
        test_path(k)
    print("PASS tridiagonal paths 1..128")
    tested = 0
    for q in (2, 3, 4, 5, 11):
        high = 0
        terms = 0
        for n in list(range(2, 33))+[41, 64, 97, 128]:
            h, t = check(n, q)
            high = max(h, high)
            terms = max(terms, t)
            tested += 1
        print(f"q={q}: largest degree {high}, most terms {terms}")
    print(f"PASS {tested} (n,q) pairs")


if __name__ == "__main__":
    main()
