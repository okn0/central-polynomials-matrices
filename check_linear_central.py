"""Exact exterior evaluation of the degree 4n-4 polynomial. Python 3.10+.

The path recurrence uses only the defining three terms, with no trace
substitution, diagonal reduction or division. It also computes the
predicted scalar independently via the trace of G.
"""
from collections import defaultdict
from math import factorial
from random import Random


def empty(d):
    return [dict() for _ in range(d + 1)]


def add(h, a, mult=1):
    for item, value in a.items():
        t = h.get(item, 0) + mult * value
        if t:
            h[item] = t
        elif item in h:
            del h[item]


class Exterior:
    def __init__(self, matrices):
        self.n = len(matrices[0])
        m = len(matrices)
        assert m == 2 * self.n - 2
        self.d = 2 * m
        self.top = (1 << self.d) - 1
        self.edges = [[] for _ in range(self.n)]
        for k, z in enumerate(matrices):
            for row, line in enumerate(z):
                for col, a in enumerate(line):
                    if a:
                        self.edges[col].append((row, 1 << k, a))

    def step(self, a, letter):
        # Multiply a column on the left by x (0) or y (1).
        step = letter * (self.d // 2)
        ret = defaultdict(int)
        for (mask, col), v in a.items():
            for i, bit, e in self.edges[col]:
                b = bit << step
                if not mask & b:
                    neg = (mask & (b-1)).bit_count() % 2
                    ret[mask | b, i] += -v * e if neg else v * e
        return {k: v for k, v in ret.items() if v}

    def y(self, v):
        return [{}] + [self.step(t, 1) for t in v[:-1]]

    def inverse(self, v, sign=1):
        # Solve (1 - sign*x - y^2) u = v by total exterior degree.
        u = empty(self.d)
        for j, part in enumerate(v):
            u[j] = part.copy()
            if j:
                add(u[j], self.step(u[j-1], 0), sign)
            if j > 1:
                add(u[j], self.step(self.step(u[j-2], 1), 1))
        return u

    def column(self, j):
        e = empty(self.d)
        e[0][0, j] = 1
        g = self.inverse(e)
        ans = g[-1].copy()
        add(ans, self.y(self.inverse(self.y(g)))[-1])
        add(ans, self.y(self.inverse(self.inverse(self.y(e), -1)))[-1], -1)
        assert all(mask == self.top for mask, _ in ans)
        return [ans.get((self.top, i), 0) for i in range(self.n)], g[-1].get((self.top, j), 0)

    def check(self):
        cols, values = zip(*(self.column(j) for j in range(self.n)))
        t = sum(values)
        assert all(cols[j][i] == (t if i == j else 0)
                   for i in range(self.n) for j in range(self.n))
        return t


def star(n):
    def unit(i, j):
        a = [[0]*n for _ in range(n)]
        a[i][j] = 1
        return a

    return [u for i in range(1, n) for u in (unit(0, i), unit(i, 0))]


def main():
    random = Random(20261213)
    for n in range(2, 7):
        value = Exterior(star(n)).check()
        assert value == n * (n-1) * factorial(2*n-4)
        print("star", n, "degree", 4*n-4, "value", value)
    for n in (2, 3, 4):
        for _ in range(2):
            points = [[[random.randint(-2, 2) for _ in range(n)] for _ in range(n)]
                      for _ in range(2*n-2)]
            print("dense", n, "value", Exterior(points).check())
    print("PASS")


if __name__ == "__main__":
    main()
