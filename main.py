import os
import sys

# Futoshiki solver: bitmask domains, queue propagation of row/column
# singletons and inequality bounds, hidden singles per unit, MRV search.
# Bit v (1..N) of a domain mask means value v is still possible.

PEERS = {}
UNITS = {}


def layout(n):
    got = PEERS.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + k for k in range(n) if k != c]
            ps += [k * n + c for k in range(n) if k != r]
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + k for k in range(n)))
    for c in range(n):
        units.append(tuple(k * n + c for k in range(n)))
    PEERS[n] = peers
    UNITS[n] = units
    return peers


def propagate(dom, less, greater, peers, units, queue, full):
    # less[i]: cells that must be smaller than i; greater[i]: larger than i.
    # Returns False on contradiction.
    inq = bytearray(len(dom))
    done_single = bytearray(len(dom))
    for i in queue:
        inq[i] = 1
    stack = list(queue)
    while True:
        while stack:
            i = stack.pop()
            inq[i] = 0
            d = dom[i]
            if d == 0:
                return False
            lo = (d & -d).bit_length() - 1  # smallest possible value
            hi = d.bit_length() - 1  # largest possible value
            if d & (d - 1) == 0 and not done_single[i]:
                done_single[i] = 1
                # Singleton: remove its value from row and column peers.
                for p in peers[i]:
                    pd = dom[p]
                    if pd & d:
                        nd = pd & ~d
                        if nd == 0:
                            return False
                        dom[p] = nd
                        if not inq[p]:
                            inq[p] = 1
                            stack.append(p)
            # i < j  =>  j > lo(i) and i < hi(j); here trim the neighbours.
            keep_above = ~((1 << (lo + 1)) - 1)  # values > lo
            for j in greater[i]:
                jd = dom[j]
                nd = jd & keep_above
                if nd != jd:
                    if nd == 0:
                        return False
                    dom[j] = nd
                    if not inq[j]:
                        inq[j] = 1
                        stack.append(j)
            keep_below = (1 << hi) - 1  # values < hi
            for j in less[i]:
                jd = dom[j]
                nd = jd & keep_below
                if nd != jd:
                    if nd == 0:
                        return False
                    dom[j] = nd
                    if not inq[j]:
                        inq[j] = 1
                        stack.append(j)
        # Hidden singles: a value that fits in only one cell of a unit
        # must go there. Bit trick finds values seen exactly once.
        changed = False
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False  # a value fits nowhere in this unit
            singles = once & ~twice
            if not singles:
                continue
            for i in unit:
                hit = dom[i] & singles
                if hit and hit & (hit - 1) == 0 and dom[i] != hit:
                    dom[i] = hit
                    changed = True
                    if not inq[i]:
                        inq[i] = 1
                        stack.append(i)
        if not changed:
            return True


def search(dom, less, greater, peers, units, degree, full):
    # Pick the open cell with fewest values (MRV), degree breaks ties.
    best = -1
    best_key = 1000
    for i, d in enumerate(dom):
        if d & (d - 1):
            key = d.bit_count() * 64 - degree[i]
            if key < best_key:
                best_key = key
                best = i
                if key < 128:
                    break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        child = dom[:]
        child[best] = bit
        if propagate(child, less, greater, peers, units, [best], full):
            solved = search(child, less, greater, peers, units, degree, full)
            if solved is not None:
                return solved
    return None


def solve_one(n, givens, pairs):
    peers = layout(n)
    units = UNITS[n]
    cells = n * n
    less = [[] for _ in range(cells)]
    greater = [[] for _ in range(cells)]
    for a, b in pairs:  # a < b
        greater[a].append(b)
        less[b].append(a)
    # Longest inequality chains bound each cell before search starts:
    # a cell below a chain of length L is at most N-L, and so on.
    low = [1] * cells
    high = [n] * cells
    for _ in range(n):
        moved = False
        for a, b in pairs:
            if low[b] < low[a] + 1:
                low[b] = low[a] + 1
                moved = True
            if high[a] > high[b] - 1:
                high[a] = high[b] - 1
                moved = True
        if not moved:
            break
    full = (1 << (n + 1)) - 2  # bits 1..n
    dom = []
    for i in range(cells):
        g = givens[i]
        if g:
            dom.append(1 << g)
        else:
            mask = full & (((1 << (high[i] + 1)) - 1) ^ ((1 << low[i]) - 1))
            dom.append(mask)
    degree = [len(less[i]) + len(greater[i]) for i in range(cells)]
    if not propagate(dom, less, greater, peers, units, [i for i, g in enumerate(givens) if g], full):
        return None
    return search(dom, less, greater, peers, units, degree, full)


def solve_batch(data):
    nums = iter(map(int, data.split()))
    try:
        total = next(nums)
    except StopIteration:
        return b""
    out_lines = []
    for _ in range(total):
        n = next(nums)
        k = next(nums)
        givens = [next(nums) for _ in range(n * n)]
        pairs = []
        for _ in range(k):
            r1 = next(nums); c1 = next(nums); r2 = next(nums); c2 = next(nums)
            pairs.append((r1 * n + c1, r2 * n + c2))
        dom = solve_one(n, givens, pairs)
        vals = [str(d.bit_length() - 1) for d in dom]
        for r in range(n):
            out_lines.append(" ".join(vals[r * n:(r + 1) * n]))
    return ("\n".join(out_lines) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for entry in os.listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is not None:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = solve_batch(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    else:
        data = sys.stdin.buffer.read()
        if data.strip():
            sys.stdout.buffer.write(solve_batch(data))


if __name__ == "__main__":
    main()
