"""Exact 0/1 knapsack solver for make.fun's Knapsack Blitz.

Reads one batch from /input/<id>.in, writes one answer line per case to
/output/<id>.out. Every answer is the exact optimal integer value.

Per case the solver picks the cheapest exact method the case's bound
allows: DP over capacities, DP over values, meet-in-the-middle, or the
all-fit sum. Hot DP loops run as single list comprehensions over zipped
views of the pre-item table. Standard library only, Python 3.13.
"""

import os
from bisect import bisect_right


def dp_cap(items, W):
    """0/1 DP over capacities. dp[c] = best value with weight <= c.

    For each item, dp[c] = max(dp[c], dp[c-w] + v) for c >= w, computed
    from the pre-item dp in one list comprehension (zip stops at the
    shorter view, so no slice copies are needed).
    """
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def dp_val_grouped(by_val, W, tv):
    """0/1 DP over values, items grouped by value.

    In a value class (value v, weights sorted ascending, prefix sums P),
    taking j items optimally takes the j lightest, so the class update is
    newdp[x] = min_j dp[x-j*v] + P_j. Per residue r mod v this is
    B[t] = min_i A[i] + P[t-i]; the argmin i*(t) is nondecreasing in t
    (Monge: P convex), so each residue is solved by divide & conquer.
    """
    cap = W + 1
    dp = [cap] * (tv + 1)
    dp[0] = 0
    for v, ws in by_val.items():
        ws.sort()
        k = len(ws)
        P = [0] * (k + 1)
        s = 0
        for j, w in enumerate(ws, 1):
            s += w
            P[j] = s
        newdp = dp[:]
        for r in range(v):
            T = (tv - r) // v
            if T < 0:
                continue
            A = dp[r::v][:T + 1]
            B = [0] * (T + 1)
            stack = [(0, T, 0, T)]
            while stack:
                lo, hi, ilo, ihi = stack.pop()
                if lo > hi:
                    continue
                mid = (lo + hi) // 2
                istart = ilo if ilo > mid - k else mid - k
                if istart < 0:
                    istart = 0
                iend = ihi if ihi < mid else mid
                best = None
                besti = istart
                for i in range(istart, iend + 1):
                    val = A[i] + P[mid - i]
                    if best is None or val < best:
                        best = val
                        besti = i
                if best is None:  # unreachable if the Monge bound holds
                    for i in range(mid - k if mid - k > 0 else 0, mid + 1):
                        val = A[i] + P[mid - i]
                        if best is None or val < best:
                            best = val
                            besti = i
                B[mid] = best
                stack.append((mid + 1, hi, besti, ihi))
                stack.append((lo, mid - 1, ilo, besti))
            newdp[r::v] = B
        dp = newdp
    for x in range(tv, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def dp_val(items, W, tv):
    """0/1 DP over values. dp[x] = min weight achieving value x (W+1 = inf).

    Answer is the largest x with dp[x] <= W. With many items sharing
    few distinct values, the grouped divide-and-conquer update is used.
    """
    n = len(items)
    if n >= 100 and tv >= 64:
        by_val = {}
        for w, v in items:
            b = by_val.get(v)
            if b is None:
                by_val[v] = [w]
            else:
                b.append(w)
        if len(by_val) <= 16 and n > 15 * len(by_val):
            return dp_val_grouped(by_val, W, tv)
    cap = W + 1
    dp = [cap] * (tv + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    for x in range(tv, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def mitm(items, W):
    """Meet in the middle. Split in halves, enumerate subset sums of each,
    Pareto-filter the right half by weight, binary-search per left subset.
    """
    h = len(items) // 2
    left = [(0, 0)]
    for w, v in items[:h]:
        left += [(sw + w, sv + v) for sw, sv in left]
    right = [(0, 0)]
    for w, v in items[h:]:
        right += [(sw + w, sv + v) for sw, sv in right]
    right.sort()
    bw = []
    bv = []
    mv = -1
    for w, v in right:
        if v > mv:
            mv = v
            bw.append(w)
            bv.append(v)
    best = 0
    for w, v in left:
        if w > W:
            continue
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            t = v + bv[i]
            if t > best:
                best = t
    return best


def solve(items, tw, tv, W):
    """items: usable (w <= W), positive-value (w, v) pairs. tw/tv their sums."""
    n = len(items)
    if n == 0:
        return 0
    if n == 1:
        return items[0][1]
    if tw <= W:
        return tv
    # Small capacity, many items: group by weight. At most W//w items of
    # weight w can ever be taken, and an optimal solution takes the most
    # valuable ones of each weight (same-weight swaps keep feasibility),
    # so the rest can be dropped exactly.
    if W <= 128 and n > 1000:
        buckets = {}
        for w, v in items:
            b = buckets.get(w)
            if b is None:
                buckets[w] = [v]
            else:
                b.append(v)
        kept = []
        for w, vs in buckets.items():
            vs.sort(reverse=True)
            kept.extend((w, v) for v in vs[:W // w])
        if len(kept) < n:
            items = kept
            n = len(items)
            tw = 0
            tv = 0
            for w, v in items:
                tw += w
                tv += v
            if tw <= W:
                return tv
    c_cap = n * W if n * W <= 2000000 else -1
    c_val = n * tv if n * tv <= 2000000 else -1
    # Meet in the middle: ~2**(n/2) subset pairs, each pair costs roughly
    # 25 map-element ops (generation + sort + bisect); only consider it
    # when it is plausibly cheaper than the DP options.
    if n <= 30:
        pairs = 1 << ((n + 1) // 2)
        c_mitm = pairs * 25
        best = c_mitm
        meth = 2
        if 0 <= c_cap < best:
            best = c_cap
            meth = 0
        if 0 <= c_val < best:
            best = c_val
            meth = 1
        if meth == 2:
            return mitm(items, W)
        if meth == 0:
            return dp_cap(items, W)
        return dp_val(items, W, tv)
    if c_cap >= 0 and (c_val < 0 or c_cap <= c_val):
        return dp_cap(items, W)
    return dp_val(items, W, tv)


def main():
    names = sorted(os.listdir("/input"))
    name = names[0]
    with open("/input/" + name, "rb") as f:
        it = map(int, f.read().split())
    t = next(it)
    out = []
    append = out.append
    for _ in range(t):
        n0 = next(it)
        W = next(it)
        items = []
        tw = 0
        tv = 0
        for _ in range(n0):
            w = next(it)
            v = next(it)
            if w <= W and v:
                items.append((w, v))
                tw += w
                tv += v
        append(str(solve(items, tw, tv, W)))
    os.makedirs("/output", exist_ok=True)
    oname = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + oname, "wb") as f:
        f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
