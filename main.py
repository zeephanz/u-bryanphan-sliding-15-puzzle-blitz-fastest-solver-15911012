"""Exact 15-puzzle solver: A* over additive pattern-database heuristics.

Three disjoint 5-5-5 tile partitions are used, each also read on the
board mirrored across the main diagonal, giving six heuristic readings.
For every group of five tiles a precomputed table (tables.txt, base64 of
zlib-compressed bytes) stores, for each placement of the group's tiles,
how many moves beyond the group's Manhattan distance are needed to bring
those tiles home in the abstraction where the blank may start anywhere
and moves of other tiles are free.  That value plus the full Manhattan
distance is an admissible lower bound for each reading; the maximum of
the six readings guides an exact A* search (bucket queue by f, with
reopening, since the bound is admissible but not consistent).  The
search stops only when the solved board is removed from the queue, so
the reported number of moves is proven optimal by the search itself.
"""
import os
import sys
import zlib
import base64

PARTS = [
    [[1, 2, 3, 5, 6], [4, 7, 8, 11, 12], [9, 10, 13, 14, 15]],
    [[1, 2, 3, 4, 8], [5, 9, 13, 14, 15], [6, 7, 10, 11, 12]],
    [[1, 2, 3, 6, 7], [4, 8, 11, 12, 15], [5, 9, 10, 13, 14]],
]
MIRROR = [0] + [((t - 1) % 4) * 4 + (t - 1) // 4 + 1 for t in range(1, 16)]
MIRPOS = [(p % 4) * 4 + p // 4 for p in range(16)]

NEIGH = []
for _p in range(16):
    _r, _c = _p // 4, _p % 4
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NEIGH.append(tuple(_ns))

# MD[t][cell*16+blank]: change in Manhattan distance when tile t slides
# from cell into blank.
MD = [[0] * 256 for _ in range(16)]
for _t in range(1, 16):
    _gr, _gc = (_t - 1) // 4, (_t - 1) % 4
    for _a in range(16):
        for _b in range(16):
            MD[_t][_a * 16 + _b] = (
                abs(_b // 4 - _gr) + abs(_b % 4 - _gc)
                - abs(_a // 4 - _gr) - abs(_a % 4 - _gc)
            )


def load_tables():
    # tables.txt is a single unwrapped base64 line (one trailing newline);
    # b64decode tolerates either wrapping, so the decoded blob is identical.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        blob = zlib.decompress(base64.b64decode(fh.read()))
    tables = []
    step = 1 << 20
    for i in range(9):
        tables.append(blob[i * step:(i + 1) * step])
    return tables


TABLES = load_tables()

# Readings 0..5: partition r//2, mirrored when r is odd.  For each tile,
# INFO[t] = (idx0, tab0, idx1, tab1, ..., idx5, tab5) where idx is the
# slot of that tile's group code in the codes tuple and tab its table.
# DELTAS[t][cell*16+blank] = the six code increments for that slide.
INFO = [None] * 16
DELTAS = [None] * 16
for _t in range(1, 16):
    _info = []
    _shifts = []
    for _r in range(6):
        _part = PARTS[_r // 2]
        _tile = MIRROR[_t] if _r % 2 else _t
        for _gi, _g in enumerate(_part):
            if _tile in _g:
                _info.append(_r * 3 + _gi)
                _info.append(TABLES[(_r // 2) * 3 + _gi])
                _shifts.append(4 * _g.index(_tile))
                break
    INFO[_t] = tuple(_info)
    _deltas = []
    for _cell in range(16):
        for _blank in range(16):
            _d = []
            for _r in range(6):
                if _r % 2:
                    _d.append((MIRPOS[_blank] - MIRPOS[_cell]) << _shifts[_r])
                else:
                    _d.append((_blank - _cell) << _shifts[_r])
            _deltas.append(tuple(_d))
    DELTAS[_t] = _deltas


def solve(board):
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank = pos[0]
    md = 0
    for t in range(1, 16):
        p = pos[t]
        md += abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
    if md == 0:
        return 0
    codes = [0] * 18
    dsums = [0] * 6
    for r in range(6):
        part = PARTS[r // 2]
        s = 0
        for gi, g in enumerate(part):
            code = 0
            if r % 2:
                for i, t in enumerate(g):
                    code |= MIRPOS[pos[MIRROR[t]]] << (4 * i)
            else:
                for i, t in enumerate(g):
                    code |= pos[t] << (4 * i)
            codes[r * 3 + gi] = code
            s += TABLES[(r // 2) * 3 + gi][code]
        dsums[r] = s
    bint = 0
    for i, t in enumerate(board):
        bint |= t << (4 * i)
    buckets = [[] for _ in range(160)]
    start_f = md + max(dsums)
    buckets[start_f].append((bint, blank, 0, md, tuple(codes), tuple(dsums)))
    seen = {bint: 0}
    curf = start_f
    neigh = NEIGH
    info_all = INFO
    deltas_all = DELTAS
    md_all = MD
    while True:
        while not buckets[curf]:
            curf += 1
        board_i, blank, g, md, codes, dsums = buckets[curf].pop()
        if seen.get(board_i, 999) < g:
            continue
        if md == 0:
            return g
        ng = g + 1
        for cell in neigh[blank]:
            t = (board_i >> (4 * cell)) & 15
            nb = board_i + (t << (4 * blank)) - (t << (4 * cell))
            if seen.get(nb, 999) <= ng:
                continue
            seen[nb] = ng
            nmd = md + md_all[t][cell * 16 + blank]
            (i0, ta, i1, tb, i2, tc, i3, td, i4, te, i5, tf) = info_all[t]
            d0, d1, d2, d3, d4, d5 = deltas_all[t][cell * 16 + blank]
            ncodes = list(codes)
            nds = list(dsums)
            old = ncodes[i0]; new = old + d0; ncodes[i0] = new; nds[0] += ta[new] - ta[old]
            old = ncodes[i1]; new = old + d1; ncodes[i1] = new; nds[1] += tb[new] - tb[old]
            old = ncodes[i2]; new = old + d2; ncodes[i2] = new; nds[2] += tc[new] - tc[old]
            old = ncodes[i3]; new = old + d3; ncodes[i3] = new; nds[3] += td[new] - td[old]
            old = ncodes[i4]; new = old + d4; ncodes[i4] = new; nds[4] += te[new] - te[old]
            old = ncodes[i5]; new = old + d5; ncodes[i5] = new; nds[5] += tf[new] - tf[old]
            bf = ng + nmd + max(nds)
            if bf < curf:
                curf = bf
            buckets[bf].append((nb, cell, ng, nmd, tuple(ncodes), tuple(nds)))


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
        name = names[0]
        in_path = os.path.join("/input", name)
        out_path = os.path.join("/output", name[:-3] + ".out")
    with open(in_path) as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums), 16):
        answers.append(str(solve(nums[i:i + 16])))
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
