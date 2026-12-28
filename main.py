"""Exact fastest solver for the sliding 15-puzzle.

Method (exact search, no guessing):
  Two additive disjoint pattern-database (PDB) partitions of the 15 tiles,
  sharing one group, so five tables in table.txt:
      partition A: {1,5,9,13,10} {2,6,3,7,4} {11,15,8,12,14}
      partition B: {1,2,3,4,7}   {5,6,9,10,13} {11,15,8,12,14} (shared)
  For a group, the exact PDB value is the fewest moves of that group's own
  tiles needed to bring them home with the blank ending on its home cell
  (0-1 BFS over group-tile positions + blank position, a move costing 1
  exactly when the moved tile belongs to the group).  Summing one partition
  lower-bounds any solution: projecting a solution onto a group gives an
  abstract path to that goal costing exactly the moves of that group's
  tiles, and every move slides a tile of exactly one group.
  The stored table holds, per group, (that value - the group's Manhattan
  distance) minimised over the blank positions inside one of three regions
  of the board (top half, bottom-left quadrant, bottom-right quadrant);
  minimising over a set containing the true blank position can only lower
  the value, so Manhattan + stored deltas, and the maximum over the two
  partitions, never overestimate the true distance (admissible).  Three
  regions instead of four quadrants keep the tables (and their load time)
  a quarter smaller for a negligible loss of bound strength, and the two
  partition sums are updated incrementally along each move: only the moved
  tile's groups change unless the blank crosses a region boundary.
  Every (blank, neighbour, tile) move's index deltas are precomputed
  once at start-up, so the search loop itself does no per-move index
  arithmetic beyond the table readings.  A node's Manhattan distance is
  not stored: it is f - g minus
  the larger partition sum, read back from its bucket on expansion.
  A* (bucket queue by f = g + h, largest g first inside a bucket, best-g
  table with reopening) expands boards until the goal is generated from a
  board popped with the smallest f; with an admissible h that proves no
  shorter solution exists, so the printed number is the exact minimum.
"""
import base64
import lzma
import os
import sys

_GROUPS = ((1, 5, 9, 13, 10), (2, 6, 3, 7, 4), (11, 15, 8, 12, 14),
           (1, 2, 3, 4, 7), (5, 6, 9, 10, 13))
# Blank region of each cell (0 top half, 1 bottom-left, 2 bottom-right),
# as a table offset.
_REG = tuple((0 if p < 8 else 1 + ((p & 3) >> 1)) << 20 for p in range(16))
_MD = [None] + [tuple(abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
                      for p in range(16)) for t in range(1, 16)]
# Per tile: (group in A, index weight in A, packed shift in A,
#            group in B, index weight in B, packed shift in B)
_INFO = [None] * 16
for _t in range(1, 16):
    _a = _b = None
    for _gi, _tiles in enumerate(_GROUPS):
        if _t in _tiles:
            _e = (_gi, 16 ** _tiles.index(_t), 20 * _gi)
            if _gi < 3:
                _a = _e
            if _gi > 1:
                _b = _e
    _INFO[_t] = _a + _b
# Per blank cell, per neighbour cell (same order as a plain neighbour
# list): (neighbour, its packed shift, its region offset, whether the
# region is unchanged, per-tile move data).  Per tile: (group in A, index
# delta in A, packed shift in A, group in B, index delta in B, packed
# shift in B, Manhattan delta, packed-index delta for both partitions).
_NEIGH = []
for _blank in range(16):
    _lst = []
    for _nb in (_blank - 4, _blank + 4, _blank - 1, _blank + 1):
        if not (0 <= _nb < 16 and abs(_nb // 4 - _blank // 4)
                + abs(_nb % 4 - _blank % 4) == 1):
            continue
        _bytile = [None] * 16
        for _tile in range(1, 16):
            _gi, _w, _sh, _gj, _w2, _sh2 = _INFO[_tile]
            _d = (_blank - _nb) * _w
            _d2 = (_blank - _nb) * _w2
            _pd = (_d << _sh) + (_d2 << _sh2) if _sh != _sh2 else (_d << _sh)
            _bytile[_tile] = (_gi, _d, _sh, _gj, _d2, _sh2,
                              _MD[_tile][_blank] - _MD[_tile][_nb], _pd)
        _lst.append((_nb, 4 * _nb, _REG[_nb], _REG[_nb] == _REG[_blank],
                     tuple(_bytile)))
    _NEIGH.append(tuple(_lst))
_NEIGH = tuple(_NEIGH)


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table.txt')
    with open(path, 'rb') as fh:
        lines = fh.read().split()
    filt = [{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 20, "lc": 0,
             "lp": 0, "pb": 0}]
    return [lzma.decompress(base64.b64decode(x), format=lzma.FORMAT_RAW,
                             filters=filt) for x in lines]


_TAB0, _TAB1, _TAB2, _TAB3, _TAB4 = _load_tables()


def solve(board):
    pos = [0] * 16
    state = 0
    for p, t in enumerate(board):
        pos[t] = p
        state |= t << (4 * p)
    blank = pos[0]
    manh = 0
    for t in range(1, 16):
        manh += _MD[t][pos[t]]
    if manh == 0:
        return 0
    packed = 0
    cs = [0] * 5
    for gi, tiles in enumerate(_GROUPS):
        c = 0
        w = 1
        for t in tiles:
            c += pos[t] * w
            w <<= 4
        cs[gi] = c
        packed |= c << (20 * gi)
    base = _REG[blank]
    s1 = _TAB0[base + cs[0]] + _TAB1[base + cs[1]] + _TAB2[base + cs[2]]
    s2 = _TAB3[base + cs[3]] + _TAB4[base + cs[4]] + _TAB2[base + cs[2]]
    h = manh + (s1 if s1 > s2 else s2)
    buckets = [None] * 256
    maxg = [-1] * 256
    b = [None] * 90
    buckets[h] = b
    b[0] = [(state, blank, -1, packed, s1, s2)]
    maxg[h] = 0
    best = {state: 0}
    best_get = best.get
    curf = h
    mask = (1 << 20) - 1
    tab0, tab1, tab2, tab3, tab4 = _TAB0, _TAB1, _TAB2, _TAB3, _TAB4
    neigh = _NEIGH
    while True:
        while buckets[curf] is None or maxg[curf] < 0:
            curf += 1
        b = buckets[curf]
        mg = maxg[curf]
        while mg >= 0 and not b[mg]:
            mg -= 1
        maxg[curf] = mg
        if mg < 0:
            continue
        state, blank, prev, packed, s1, s2 = b[mg].pop()
        if best[state] < mg:
            continue
        manh = curf - mg - (s1 if s1 > s2 else s2)
        ng = mg + 1
        shb = 4 * blank
        for nb, shnb, base, same, bytile in neigh[blank]:
            if nb == prev:
                continue
            tile = (state >> shnb) & 15
            gi, d, sh, gj, d2, sh2, mdd, pd = bytile[tile]
            nmanh = manh + mdd
            if nmanh == 0:
                return ng
            ns = state ^ (tile << shb) ^ (tile << shnb)
            if best_get(ns, 999) <= ng:
                continue
            if same:
                # Only the moved tile's group in each partition changes.
                if gi == 0:
                    c0 = packed & mask
                    ns1 = s1 - tab0[base + c0] + tab0[base + c0 + d]
                elif gi == 1:
                    c1 = (packed >> 20) & mask
                    ns1 = s1 - tab1[base + c1] + tab1[base + c1 + d]
                else:
                    c2 = (packed >> 40) & mask
                    dd = tab2[base + c2 + d] - tab2[base + c2]
                    ns1 = s1 + dd
                    ns2 = s2 + dd
                if gi != 2:
                    if gj == 3:
                        c3 = (packed >> 60) & mask
                        ns2 = s2 - tab3[base + c3] + tab3[base + c3 + d2]
                    elif gj == 4:
                        c4 = packed >> 80
                        ns2 = s2 - tab4[base + c4] + tab4[base + c4 + d2]
                    else:
                        c2 = (packed >> 40) & mask
                        ns2 = s2 - tab2[base + c2] + tab2[base + c2 + d2]
            else:
                c0 = packed & mask
                c1 = (packed >> 20) & mask
                c2 = (packed >> 40) & mask
                c3 = (packed >> 60) & mask
                c4 = packed >> 80
                tt2 = tab2[base + (c2 + d if gi == 2 else c2)]
                ns1 = ((tab0[base + c0 + d] if gi == 0 else tab0[base + c0])
                       + (tab1[base + c1 + d] if gi == 1 else tab1[base + c1])
                       + tt2)
                ns2 = ((tab3[base + c3 + d2] if gj == 3 else tab3[base + c3])
                       + (tab4[base + c4 + d2] if gj == 4 else tab4[base + c4])
                       + tt2)
            best[ns] = ng
            nf = ng + nmanh + (ns1 if ns1 > ns2 else ns2)
            bb = buckets[nf]
            if bb is None:
                bb = buckets[nf] = [None] * 90
            lst = bb[ng]
            if lst is None:
                lst = bb[ng] = []
            lst.append((ns, nb, blank, packed + pd, ns1, ns2))
            if ng > maxg[nf]:
                maxg[nf] = ng
            if nf < curf:
                curf = nf


def main():
    in_path = None
    if os.path.isdir('/input'):
        for name in sorted(os.listdir('/input')):
            if name.endswith('.in'):
                in_path = os.path.join('/input', name)
                break
    if in_path is not None:
        with open(in_path, 'rb') as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    text = '\n'.join(out) + ('\n' if out else '')
    if in_path is not None:
        os.makedirs('/output', exist_ok=True)
        out_path = os.path.join(
            '/output', os.path.basename(in_path)[:-3] + '.out')
        with open(out_path, 'w') as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
