"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Method: A* search (bucket queue by f = g + h, deepest first inside a
bucket) guided by additive (disjoint) pattern databases.

The 15 tiles are split, four different ways ("divisions"), into three
groups of five tiles.  For one group, a pattern database stores, for
every placement of the group's five tiles and the blank, the fewest
moves of those five tiles that bring them home (blank moves through
other tiles cost nothing in the abstraction).  The three group values
of a division add up to a lower bound on the moves still needed,
because every real move moves a tile of exactly one group.  The
heuristic is the maximum of the four divisions' bounds, so it never
overshoots the true distance and A* proves each answer optimal: the
search only stops when the goal is taken from the lowest f bucket.

Only three tables are stored (tables.txt, base64 of LZMA-compressed
bytes, one table per line).  The twelve groups of the four divisions
are board-symmetry images of the three canonical groups
A = {1,2,5,6,9}, C = {10,11,13,14,15}, D = {4,8,11,12,15}, so each
group reads its canonical table through its symmetry transform.
A table entry is the pattern-database value minus the group's
Manhattan distance; summing over a division, the Manhattan parts add
up to the whole board's Manhattan distance, which the search tracks
incrementally.  A group index packs the blank and the five tile
positions as nibbles (blank lowest), so a move updates each
division's packed indices and residual sum with a few integer adds
and one table lookup per division.

Input: the single .in file in MAKEFUN_INPUT_DIR (default /input),
holding 1 to 14 boards back to back, four lines of four integers
each.  Output: one line per board, the fewest moves, written to the
same-named .out file in MAKEFUN_OUTPUT_DIR (default /output).
"""

import base64
import lzma
import os


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'tables.txt')
    with open(path, 'r', encoding='utf-8') as fh:
        lines = fh.read().split()
    return [lzma.decompress(base64.b64decode(line)) for line in lines]


TAB_A, TAB_C, TAB_D = _load_tables()


def _transform(fn):
    """Position map of a board symmetry: actual cell -> canonical cell."""
    return tuple(fn(r, c) for r in range(4) for c in range(4))


IDENT = _transform(lambda r, c: r * 4 + c)
MIRV = _transform(lambda r, c: r * 4 + 3 - c)       # mirror left-right
MIRH = _transform(lambda r, c: (3 - r) * 4 + c)     # mirror top-bottom
TRANSP = _transform(lambda r, c: c * 4 + r)         # transpose
ROTCW = _transform(lambda r, c: c * 4 + 3 - r)      # rotate clockwise
ROTCCW = _transform(lambda r, c: (3 - c) * 4 + r)   # rotate counter-cw

# Four divisions; each group is (tiles in canonical order, transform
# from actual to canonical cells, canonical table).  The canonical
# order of a group is the order of its tiles in the canonical group,
# so the group's goal cells are the symmetry image of the canonical
# goal cells.
DIVS = [
    [([1, 2, 5, 6, 9], IDENT, TAB_A),
     ([4, 3, 8, 7, 12], MIRV, TAB_A),
     ([10, 11, 13, 14, 15], IDENT, TAB_C)],
    [([1, 5, 2, 6, 3], TRANSP, TAB_A),
     ([13, 9, 14, 10, 15], ROTCW, TAB_A),
     ([7, 11, 4, 8, 12], TRANSP, TAB_C)],
    [([6, 7, 1, 2, 3], MIRH, TAB_C),
     ([4, 8, 11, 12, 15], IDENT, TAB_D),
     ([13, 14, 9, 10, 5], MIRH, TAB_A)],
    [([6, 10, 1, 5, 9], ROTCCW, TAB_C),
     ([4, 8, 3, 7, 2], ROTCCW, TAB_A),
     ([13, 14, 11, 15, 12], TRANSP, TAB_D)],
]

# Neighbour cells of each cell, in the order up, down, left, right.
NB = []
for _c in range(16):
    _r, _co = divmod(_c, 4)
    NB.append(tuple(cell for cell, ok in
                    ((_c - 4, _r > 0), (_c + 4, _r < 3),
                     (_c - 1, _co > 0), (_c + 1, _co < 3)) if ok))

GOAL = sum((i + 1) << (4 * i) for i in range(15))

# MH[tile * 16 + cell]: Manhattan distance of tile at cell from home.
MH = [0] * 256
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _co = divmod(_c, 4)
        MH[_t * 16 + _c] = abs(_r - _gr) + abs(_co - _gc)
# MD[tile][cell * 16 + blank]: Manhattan change when tile slides
# from cell into blank.
MD = [tuple(MH[t * 16 + b] - MH[t * 16 + c]
            for c in range(16) for b in range(16)) if t else None
      for t in range(16)]


def _delta(trans, d):
    """Canonical-cell delta of an actual move of delta d under trans."""
    for cell in range(16):
        nxt = cell + d
        if 0 <= nxt < 16 and abs(cell // 4 - nxt // 4) + \
                abs(cell % 4 - nxt % 4) == 1:
            return trans[nxt] - trans[cell]
    raise ValueError(d)


# INFO[tile][division] = (nibble shift of the tile inside the packed
# division index, bit offset of its group, group table, canonical
# delta of the tile's cell per actual move delta + 4).
# BD[division][blank move delta + 4] = packed-index increment caused
# by the blank nibbles of the division's three groups.
INFO = [None] * 16
BD = []
for _di, _div in enumerate(DIVS):
    _bd = [0] * 9
    for _gi, (_tiles, _trans, _tab) in enumerate(_div):
        _off = 24 * _gi
        for _db in (-4, -1, 1, 4):
            _bd[_db + 4] += _delta(_trans, _db) << _off
        for _j, _t in enumerate(_tiles):
            if INFO[_t] is None:
                INFO[_t] = [None, None, None, None]
            INFO[_t][_di] = (_off + 4 * (_j + 1), _off, _tab,
                             tuple(_delta(_trans, d) if d in (-4, -1, 1, 4)
                                   else 0 for d in range(-4, 5)))
    BD.append(tuple(_bd))
INFO = [tuple(x) if x else None for x in INFO]
BD1, BD2, BD3, BD4 = BD


def solve(board):
    """Fewest moves for one board (16 ints, row-major, 0 = blank)."""
    state = 0
    pos = [0] * 16
    manh = 0
    for cell, tile in enumerate(board):
        state |= tile << (4 * cell)
        pos[tile] = cell
        if tile:
            manh += MH[tile * 16 + cell]
    blank = pos[0]
    packeds = []
    rss = []
    for div in DIVS:
        packed = 0
        rs = 0
        for gi, (tiles, trans, tab) in enumerate(div):
            idx = trans[blank]
            for j, tile in enumerate(tiles):
                idx |= trans[pos[tile]] << (4 * (j + 1))
            packed |= idx << (24 * gi)
            rs += tab[idx]
        packeds.append(packed)
        rss.append(rs)
    return _astar(state, blank, packeds[0], packeds[1], packeds[2],
                  packeds[3], rss[0], rss[1], rss[2], rss[3], manh)


def _astar(state, blank, p1, p2, p3, p4, rs1, rs2, rs3, rs4, manh):
    # Node: (state, blank, previous blank, packed indices of the four
    # divisions, residual sums of the four divisions, Manhattan).
    # h = manh + max residual sum; buckets are indexed by f = g + h
    # and popped last-in-first-out (deepest first).
    h = manh + max(rs1, rs2, rs3, rs4)
    buckets = [[] for _ in range(200)]
    buckets[h].append((state, blank, -1, p1, p2, p3, p4,
                       rs1, rs2, rs3, rs4, manh))
    seen = {state: 0}
    seen_get = seen.get
    f = h
    bd1, bd2, bd3, bd4 = BD1, BD2, BD3, BD4
    while True:
        while not buckets[f]:
            f += 1
        (state, blank, prev, p1, p2, p3, p4,
         rs1, rs2, rs3, rs4, manh) = buckets[f].pop()
        g = f - manh - max(rs1, rs2, rs3, rs4)
        if seen_get(state, 999) < g:
            continue
        if state == GOAL:
            return g
        cg = g + 1
        for cell in NB[blank]:
            if cell == prev:
                continue
            tile = (state >> (4 * cell)) & 15
            child = state ^ (tile << (4 * cell)) ^ (tile << (4 * blank))
            if seen_get(child, 999) <= cg:
                continue
            seen[child] = cg
            d = blank - cell
            ((sh1, off1, tab1, td1), (sh2, off2, tab2, td2),
             (sh3, off3, tab3, td3), (sh4, off4, tab4, td4)) = INFO[tile]
            np1 = p1 + bd1[4 - d] + (td1[d + 4] << sh1)
            np2 = p2 + bd2[4 - d] + (td2[d + 4] << sh2)
            np3 = p3 + bd3[4 - d] + (td3[d + 4] << sh3)
            np4 = p4 + bd4[4 - d] + (td4[d + 4] << sh4)
            nrs1 = rs1 - tab1[(p1 >> off1) & 0xFFFFFF] \
                + tab1[(np1 >> off1) & 0xFFFFFF]
            nrs2 = rs2 - tab2[(p2 >> off2) & 0xFFFFFF] \
                + tab2[(np2 >> off2) & 0xFFFFFF]
            nrs3 = rs3 - tab3[(p3 >> off3) & 0xFFFFFF] \
                + tab3[(np3 >> off3) & 0xFFFFFF]
            nrs4 = rs4 - tab4[(p4 >> off4) & 0xFFFFFF] \
                + tab4[(np4 >> off4) & 0xFFFFFF]
            nmanh = manh + MD[tile][cell * 16 + blank]
            nf = cg + nmanh + max(nrs1, nrs2, nrs3, nrs4)
            buckets[nf].append((child, cell, blank, np1, np2, np3, np4,
                                nrs1, nrs2, nrs3, nrs4, nmanh))


def validate(nums):
    """Check the input shape: 1 to 14 boards, each a permutation of
    0..15 (0 = blank).  Raises ValueError on malformed input instead
    of letting the solver run on a board it cannot interpret.  Cost
    is one bitmask pass over the input, negligible next to the search.
    """
    if not nums or len(nums) % 16 or len(nums) > 14 * 16:
        raise ValueError(
            'expected 1 to 14 boards of 16 integers, got %d integers'
            % len(nums))
    for start in range(0, len(nums), 16):
        mask = 0
        for tile in nums[start:start + 16]:
            if not 0 <= tile < 16 or (mask >> tile) & 1:
                raise ValueError(
                    'board %d is not a permutation of 0..15'
                    % (start // 16 + 1))
            mask |= 1 << tile
        if mask != 0xFFFF:
            raise ValueError(
                'board %d is not a permutation of 0..15'
                % (start // 16 + 1))


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = [n for n in os.listdir(in_dir) if n.endswith('.in')][0]
    with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as fh:
        nums = [int(x) for x in fh.read().split()]
    validate(nums)
    answers = [str(solve(nums[i:i + 16]))
               for i in range(0, len(nums), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + '.out'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
