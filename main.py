import base64, heapq, lzma, os
GROUPS = ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15))
GROUP_OF = [0] * 16
for gi, g in enumerate(GROUPS):
    for t in g: GROUP_OF[t] = gi
NEIGH = []
for c in range(16):
    r, col = divmod(c, 4); ns = []
    if r > 0: ns.append(c - 4)
    if r < 3: ns.append(c + 4)
    if col > 0: ns.append(c - 1)
    if col < 3: ns.append(c + 1)
    NEIGH.append(tuple(ns))
NEIGH = tuple(NEIGH)
_raw = lzma.decompress(base64.b64decode(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table.txt'), 'rb').read()))
TABLES = (_raw[:524160], _raw[524160:1048320], _raw[1048320:])

def group_h(gi, pos):
    a, b, c, d, e = (pos[t] for t in GROUPS[gi])
    r = a
    r = r * 15 + b - (a < b)
    r = r * 14 + c - (a < c) - (b < c)
    r = r * 13 + d - (a < d) - (b < d) - (c < d)
    r = r * 12 + e - (a < e) - (b < e) - (c < e) - (d < e)
    return TABLES[gi][r]

def solve(board):
    pos = bytearray(16)
    for i, t in enumerate(board): pos[t] = i
    gh = (group_h(0, pos), group_h(1, pos), group_h(2, pos))
    start = bytes(board)
    heap = [(gh[0] + gh[1] + gh[2], 0, start, pos[0], bytes(pos), gh)]  # A*: f, -g (deepest first on ties)
    best = {start: 0}
    push = heapq.heappush; pop = heapq.heappop
    while heap:
        f, negg, b, blank, pos_b, gh = pop(heap)
        g = -negg
        if best.get(b, 999) < g: continue
        h = f - g
        if h == 0: return g
        pos = bytearray(pos_b)
        ng = g + 1
        for nb in NEIGH[blank]:
            tile = b[nb]; gi = GROUP_OF[tile]
            pos[tile] = blank
            nh_g = group_h(gi, pos)
            pos[tile] = nb
            child = bytearray(b); child[blank] = tile; child[nb] = 0; child = bytes(child)
            if best.get(child, 999) <= ng: continue
            best[child] = ng
            cpos = bytearray(pos_b); cpos[tile] = blank; cpos[0] = nb
            ngh = list(gh); ngh[gi] = nh_g
            push(heap, (ng + h - gh[gi] + nh_g, -ng, child, nb, bytes(cpos), tuple(ngh)))
    return -1

def main():
    name = os.listdir('/input')[0]
    nums = list(map(int, open('/input/' + name, 'rb').read().split()))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums) - 15, 16)]
    with open('/output/' + name[:-3] + '.out', 'w') as f:
        f.write('\n'.join(out) + ('\n' if out else ''))

main()
