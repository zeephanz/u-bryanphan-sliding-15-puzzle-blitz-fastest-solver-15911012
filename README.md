# Sliding 15-Puzzle Blitz: Fastest Solver

Exact A* search guided by the maximum of two additive disjoint
pattern-database partitions of the 15 tiles (five 5-tile tables in
`table.txt`, base64 + LZMA; see the docstring in `main.py` for the
admissibility argument). Each table stores the PDB delta over Manhattan
distance, minimised over the blank positions in one of three board
regions (top half, bottom-left, bottom-right), which keeps the tables
and their load time small; the two partition sums are updated
incrementally along each move, using per-(blank, neighbour, tile) index
deltas precomputed at start-up. The search only stops once the goal is
reached from a smallest-f board, which proves the printed move count is
the minimum. Reads `/input/<id>.in` (boards of 4 lines each, to end of
file) and writes one answer per board to `/output/<id>.out`.
