# Sliding 15-Puzzle Blitz solver

Exact A* search guided by six additive pattern-database readings
(three disjoint 5-5-5 tile partitions, each also read mirrored).
`main.py` reads the boards from `/input/<id>.in` and writes the
fewest-move count for each board to `/output/<id>.out`.
`tables.txt` holds the precomputed pattern tables (base64 of
zlib-compressed bytes). Python 3 standard library only.
