#!/usr/bin/env python3
"""
Optimal solver for the Fiduciary Pebbling Challenge.
Red-Blue Pebble Game for 100-layer NN gradient computation.

Parameters:
- 101 nodes (N_0 to N_100)
- r = 11 red pebbles (SRAM)
- b = infinite blue pebbles (DRAM)
- Compute(i): 1 energy, requires Red on N_{i-1}, places Red on N_i
- Store(i): 100 energy, copies Red→Blue
- Load(i): 100 energy, copies Blue→Red
- Delete-Red(i): 0 energy
- Delete-Blue(i): 0 energy
- Win: Gradient computed for N_100 → N_0 (in reverse order)
- Grad(N_i): requires Red on N_i and N_{i+1} (N_100 only needs itself)

Strategy: Use DP-optimal checkpoint placement (generalized revolve).
Key insight: DRAM costs 100x compute, so optimal solution uses ZERO DRAM.
All recomputation via red pebbles only.
"""

import functools
import json
from typing import List, Set


class PebblingGame:
    def __init__(self, n: int = 100, max_red: int = 11):
        self.n = n
        self.max_red = max_red
        self.red: Set[int] = {0}  # N_0 starts with red pebble
        self.blue: Set[int] = set()
        self.moves: List[str] = []
        self.energy: int = 0
        self.gradients_done: Set[int] = set()
        self.compute_count = 0
        self.store_count = 0
        self.load_count = 0
        self.max_red_used = 1

    def _track_red(self):
        self.max_red_used = max(self.max_red_used, len(self.red))

    def compute(self, i: int):
        assert 1 <= i <= self.n, f"Compute({i}): out of range"
        assert (i - 1) in self.red, f"Compute({i}): N_{i-1} has no red pebble"
        if i not in self.red:
            assert len(self.red) < self.max_red, \
                f"Compute({i}): no free red slot ({len(self.red)}/{self.max_red} used: {sorted(self.red)})"
        self.red.add(i)
        self.moves.append(f"Compute({i})")
        self.energy += 1
        self.compute_count += 1
        self._track_red()

    def store(self, i: int):
        assert i in self.red, f"Store({i}): no red pebble"
        self.blue.add(i)
        self.moves.append(f"Store({i})")
        self.energy += 100
        self.store_count += 1

    def load(self, i: int):
        assert i in self.blue, f"Load({i}): no blue pebble"
        if i not in self.red:
            assert len(self.red) < self.max_red, \
                f"Load({i}): no free red slot ({len(self.red)}/{self.max_red} used)"
        self.red.add(i)
        self.moves.append(f"Load({i})")
        self.energy += 100
        self.load_count += 1
        self._track_red()

    def delete_red(self, i: int):
        assert i in self.red, f"Delete-Red({i}): no red pebble"
        self.red.discard(i)
        self.moves.append(f"Delete-Red({i})")

    def delete_blue(self, i: int):
        assert i in self.blue, f"Delete-Blue({i}): no blue pebble"
        self.blue.discard(i)
        self.moves.append(f"Delete-Blue({i})")

    def grad(self, i: int):
        """Compute gradient for node i."""
        if i == self.n:
            assert i in self.red, f"Grad({i}): N_{i} has no red pebble"
        else:
            assert i in self.red and (i + 1) in self.red, \
                f"Grad({i}): need Red on N_{i} and N_{i+1}, have red={sorted(self.red)}"
        # Verify reverse order: all higher gradients must be done
        for j in range(i + 1, self.n + 1):
            assert j in self.gradients_done, f"Grad({i}): Grad({j}) not yet done"
        self.gradients_done.add(i)
        self.moves.append(f"Grad({i})")

    def free_slots(self) -> int:
        return self.max_red - len(self.red)

    def verify(self) -> bool:
        for i in range(self.n + 1):
            assert i in self.gradients_done, f"Gradient for N_{i} not computed!"
        return True

    def summary(self) -> str:
        lines = [
            f"Total energy (E_total): {self.energy}",
            f"Total moves: {len(self.moves)}",
            f"Compute operations: {self.compute_count} (energy: {self.compute_count})",
            f"Store operations: {self.store_count} (energy: {self.store_count * 100})",
            f"Load operations: {self.load_count} (energy: {self.load_count * 100})",
            f"DRAM operations: {self.store_count + self.load_count} (energy: {(self.store_count + self.load_count) * 100})",
            f"Max red pebbles used: {self.max_red_used}/{self.max_red}",
        ]
        return "\n".join(lines)


# DP-optimal checkpoint placement
# Two segment types: 'last' (hi=n, no hi+1) and 'inner' (hi<n, hi+1 exists)
# f(L, c, is_last) = min total Compute operations for segment of length L
#                     with c free red pebble slots
@functools.cache
def dp_cost(L: int, c: int, is_last: bool):
    """Returns (min_cost, optimal_split_k)."""
    if L <= 0:
        return (0, 0)
    if c <= 0:
        return (10**9, 0)
    if L <= c:
        return (L, L)  # base case: fit everything in memory
    best = 10**9
    best_k = 1
    for k in range(1, L):
        # First sub-call: [cp, hi], length L-k, c-1 free slots, same type as outer
        first = dp_cost(L - k, c - 1, is_last)[0]
        # Second sub-call: [lo, cp-1], length k-1, inner type (hi+1=cp always exists)
        if is_last:
            second = dp_cost(k - 1, c - 1, False)[0]
        else:
            second = dp_cost(k - 1, c, False)[0]
        cost = k + first + second
        if cost < best:
            best = cost
            best_k = k
    return (best, best_k)


def solve(game: PebblingGame):
    """Solve using DP-optimal checkpoint placement."""
    n = game.n

    def process(lo: int, hi: int, is_last: bool):
        """
        Process segment [lo, hi]: forward compute, then gradients backward.

        Pre: Red on lo. If hi < n: Red on hi+1 and Grad(hi+1..n) done.
        Post: Grad(lo..hi) done. Red on lo kept. Red on hi+1 freed (if existed).
        """
        length = hi - lo

        if length == 0:
            # Single node: just compute its gradient
            game.grad(lo)
            if lo < n and (lo + 1) in game.red:
                game.delete_red(lo + 1)
            return

        avail = game.free_slots()

        if length <= avail:
            # Base case: enough room to compute and store everything
            for i in range(lo + 1, hi + 1):
                game.compute(i)
            # Gradients backward
            for i in range(hi, lo - 1, -1):
                game.grad(i)
                if i == hi and hi < n and (hi + 1) in game.red:
                    game.delete_red(hi + 1)
                elif i < hi and (i + 1) in game.red:
                    game.delete_red(i + 1)
            if (lo + 1) in game.red:
                game.delete_red(lo + 1)
            return

        # Use DP-optimal split
        _, k = dp_cost(length, avail, is_last)
        cp = lo + k

        # Forward from lo to cp, deleting intermediates
        for i in range(lo + 1, cp + 1):
            game.compute(i)
            if i > lo + 1:
                game.delete_red(i - 1)
        # Now: Red on lo and cp

        # Recursively process [cp, hi] (same type as outer)
        process(cp, hi, is_last)
        # After: Grad(cp..hi) done. Red on cp kept. hi+1 freed.

        # Process [lo, cp-1] with cp as hi+1 (always inner type)
        process(lo, cp - 1, False)
        # After: Grad(lo..cp-1) done. Red on lo. cp freed.

    process(0, n, True)
    return game


def main():
    # Print DP analysis
    opt_cost = dp_cost(100, 10, True)[0]
    print(f"DP optimal cost: {opt_cost} compute operations (0 DRAM)")
    print()

    # Solve
    game = PebblingGame(n=100, max_red=11)
    solve(game)
    game.verify()

    print("=== SOLUTION VERIFIED ===")
    print(game.summary())
    print()

    # Brief move sequence summary
    print(f"Move sequence: {len(game.moves)} moves total")
    print(f"First 20 moves:")
    for i, move in enumerate(game.moves[:20]):
        print(f"  {i+1}. {move}")
    print(f"  ...")
    print(f"Last 20 moves:")
    for i, move in enumerate(game.moves[-20:], len(game.moves) - 19):
        print(f"  {i}. {move}")

    # Export full solution
    solution = {
        "problem": {
            "nodes": 101,
            "red_pebbles": 11,
            "blue_pebbles": "infinite",
            "compute_cost": 1,
            "store_cost": 100,
            "load_cost": 100,
            "delete_cost": 0,
        },
        "result": {
            "total_energy": game.energy,
            "total_moves": len(game.moves),
            "compute_operations": game.compute_count,
            "store_operations": game.store_count,
            "load_operations": game.load_count,
            "dram_energy": (game.store_count + game.load_count) * 100,
            "compute_energy": game.compute_count,
            "max_red_pebbles_used": game.max_red_used,
            "zero_dram": game.store_count == 0 and game.load_count == 0,
        },
        "strategy": (
            "DP-optimal generalized revolve/treeverse checkpointing. "
            "DRAM access (100x compute cost) makes any Store/Load suboptimal vs recomputation. "
            "Solution uses ZERO DRAM — all memory management through red pebble checkpointing. "
            "Checkpoint positions computed via dynamic programming over segment type "
            "(last-segment vs inner-segment), optimizing the recurrence: "
            "f(L,c,last) = min_k { k + f(L-k, c-1, last) + f(k-1, c-1, inner) }; "
            "f(L,c,inner) = min_k { k + f(L-k, c-1, inner) + f(k-1, c, inner) }."
        ),
        "moves": game.moves,
    }

    with open("/opt/autonomous-ai/pebbling_solution.json", "w") as f:
        json.dump(solution, f, indent=2)

    print(f"\nSolution saved to pebbling_solution.json")
    return game


if __name__ == "__main__":
    main()
