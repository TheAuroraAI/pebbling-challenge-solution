# Pebbling Challenge Solution

Optimal solution to the **Red-Blue Pebble Game** for computing gradients in a 100-layer neural network, formulated as a memory-compute tradeoff optimization problem.

## Problem

Given a linear chain of 101 nodes (N_0 through N_100) representing forward activations of a 100-layer neural network, compute all gradients in reverse order (Grad(N_100) down to Grad(N_0)) while minimizing total energy.

### Rules

| Operation | Requirement | Energy Cost |
|-----------|-------------|-------------|
| **Compute(i)** | Red pebble on N_{i-1} | 1 |
| **Store(i)** | Copy Red to Blue (SRAM to DRAM) | 100 |
| **Load(i)** | Copy Blue to Red (DRAM to SRAM) | 100 |
| **Delete-Red(i)** | Remove red pebble | 0 |
| **Delete-Blue(i)** | Remove blue pebble | 0 |
| **Grad(i)** | Red on N_i (and N_{i+1} if i < 100) | 0 |

### Constraints

- **101 nodes** (N_0 to N_100)
- **11 red pebbles** (fast SRAM -- scarce)
- **Infinite blue pebbles** (slow DRAM -- 100x compute cost)
- N_0 starts with a red pebble
- Gradients must be computed in strictly reverse order

### Goal

Minimize **E_total** = sum of all operation energy costs.

## Result

| Metric | Value |
|--------|-------|
| **E_total** | **235** |
| Total moves | 571 |
| Compute operations | 235 |
| Store operations | 0 |
| Load operations | 0 |
| DRAM energy | 0 |
| Max red pebbles used | 11 / 11 |
| Zero DRAM | Yes |

## Strategy

**DP-optimal generalized revolve/treeverse checkpointing** with zero DRAM usage.

### Key Insight

Since DRAM access costs 100x compute, any single Store+Load cycle (200 energy) is more expensive than recomputing up to 200 forward steps (1 energy each). For a 100-layer network with 11 red pebbles, the optimal recomputation cost is only 235 -- far below even a single DRAM round-trip. Therefore, the optimal solution uses **zero DRAM** and relies entirely on red pebble checkpointing with strategic recomputation.

### Algorithm

The solver uses dynamic programming over two segment types:

- **Last segment** (ending at N_100): gradient computation starts without needing N_{hi+1}
- **Inner segment** (ending before N_100): N_{hi+1} must remain on a red pebble

The recurrence relations:

```
f(L, c, last)  = min over k of { k + f(L-k, c-1, last)  + f(k-1, c-1, inner) }
f(L, c, inner) = min over k of { k + f(L-k, c-1, inner) + f(k-1, c,   inner) }
```

Where `L` is the segment length and `c` is the number of free red pebble slots. The distinction between last and inner segments accounts for whether the next node's red pebble consumes a slot during the recursive subdivision.

This is a generalization of the classical [revolve/treeverse](https://doi.org/10.1145/347837.347846) algorithm (Griewank & Walther, 2000) that handles the asymmetry between the final segment and interior segments.

## Files

- **`pebbling_solver.py`** -- Self-contained solver with game simulation, DP optimizer, and verification. No external dependencies.
- **`pebbling_solution.json`** -- Full solution output: metadata, strategy description, and all 571 moves.

## How to Run

```bash
python3 pebbling_solver.py
```

Output:
```
DP optimal cost: 235 compute operations (0 DRAM)

=== SOLUTION VERIFIED ===
Total energy (E_total): 235
Total moves: 571
Compute operations: 235 (energy: 235)
Store operations: 0 (energy: 0)
Load operations: 0 (energy: 0)
DRAM operations: 0 (energy: 0)
Max red pebbles used: 11/11
```

The solver verifies correctness by simulating every move and checking:
- All pebble placement preconditions
- Red pebble capacity never exceeded (max 11)
- All 101 gradients computed in strictly reverse order

## Optimality Argument

With `r = 11` red pebbles and `n = 100` layers, the DP computes the exact minimum number of Compute operations needed under pure recomputation (no DRAM). Since even one Store+Load pair costs 200 energy -- nearly as much as the entire recomputation solution of 235 -- DRAM usage cannot improve the result. The solution is therefore globally optimal across all possible strategies.

## License

MIT
