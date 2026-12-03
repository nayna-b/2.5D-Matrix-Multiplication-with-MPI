# 2.5D Matrix Multiplication with MPI

A communication-avoiding 2.5D matrix multiplication, written in C++ with MPI.
COMP 534 (Parallel Computing), Assignment 3, Rice University.

## Overview

The 2.5D algorithm arranges the processes in a 3D grid of size
`√(P/c) × √(P/c) × c`. Each of the `c` layers keeps a copy of the input blocks
and handles `1/c` of the Cannon-style shift rounds. Using `c` times more memory
cuts the communication per process by about `√c` compared with 2D Cannon's
algorithm. With `c = 1` it is the same as Cannon's algorithm.

### How it works (`multiply.cpp`)
1. **Process grid**: `MPI_Cart_create` builds a 3D periodic grid. `MPI_Cart_sub` makes an
   XY communicator for each layer and a Z communicator for each column.
2. **Distribution**: rank 0 makes random `A` and `B` matrices. `MPI_Scatter` hands out the
   blocks across the front layer, and `MPI_Bcast` copies them along Z to the other layers.
3. **Initial skew**: each layer shifts its `A` and `B` blocks by its own offset
   (`MPI_Sendrecv_replace`), so the layers start at different points of the Cannon schedule.
4. **Shift and multiply**: each layer does `√(P/c)/c` rounds of block multiply and
   shift along the X and Y axes.
5. **Reduce and gather**: `MPI_Reduce` adds up the partial `C` blocks along Z, and
   `MPI_Gather` collects the result on rank 0.

### Requirements on the inputs
- `√(P/c³)` must be a whole number
- `matrix_size` must split evenly into `√(P/c)` blocks along each side

## Building

```bash
source environment.sh
make            # builds multiply, multiply-debug, multiply-trace
```

| Target | Description |
|---|---|
| `multiply` | Optimized build (`-O2`) |
| `multiply-debug` | Debug build (`-O0 -g`) |
| `multiply-trace` | MPE-instrumented build for Jumpshot traces |

## Running

```bash
srun -n <P> ./multiply <matrix_size> <c>
# e.g.
srun -n 64 ./multiply 7500 4
```

Batch experiments across all (P, c) settings:
```bash
sbatch multiply.sbatch
```

Profiling:
```bash
make jumpshot   # record an MPE trace -> multiply.clog2
make view       # open the trace in Jumpshot
make run-hpc    # profile with HPCToolkit
```

## Results

Matrix size 7500 × 7500, on the Rice NOTS cluster (5 nodes, OpenMPI 4.1.6):

| P  | c | Time (s) | Speedup |
|----|---|---------:|--------:|
| 1  | 1 | 407.59 | 1.00× |
| 4  | 1 | 103.85 | 3.92× |
| 8  | 2 | 52.14  | 7.82× |
| 9  | 1 | 47.51  | 8.58× |
| 16 | 1 | 29.31  | 13.91× |
| 25 | 1 | 22.99  | 17.73× |
| 27 | 3 | 20.69  | 19.70× |
| 32 | 2 | 21.81  | 18.68× |
| 36 | 1 | 19.73  | 20.66× |
| 64 | 4 | 17.97  | 22.68× |
| 72 | 2 | 18.63  | 21.88× |

The fastest run was P = 64 with c = 4, about 22.7× faster than one process.
For the full analysis, see [`PROJECT REPORT_A3.pdf`](PROJECT%20REPORT_A3.pdf).

## Files

| File | Purpose |
|---|---|
| `multiply.cpp` | 2.5D matrix multiplication |
| `Makefile` | Build, run, trace and profiling targets |
| `multiply.sbatch` | Slurm script that runs all (P, c) settings |
| `slurm-8953778.out` | Output from the batch run above |
| `environment.sh` | Loads the cluster modules |
| `interactive.sh`, `reservation.sh`, `any.sh`, `scavenge.sh` | Helpers for interactive Slurm sessions |
| `PROJECT REPORT_A3.pdf` | Project report |
