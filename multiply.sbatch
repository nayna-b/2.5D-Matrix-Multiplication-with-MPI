#!/bin/bash
#SBATCH --job-name=multiplyjob
#SBATCH --export=ALL
#SBATCH --nodes=5
#SBATCH --ntasks=72
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --mem-per-cpu=512
#SBATCH --reservation=comp422

# Batch script for running 2.5D Matrix Multiplication experiments across different (P, c) configurations

echo "Loading required environment modules..."
module purge
module use /projects/comp422/modulefiles
module load assignment3
module load gompi/2023b
echo "Environment setup complete."

# Build the executable
echo "Cleaning and compiling the multiply executable..."
make clean EXEC=multiply
make EXEC=multiply
echo "Compilation successful."

EXECUTABLE="./multiply"
NUM_ELEMENTS=7500

# Updated and validated (P, c) configurations
declare -a PAIRS=(
  "1 1"
  "4 1"
  "8 2"
  "9 1"
  "16 1"
  "25 1"
  "27 3"
  "32 2"
  "36 1"
  "64 4"
  "72 2"
)

echo "Starting matrix multiplication runs..."
run_counter=1
for pair in "${PAIRS[@]}"; do
  read -r P C <<< "$pair"
  echo "==================================================="
  echo "[$run_counter] Launching multiply with P=$P processes and c=$C layers..."
  srun -n $P $EXECUTABLE $NUM_ELEMENTS $C
  echo "[$run_counter] Run completed for P=$P, c=$C."
  ((run_counter++))
done

echo "All experiments completed successfully."
