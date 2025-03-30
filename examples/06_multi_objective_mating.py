# examples/06_multi_objective_mating.py
"""
Example script demonstrating multi-objective mate selection using NSGA-II
to find a Pareto front balancing genetic gain (maximization) and
average coancestry (minimization).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt # For plotting the Pareto front
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.prediction.rrblup import calculate_rrblup
from genomic_mating.optimization.multi_objective import solve_multi_objective_mating

# --- Configuration ---
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')
TARGET_TRAIT = 'Trait1'
LAMBDA_RRBLUP = 0.1
NUM_MATINGS_MULTI = 3     # Number of matings per solution
POPULATION_SIZE = 50      # NSGA-II parameter
NUM_GENERATIONS = 50      # NSGA-II parameter
RANDOM_SEED = 123         # For reproducibility

print("--- Example: Multi-Objective Mate Selection (Gain vs. Coancestry) ---")

# --- 1. Prerequisites: Load Data, GRM, EBVs ---
print(f"\n[Step 1] Running prerequisite steps (Load, GRM, EBV)...")
try:
    genotypes_df, _ = read_genotype_data(GENOTYPE_PREFIX, format='plink')
    phenotypes = read_phenotype_data(PHENOTYPE_FILE, id_column='ID')
    common_individuals = genotypes_df.index.intersection(phenotypes.index)
    if len(common_individuals) == 0: raise ValueError("No common individuals.")

    genotypes_aligned_df = genotypes_df.loc[common_individuals]
    phenotypes_aligned = phenotypes.loc[common_individuals]
    candidate_ids = common_individuals.tolist()

    grm = calculate_grm_vanraden1(genotypes_aligned_df)
    y_target = phenotypes_aligned[TARGET_TRAIT]
    _, _, gebvs = calculate_rrblup(
        y=y_target, M=genotypes_aligned_df, lambda_val=LAMBDA_RRBLUP, X=None
    )
    print(f"  Prerequisites calculated for {len(candidate_ids)} candidates.")
    print("  GRM shape:", grm.shape)
    print("  EBVs (head):\n", gebvs.head())

except Exception as e:
    print(f"  ERROR during prerequisite steps: {e}")
    exit()

# --- 2. Perform Multi-Objective Optimization ---
print(f"\n[Step 2] Running NSGA-II for {NUM_GENERATIONS} generations...")
try:
    # Ensure inputs are aligned
    gebvs_aligned = gebvs.loc[candidate_ids]
    grm_aligned = grm.loc[candidate_ids, candidate_ids]

    results = solve_multi_objective_mating(
        candidates=candidate_ids,
        ebvs=gebvs_aligned,
        grm=grm_aligned,
        num_matings=NUM_MATINGS_MULTI,
        population_size=POPULATION_SIZE,
        num_generations=NUM_GENERATIONS,
        seed=RANDOM_SEED,
        verbose=False # Set to True for more solver output
    )

    print(f"  Optimization finished.")
    pareto_solutions = results.get('pareto_front_solutions', [])
    print(f"  Found {len(pareto_solutions)} solutions on the Pareto front.")

    if not pareto_solutions:
        print("  No solutions found on the Pareto front. Try adjusting parameters (e.g., generations, pop size) or check input data.")
    else:
        print("\n  Example Pareto Front Solutions (Gain, Coancestry):")
        for i, sol in enumerate(pareto_solutions[:5]): # Print first 5
            gain, coancestry = sol['objectives']
            print(f"    Sol {i+1}: Gain={gain:.4f}, Coancestry={coancestry:.4f}, Plan={sol['mating_plan']}")

except Exception as e:
    print(f"  ERROR during multi-objective optimization: {e}")
    # import traceback
    # traceback.print_exc()
    pareto_solutions = [] # Ensure it exists for plotting check

# --- 3. Visualize Pareto Front ---
print("\n[Step 3] Visualizing Pareto Front...")
if pareto_solutions:
    try:
        obj_values = np.array([sol['objectives'] for sol in pareto_solutions])
        gain_values = obj_values[:, 0]
        coancestry_values = obj_values[:, 1]

        plt.figure(figsize=(8, 6))
        plt.scatter(coancestry_values, gain_values, c='red', marker='x', label='Pareto Optimal Solutions')
        plt.title('Pareto Front: Genetic Gain vs. Average Coancestry')
        plt.xlabel('Average Coancestry (Minimized)')
        plt.ylabel('Average Genetic Gain (Maximized)')
        plt.grid(True)
        plt.legend()
        # Save the plot instead of showing interactively
        plot_filename = "examples/pareto_front_plot.png"
        plt.savefig(plot_filename)
        print(f"  Pareto front plot saved to '{plot_filename}'")
        # plt.show() # Use savefig in scripts

    except Exception as e:
        print(f"  ERROR plotting Pareto front: {e}")
else:
    print("  Skipping plot as no Pareto front solutions were found.")


print("\n--- Example Script Finished ---")
