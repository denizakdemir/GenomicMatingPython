# examples/05_mate_allocation.py
"""
Example script demonstrating mate allocation based on pre-calculated
parental contributions (e.g., from OCS). It uses the
`allocate_mates_min_coancestry` function to generate a mating plan
that aims to minimize the average coancestry of the resulting crosses,
given the desired number of matings and contributions.
"""

import os
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.prediction.rrblup import calculate_rrblup
from genomic_mating.selection.ocs import optimal_contribution_selection_qp # Correct function name
from genomic_mating.selection.mate_allocation import allocate_mates_min_kinship

# --- Configuration ---
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')
TARGET_TRAIT = 'Trait1'
LAMBDA_RRBLUP = 0.1
TARGET_COANCESTRY_OCS = 0.1 # Target for OCS step
NUM_MATINGS_ALLOC = 3       # Desired number of matings in the final plan (max possible is 3)

print("--- Example: Mate Allocation (Minimizing Coancestry) ---")

# --- 1. Prerequisites: Load Data, GRM, EBVs, OCS Contributions ---
print(f"\n[Step 1] Running prerequisite steps (Load, GRM, EBV, OCS)...")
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

    # Run OCS to get contributions
    gebvs_aligned = gebvs.loc[candidate_ids]
    grm_aligned = grm.loc[candidate_ids, candidate_ids]
    # Use GRM as kinship for OCS input in this example
    kinship_aligned_ocs = grm_aligned
    contributions = optimal_contribution_selection_qp(
        gebvs_or_index_values=gebvs_aligned,
        kinship=kinship_aligned_ocs,
        max_avg_kinship=TARGET_COANCESTRY_OCS
    )
    print(f"  Prerequisites calculated. Got contributions for {len(contributions)} candidates.")
    print("  OCS Contributions (head):\n", contributions.head())

except Exception as e:
    print(f"  ERROR during prerequisite steps: {e}")
    exit()

# --- 2. Perform Mate Allocation ---
print(f"\n[Step 2] Allocating {NUM_MATINGS_ALLOC} matings based on contributions...")
try:
    # Ensure contributions and GRM are aligned
    # Ensure GRM is aligned (contributions are not directly used by min_kinship)
    grm_alloc = grm.loc[candidate_ids, candidate_ids]

    # Call the correct function with appropriate arguments
    mating_list = allocate_mates_min_kinship(
        selected_parents=candidate_ids,
        kinship=grm_alloc,
        n_crosses=NUM_MATINGS_ALLOC
        # max_crosses_per_parent can be added here if needed
    )

    # Convert the list of tuples to a DataFrame
    mating_plan_df = pd.DataFrame(mating_list, columns=['Parent1', 'Parent2'])

    print("  Mate allocation successful.")
    print(f"\n  Generated Mating Plan (Top {NUM_MATINGS_ALLOC}):")
    print(mating_plan_df)

    # Optional: Calculate average coancestry of the generated plan
    avg_plan_coancestry = 0
    if not mating_plan_df.empty:
        for _, row in mating_plan_df.iterrows():
            avg_plan_coancestry += grm_alloc.loc[row['Parent1'], row['Parent2']]
        avg_plan_coancestry /= len(mating_plan_df)
        print(f"\n  Average Coancestry of the allocated plan: {avg_plan_coancestry:.4f}")

except Exception as e:
    print(f"  ERROR during mate allocation: {e}")
    # import traceback
    # traceback.print_exc()

print("\n--- Example Script Finished ---")
