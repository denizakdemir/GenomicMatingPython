# examples/04_mate_selection_ocs.py
"""
Example script demonstrating single-objective mate selection using
Optimal Contribution Selection (OCS). It aims to maximize genetic gain
while constraining the average coancestry of the selected parents.
"""

import os
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.prediction.rrblup import calculate_rrblup
from genomic_mating.selection.ocs import optimal_contribution_selection_qp # Correct function name

# --- Configuration ---
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')
TARGET_TRAIT = 'Trait1'
LAMBDA_RRBLUP = 0.1
TARGET_COANCESTRY = 0.1 # Example target for average coancestry constraint

print("--- Example: Mate Selection (Optimal Contribution Selection - OCS) ---")

# --- 1. Load Data, Calculate GRM and EBVs (Prerequisites) ---
print(f"\n[Step 1] Loading data, calculating GRM and EBVs via RR-BLUP...")
try:
    genotypes_df, _ = read_genotype_data(GENOTYPE_PREFIX, format='plink')
    phenotypes = read_phenotype_data(PHENOTYPE_FILE, id_column='ID')

    common_individuals = genotypes_df.index.intersection(phenotypes.index)
    if len(common_individuals) == 0: raise ValueError("No common individuals.")

    genotypes_aligned_df = genotypes_df.loc[common_individuals]
    phenotypes_aligned = phenotypes.loc[common_individuals]
    candidate_ids = common_individuals.tolist()
    print(f"  Data loaded and aligned for {len(candidate_ids)} individuals.")

    if TARGET_TRAIT not in phenotypes_aligned.columns:
        raise ValueError(f"Target trait '{TARGET_TRAIT}' not found.")

    # Calculate GRM
    grm = calculate_grm_vanraden1(genotypes_aligned_df)
    print(f"  GRM calculated: {grm.shape}")

    # Calculate EBVs
    y_target = phenotypes_aligned[TARGET_TRAIT]
    _, _, gebvs = calculate_rrblup(
        y=y_target, M=genotypes_aligned_df, lambda_val=LAMBDA_RRBLUP, X=None
    )
    print(f"  EBVs calculated for {len(gebvs)} individuals.")
    print("  EBVs (head):\n", gebvs.head())

except Exception as e:
    print(f"  ERROR during prerequisite steps: {e}")
    exit()

# --- 2. Perform Optimal Contribution Selection (OCS) ---
print(f"\n[Step 2] Performing OCS with target coancestry <= {TARGET_COANCESTRY}...")
try:
    # Ensure inputs are aligned Series/DataFrame with matching indices
    gebvs_aligned = gebvs.loc[candidate_ids]
    grm_aligned = grm.loc[candidate_ids, candidate_ids] # Define grm_aligned here
    # OCS function uses kinship matrix, not GRM directly (A=2*Kinship)
    # Assuming GRM is equivalent to the additive relationship matrix (A) here.
    # If GRM is kinship, it should be multiplied by 2.
    # For simplicity in this example, we pass GRM as if it were kinship.
    # A more precise implementation might require converting GRM -> Kinship.
    kinship_aligned = grm_aligned # Using GRM as kinship for this example

    # Call the correct function
    contributions = optimal_contribution_selection_qp(
        gebvs_or_index_values=gebvs_aligned,
        kinship=kinship_aligned, # Pass the aligned kinship/GRM
        max_avg_kinship=TARGET_COANCESTRY # Constraint is on average kinship
        # weights=None, # Not needed as GEBVs is a Series
        # max_c=None # No individual contribution limit
    )

    print("  OCS calculation successful.")
    # Calculate expected gain and coancestry based on contributions
    expected_gain = contributions @ gebvs_aligned
    # Expected coancestry = 0.5 * c'Ac = c'Kc (where K is kinship)
    expected_coancestry = contributions @ kinship_aligned @ contributions

    print(f"  Expected Genetic Gain: {expected_gain:.4f}")
    print(f"  Expected Average Kinship (Coancestry): {expected_coancestry:.4f}") # Note: Constraint is on kinship
    print("\n  Optimal Parental Contributions (Top 5):")
    # Filter out zero contributions for display
    non_zero_contributions = contributions[contributions > 1e-6].sort_values(ascending=False)
    print(non_zero_contributions.head())

    # Note: OCS provides contributions, not explicit mating pairs.
    # Further steps (like mate allocation) would be needed to create a mating plan.

except Exception as e:
    print(f"  ERROR during OCS calculation: {e}")
    # Print traceback for more details if needed
    # import traceback
    # traceback.print_exc()

print("\n--- Example Script Finished ---")
