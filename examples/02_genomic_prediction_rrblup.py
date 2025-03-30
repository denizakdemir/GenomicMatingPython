# examples/02_genomic_prediction_rrblup.py
"""
Example script demonstrating genomic prediction using Ridge Regression BLUP (RR-BLUP).
It loads data, aligns it, and then calculates GEBVs for a specified trait.
"""

import os
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.prediction.rrblup import calculate_rrblup

# --- Configuration ---
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')
TARGET_TRAIT = 'Trait1' # The phenotype column to use for prediction
LAMBDA_RRBLUP = 0.1      # Regularization parameter for RR-BLUP

print("--- Example: Genomic Prediction (RR-BLUP) ---")

# --- 1. Load and Align Data (Similar to example 01) ---
print(f"\n[Step 1] Loading and aligning data...")
try:
    genotypes_df, _ = read_genotype_data(GENOTYPE_PREFIX, format='plink')
    phenotypes = read_phenotype_data(PHENOTYPE_FILE, id_column='ID')

    common_individuals = genotypes_df.index.intersection(phenotypes.index)
    if len(common_individuals) == 0:
        raise ValueError("No common individuals found.")

    genotypes_aligned_df = genotypes_df.loc[common_individuals]
    phenotypes_aligned = phenotypes.loc[common_individuals]
    print(f"  Data loaded and aligned for {len(common_individuals)} individuals.")

    if TARGET_TRAIT not in phenotypes_aligned.columns:
        raise ValueError(f"Target trait '{TARGET_TRAIT}' not found in phenotype columns: {phenotypes_aligned.columns.tolist()}")

except Exception as e:
    print(f"  ERROR during data loading/alignment: {e}")
    exit()

# --- 2. Calculate RR-BLUP ---
print(f"\n[Step 2] Calculating RR-BLUP for trait '{TARGET_TRAIT}' (lambda={LAMBDA_RRBLUP})...")
try:
    # Using only the target trait phenotype
    y_target = phenotypes_aligned[TARGET_TRAIT]

    # Calculate RR-BLUP (X=None means only intercept is fitted as fixed effect)
    fixed_effects, marker_effects, gebvs = calculate_rrblup(
        y=y_target,
        M=genotypes_aligned_df,
        lambda_val=LAMBDA_RRBLUP,
        X=None # Automatically adds intercept
    )
    print("  RR-BLUP calculation successful.")
    print("\n  Fixed Effects (Intercept):")
    print(fixed_effects)
    print("\n  Marker Effects (head):")
    print(marker_effects.head())
    print("\n  Calculated GEBVs (head):")
    print(gebvs.head())

except Exception as e:
    print(f"  ERROR during RR-BLUP calculation: {e}")
    exit()

print("\n--- Example Script Finished ---")
