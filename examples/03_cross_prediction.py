# examples/03_cross_prediction.py
"""
Example script demonstrating cross prediction: predicting the mean
and standard deviation of progeny performance based on parental genotypes
and pre-calculated marker effects (e.g., from RR-BLUP).
"""

import os
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.prediction.rrblup import calculate_rrblup
from genomic_mating.cross_prediction.predictors import (
    calculate_mid_parent_value, # Correct function for mean prediction (MPV)
    calculate_progeny_std_dev_markers
)

# --- Configuration ---
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')
TARGET_TRAIT = 'Trait1'
LAMBDA_RRBLUP = 0.1

print("--- Example: Cross Prediction (Mid-Parent Value and Standard Deviation) ---")

# --- 1. Load Data, Calculate GEBVs and Marker Effects (Prerequisites) ---
print(f"\n[Step 1] Loading data, calculating GEBVs and marker effects via RR-BLUP...")
try:
    genotypes_df, marker_map = read_genotype_data(GENOTYPE_PREFIX, format='plink')
    phenotypes = read_phenotype_data(PHENOTYPE_FILE, id_column='ID')

    common_individuals = genotypes_df.index.intersection(phenotypes.index)
    if len(common_individuals) == 0: raise ValueError("No common individuals.")

    genotypes_aligned_df = genotypes_df.loc[common_individuals]
    phenotypes_aligned = phenotypes.loc[common_individuals]
    print(f"  Data loaded and aligned for {len(common_individuals)} individuals.")

    if TARGET_TRAIT not in phenotypes_aligned.columns:
        raise ValueError(f"Target trait '{TARGET_TRAIT}' not found.")

    y_target = phenotypes_aligned[TARGET_TRAIT]
    # Calculate RR-BLUP to get both GEBVs and marker effects
    _, marker_effects, gebvs = calculate_rrblup(
        y=y_target, M=genotypes_aligned_df, lambda_val=LAMBDA_RRBLUP, X=None
    )
    print(f"  GEBVs calculated for {len(gebvs)} individuals.")
    print(f"  Marker effects calculated for {len(marker_effects)} markers.")

except Exception as e:
    print(f"  ERROR during prerequisite steps: {e}")
    exit()

# --- 2. Define Potential Crosses ---
# Let's predict for all possible unique crosses among the aligned individuals
print("\n[Step 2] Defining potential crosses...")
candidate_ids = genotypes_aligned_df.index.tolist()
potential_crosses = []
for i in range(len(candidate_ids)):
    for j in range(i, len(candidate_ids)): # Include self-crosses for demonstration
        potential_crosses.append((candidate_ids[i], candidate_ids[j]))

print(f"  Defined {len(potential_crosses)} potential crosses (including selfs).")
print("  Example crosses:", potential_crosses[:5])

# --- 3. Predict Progeny Mean ---
print("\n[Step 3] Predicting Mid-Parent Value (MPV)...")
try:
    # Ensure GEBVs are aligned with candidate IDs if necessary (should be from RR-BLUP output)
    gebvs_aligned = gebvs.loc[candidate_ids]

    # calculate_mid_parent_value takes the Series of GEBVs and the list of crosses
    mpv_series = calculate_mid_parent_value(
        parental_gebvs=gebvs_aligned,
        cross_list=potential_crosses
    )
    print("  Mid-Parent Value calculation successful.")
    print("  Example predicted MPVs:")
    print(mpv_series.head())

except Exception as e:
    print(f"  ERROR calculating Mid-Parent Values: {e}")
    # Continue to SD calculation if possible

# --- 4. Predict Progeny Standard Deviation ---
print("\n[Step 4] Predicting progeny standard deviation...")
try:
        # calculate_progeny_std_dev_markers requires parental genotypes and marker effects
    # It does NOT require allele frequencies directly, it calculates segregation variance internally
    progeny_sds_series = calculate_progeny_std_dev_markers(
        parental_markers=genotypes_aligned_df, # Pass the DataFrame
        marker_effects=marker_effects,         # Pass the Series
        cross_list=potential_crosses           # Pass the list of tuples
    )
    print("  Progeny standard deviation calculation successful.")
    print("  Example predicted standard deviations:")
    print(progeny_sds_series.head())

except Exception as e:
    print(f"  ERROR calculating progeny standard deviations: {e}")

print("\n--- Example Script Finished ---")
