# debug_vignette_03.py
import numpy as np
import pandas as pd
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.selection.ocs import optimal_contribution_selection_qp
from genomic_mating.selection.mate_allocation import random_mate_allocation
import os
import warnings
import traceback

print("--- Starting Debug Script for Vignette 03 ---")

# --- Simulate Data ---
np.random.seed(123) # for reproducibility
n_individuals = 50
n_markers = 100

print(f"Simulating data for {n_individuals} individuals and {n_markers} markers...")

# Simulate genotypes (0, 1, 2)
genotypes_np = np.random.randint(0, 3, size=(n_individuals, n_markers))
individual_ids = [f"SimInd_{i+1}" for i in range(n_individuals)]
marker_ids = [f"M_{j+1}" for j in range(n_markers)]
genotypes_df = pd.DataFrame(genotypes_np, index=individual_ids, columns=marker_ids)
print(f"Simulated genotypes shape: {genotypes_df.shape}")

# Calculate GRM (using DataFrame)
print("Calculating GRM...")
grm = calculate_grm_vanraden1(genotypes_df)
print(f"Calculated GRM shape: {grm.shape}")

# Calculate Kinship
kinship_matrix = grm / 2.0
print("Kinship Matrix (GRM/2) calculated.")

# Simulate EBVs
print("Simulating EBVs...")
np.random.seed(456) # Use different seed for EBVs
ebvs = np.random.normal(loc=10, scale=2, size=n_individuals)
ebv_series = pd.Series(ebvs, index=individual_ids, name='EBV')
print("Simulated EBVs (head):\n", ebv_series.head())

# --- OCS Optimization ---
max_avg_kinship_target = 0.1 # Relaxed target
print(f"\nTarget Max Avg Kinship: {max_avg_kinship_target:.6f}")

optimal_contributions_series = None
ocs_succeeded = False

try:
    print("Running OCS optimization...")
    optimal_contributions_series = optimal_contribution_selection_qp(
        gebvs_or_index_values=ebv_series,
        kinship=kinship_matrix,
        max_avg_kinship=max_avg_kinship_target
    )
    print("OCS optimization finished.")

    if optimal_contributions_series is None or optimal_contributions_series.isnull().any():
        print("\nWarning: OCS optimization resulted in None or NaN contributions.")
        print(optimal_contributions_series)
        ocs_succeeded = False
    elif not np.isclose(optimal_contributions_series.sum(), 1.0):
         print(f"\nWarning: OCS contributions sum ({optimal_contributions_series.sum():.6f}) is not 1. Renormalizing.")
         optimal_contributions_series /= optimal_contributions_series.sum()
         ocs_succeeded = True # Consider renormalized as success for allocation attempt
    else:
        ocs_succeeded = True
        
    if ocs_succeeded:
         print("\nOCS Optimization Results (Optimal Contributions):\n", optimal_contributions_series[optimal_contributions_series > 1e-6].sort_values(ascending=False).head(10))
         # Verification
         contrib_aligned, grm_aligned = optimal_contributions_series.align(grm, join='inner', copy=False)
         if not contrib_aligned.empty and not contrib_aligned.isnull().any():
             grm_subset = grm_aligned.loc[contrib_aligned.index, contrib_aligned.index].values
             achieved_avg_kinship = 0.5 * contrib_aligned.values @ grm_subset @ contrib_aligned.values
             print(f"Achieved Avg Kinship:   {achieved_avg_kinship:.6f}")

except Exception as e:
    print(f"\nERROR during OCS optimization: {e}")
    traceback.print_exc()
    ocs_succeeded = False

# --- Mate Allocation ---
if ocs_succeeded and optimal_contributions_series is not None:
    num_matings = 50
    allow_selfing_allocation = False
    print(f"\nAttempting to allocate {num_matings} matings (allow_selfing={allow_selfing_allocation})...")
    
    try:
        valid_contributions = optimal_contributions_series.dropna()
        valid_contributions = valid_contributions[valid_contributions > 1e-9]
        
        if valid_contributions.empty:
             print("Error: No valid positive contributions found. Cannot allocate.")
        elif not allow_selfing_allocation and len(valid_contributions) < 2:
             print("Error: Fewer than 2 parents with positive contributions for non-selfed allocation.")
        else:
            if not np.isclose(valid_contributions.sum(), 1.0):
                 print(f"Warning: Renormalizing valid contributions (Sum={valid_contributions.sum():.6f}) for allocation.")
                 valid_contributions /= valid_contributions.sum()

            if valid_contributions.empty or (not allow_selfing_allocation and len(valid_contributions) < 2):
                 print("Error: Still invalid contributions after potential renormalization.")
            else:
                 print("Using contributions for allocation:\n", valid_contributions)
                 mating_list = random_mate_allocation(
                     contributions=valid_contributions,
                     n_crosses=num_matings,
                     allow_selfing=allow_selfing_allocation
                 )
                 print("\nGenerated Mating List (Top 10):\n", pd.DataFrame(mating_list, columns=['Parent1', 'Parent2']).head(10))

    except Exception as e:
        print(f"\nERROR during mate allocation: {e}")
        traceback.print_exc()
else:
    print("\nSkipping mate allocation due to OCS failure or invalid results.")

print("--- Debug Script Finished ---")
