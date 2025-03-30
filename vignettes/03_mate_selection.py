#!/usr/bin/env python
# coding: utf-8

# # Vignette 3: Mate Selection and Allocation using OCS
# 
# This notebook demonstrates how to perform mate selection and allocation using Optimal Contribution Selection (OCS) with the `genomic-mating` package. OCS aims to maximize genetic gain while constraining the rate of inbreeding.
# 
# The workflow includes:
# 1. **Simulating** genotype data and calculating the GRM/Kinship.
# 2. Simulating Estimated Breeding Values (EBVs).
# 3. Defining the OCS problem (objective function and constraints).
# 4. Running the OCS optimization.
# 5. Allocating matings based on optimal contributions.

# In[6]:


# Import necessary libraries
import numpy as np
import pandas as pd
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.selection.ocs import optimal_contribution_selection_qp
from genomic_mating.selection.mate_allocation import random_mate_allocation
import os
import warnings
import traceback


# ## 1. Simulate Data and Calculate Kinship
# 
# Simulating data as the small test dataset causes issues with OCS.

# In[7]:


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

# The OCS function expects kinship, which is GRM/2
kinship_matrix = grm / 2.0
print("\nKinship Matrix (GRM/2) calculated.")


# ## 2. Obtain Estimated Breeding Values (EBVs)
# 
# Simulating EBVs for the simulated individuals.

# In[8]:


# Simulate EBVs for demonstration
np.random.seed(456) # Use different seed for EBVs
ebvs = np.random.normal(loc=10, scale=2, size=n_individuals)
ebv_series = pd.Series(ebvs, index=individual_ids, name='EBV')

print("\nSimulated EBVs (head):")
print(ebv_series.head())


# ## 3. Define and Run OCS Optimization
# 
# Set up the OCS problem using the simulated data.

# In[9]:


# Define OCS parameters
max_avg_kinship_target = 0.1 # Relaxed target for average kinship
print(f"\nTarget Max Avg Kinship: {max_avg_kinship_target:.6f}")

optimal_contributions_series = None # Initialize
ocs_succeeded = False

try:
    print("Running OCS optimization...")
    optimal_contributions_series = optimal_contribution_selection_qp(
        gebvs_or_index_values=ebv_series, # Pass the EBV Series
        kinship=kinship_matrix,          # Pass the Kinship DataFrame
        max_avg_kinship=max_avg_kinship_target
    )
    print("OCS optimization finished.")

    # Check for NaNs in the result
    if optimal_contributions_series is None:
        print("\nERROR: OCS function returned None.")
        ocs_succeeded = False
    elif optimal_contributions_series.isnull().any():
        print("\nWarning: OCS optimization resulted in NaN contributions.")
        print(optimal_contributions_series)
        ocs_succeeded = False # Treat NaN result as failure for allocation
    elif not np.isclose(optimal_contributions_series.sum(), 1.0):
        print(f"\nWarning: OCS contributions do not sum to 1 (Sum={optimal_contributions_series.sum():.6f}). Renormalizing.")
        optimal_contributions_series = optimal_contributions_series / optimal_contributions_series.sum()
        # Check again after renormalization
        if optimal_contributions_series.isnull().any():
             print("\nWarning: NaN contributions after renormalization.")
             ocs_succeeded = False
        else: 
             print("\nOCS Optimization Results (Renormalized Contributions):")
             print(optimal_contributions_series[optimal_contributions_series > 1e-6].sort_values(ascending=False).head(10))
             ocs_succeeded = True
    else:
        print("\nOCS Optimization Results (Optimal Contributions):")
        # Filter out very small contributions for display
        print(optimal_contributions_series[optimal_contributions_series > 1e-6].sort_values(ascending=False).head(10))
        ocs_succeeded = True

    # Verify the achieved average kinship if OCS seemed successful
    if ocs_succeeded:
        print("\nVerifying achieved kinship...")
        # Align contributions with the GRM used for verification
        contrib_aligned, grm_aligned = optimal_contributions_series.align(grm, join='inner', copy=False)
        if not contrib_aligned.empty and not contrib_aligned.isnull().any():
            try:
                 # Ensure alignment before matrix multiplication
                 grm_subset = grm_aligned.loc[contrib_aligned.index, contrib_aligned.index].values
                 achieved_avg_kinship = 0.5 * contrib_aligned.values @ grm_subset @ contrib_aligned.values
                 print(f"Achieved Avg Kinship:   {achieved_avg_kinship:.6f}")
            except Exception as ke:
                 print(f"Error during kinship verification calculation: {ke}")
                 traceback.print_exc()
        else:
            print("Could not verify achieved kinship due to alignment issues or NaN contributions.")

except Exception as e:
    print(f"\nERROR during OCS optimization: {e}")
    traceback.print_exc()
    ocs_succeeded = False


# ## 4. Allocate Matings
# 
# Once optimal contributions are determined, specific matings need to be allocated to achieve these contributions. This step uses random sampling based on the calculated contributions.

# In[10]:


if ocs_succeeded and optimal_contributions_series is not None:
    # Define mating allocation parameters
    num_matings = 50 # Total number of matings to perform
    allow_selfing_allocation = False # Typically avoid selfing
    print(f"\nAttempting to allocate {num_matings} matings (allow_selfing={allow_selfing_allocation})...")
    print("Using contributions:")
    print(optimal_contributions_series[optimal_contributions_series > 1e-9]) # Show contributions being used

    # Use random_mate_allocation to generate pairs based on OCS contributions.
    try:
        # Ensure contributions are valid before passing
        valid_contributions = optimal_contributions_series.dropna()
        valid_contributions = valid_contributions[valid_contributions > 1e-9] # Filter negligible contributions
        
        if valid_contributions.empty:
             print("Error: No valid positive contributions found after filtering. Cannot allocate mates.")
        # Check if enough parents for non-selfing allocation
        elif not allow_selfing_allocation and len(valid_contributions) < 2:
             print("Error: Fewer than 2 parents with positive contributions. Cannot perform non-selfed allocation.")
        elif not np.isclose(valid_contributions.sum(), 1.0):
             print(f"Warning: Valid contributions sum to {valid_contributions.sum():.6f}, not 1.0. Renormalizing for allocation.")
             valid_contributions = valid_contributions / valid_contributions.sum()
             
             # Check again after renormalization
             if valid_contributions.empty or not np.isclose(valid_contributions.sum(), 1.0):
                  print("Error: Renormalization failed or resulted in empty contributions. Skipping allocation.")
             elif not allow_selfing_allocation and len(valid_contributions) < 2:
                  print("Error: Fewer than 2 parents after renormalization. Cannot perform non-selfed allocation.")
             else:
                  print("Renormalized contributions for allocation:")
                  print(valid_contributions)
                  mating_list = random_mate_allocation(
                      contributions=valid_contributions,
                      n_crosses=num_matings,
                      allow_selfing=allow_selfing_allocation
                  )
                  print("\nGenerated Mating List using Random Allocation based on OCS (Top 10):")
                  mating_df = pd.DataFrame(mating_list, columns=['Parent1', 'Parent2'])
                  print(mating_df.head(10))
        else:
            # Contributions are valid and sum to 1
            mating_list = random_mate_allocation(
                contributions=valid_contributions,
                n_crosses=num_matings,
                allow_selfing=allow_selfing_allocation
            )
            print("\nGenerated Mating List using Random Allocation based on OCS (Top 10):")
            mating_df = pd.DataFrame(mating_list, columns=['Parent1', 'Parent2'])
            print(mating_df.head(10))

    except ValueError as ve:
        print(f"\nValueError during mate allocation: {ve}")
        print("This might happen if constraints (like no selfing) cannot be met with the contribution distribution.")
        traceback.print_exc()
    except Exception as e:
        print(f"\nERROR during mate allocation: {e}")
        traceback.print_exc()
else:
    print("\nSkipping mate allocation due to OCS failure or NaN/invalid results.")


# This vignette outlines the use of OCS for balancing genetic gain and diversity using simulated data.
