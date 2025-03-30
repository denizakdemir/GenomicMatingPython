#!/usr/bin/env python
# coding: utf-8

# # Vignette 1: Basic Genomic Mating Workflow
#
# This notebook demonstrates a basic workflow using the `genomic-mating` package, including:
# 1. Loading genotype and phenotype data.
# 2. Calculating the Genomic Relationship Matrix (GRM).
# 3. Performing GBLUP calculations (estimating fixed effects and GEBVs) on the full dataset.

# In[16]:


# Import necessary libraries
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.prediction.gblup import calculate_gblup # Import the function
from numpy.linalg import inv, solve, pinv, cond # Import necessary numpy functions
import os


# ## 1. Load Data
#
# We'll use the example data provided in the `tests/data` directory.

# In[17]:


# Define file paths (adjust if running from a different directory)
genotype_prefix = os.path.join('tests', 'data', 'genotypes') # Corrected path from project root
phenotype_file = os.path.join('tests', 'data', 'phenotypes.csv') # Corrected path from project root

# Load genotypes (using PLINK format)
# The read_genotype_data function returns genotypes (samples x markers) and marker_map
# We need to extract individuals from the genotype index and markers from the marker_map index
genotypes_df, marker_map = read_genotype_data(genotype_prefix, format='plink')
genotypes = genotypes_df.values # Get numpy array
individuals = genotypes_df.index.to_numpy() # Get individual IDs
markers = marker_map.index.to_numpy() # Get marker IDs
print(f"Loaded genotypes for {genotypes.shape[0]} individuals and {genotypes.shape[1]} markers.")
print("Genotype matrix shape:", genotypes.shape)
print("Individuals:", individuals[:5]) # Show first 5

# Load phenotypes
# Assuming the ID column in phenotypes.csv is named 'ID'
phenotypes = read_phenotype_data(phenotype_file, id_column='ID')
print(f"\nLoaded phenotypes for {phenotypes.shape[0]} individuals.")
print(phenotypes.head())


# ## 2. Align Data and Calculate GRM
#
# Ensure that the individuals in the genotype and phenotype data match and are in the same order. Then, calculate the GRM.

# In[18]:


# Align data: Keep only individuals present in both datasets
common_individuals = np.intersect1d(individuals, phenotypes.index)

# Align genotypes DataFrame using .loc (samples x markers)
genotypes_aligned_df = genotypes_df.loc[common_individuals]

# Align phenotypes DataFrame
phenotypes_aligned = phenotypes.loc[common_individuals]

individuals_aligned = common_individuals # Keep track of aligned individual IDs

print(f"\nAligned data for {len(individuals_aligned)} individuals.")

# Calculate GRM (Method 1: VanRaden, 2008) using the DataFrame
grm = calculate_grm_vanraden1(genotypes_aligned_df)
print("Calculated GRM shape:", grm.shape)


# ## 3. Perform GBLUP Calculations
#
# Estimate fixed effects and GEBVs using the full aligned dataset.

# In[19]:


# Prepare data for GBLUP calculation using the full aligned dataset
y_full = phenotypes_aligned['Trait1'].values
X_full = np.ones((len(individuals_aligned), 1)) # Simple intercept model
grm_full = grm # Use the full GRM calculated earlier

print(f"\nUsing full dataset size: {len(y_full)}")

# --- GBLUP Calculation ---
# calculate_gblup requires var_g and var_e. We'll assume h2=0.5 for demonstration.
var_p_full = np.var(y_full)
assumed_h2 = 0.5
var_g_assumed = var_p_full * assumed_h2
var_e_assumed = var_p_full * (1 - assumed_h2)

# Ensure variances are positive
var_g_assumed = max(var_g_assumed, 1e-6)
var_e_assumed = max(var_e_assumed, 1e-6)

print(f"\nAssumed variance components (h2={assumed_h2}):")
print(f"  Genetic variance (sigma_g^2): {var_g_assumed:.4f}")
print(f"  Residual variance (sigma_e^2): {var_e_assumed:.4f}")

# Calculate lambda needed for beta_hat calculation
lambda_ = var_e_assumed / var_g_assumed if var_g_assumed > 0 else np.inf
lambda_ = max(lambda_, 1e-9) # Ensure lambda is positive and not excessively small

# Calculate beta_hat (fixed effects) using full data
# Mirroring logic from calculate_gblup function for demonstration
n_full = len(y_full)
grm_full_np = grm_full.values
M_full = grm_full_np + np.eye(n_full) * lambda_
try:
    # Check condition number before inverting
    cond_num = cond(M_full)
    print(f"Condition number of (GRM + lambda*I): {cond_num:.2e}")
    if cond_num > 1e8: # Threshold for potential instability
        print("Warning: Matrix is ill-conditioned. Using pseudo-inverse for M_inv.")
        M_full_inv = pinv(M_full)
    else:
        M_full_inv = inv(M_full)
except np.linalg.LinAlgError:
    print("Warning: Matrix inversion failed. Using pseudo-inverse for M_inv.")
    M_full_inv = pinv(M_full)

X_M_inv_full = X_full.T @ M_full_inv
X_M_inv_X_full = X_M_inv_full @ X_full
X_M_inv_y_full = X_M_inv_full @ y_full
try:
    # Check condition number before solving
    cond_num_solve = cond(X_M_inv_X_full)
    print(f"Condition number of (X'M_inv*X): {cond_num_solve:.2e}")
    if cond_num_solve > 1e8:
        print("Warning: System for beta_hat is ill-conditioned. Using pseudo-inverse.")
        beta_hat = pinv(X_M_inv_X_full) @ X_M_inv_y_full
    else:
        beta_hat = solve(X_M_inv_X_full, X_M_inv_y_full)
except np.linalg.LinAlgError:
    print("Warning: Solving for beta_hat failed. Using pseudo-inverse.")
    beta_hat = pinv(X_M_inv_X_full) @ X_M_inv_y_full

print(f"Estimated fixed effects (beta_hat): {beta_hat}")

# Now calculate GEBVs using the calculate_gblup function
gebv_series = calculate_gblup(
    y=phenotypes_aligned['Trait1'],
    G=grm_full,
    var_g=var_g_assumed,
    var_e=var_e_assumed,
    X=pd.DataFrame(X_full, index=individuals_aligned, columns=['Intercept'])
)

print("\nCalculated GEBVs for the full dataset:")
print(gebv_series.head())


# ## 4. Conclusion
#
# This notebook demonstrated loading data, calculating the GRM, and performing GBLUP calculations (estimating fixed effects and GEBVs) using the full dataset. Evaluation metrics were skipped due to the small sample size.

# In[20]:


# End of basic workflow demonstration.
