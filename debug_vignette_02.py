# debug_vignette_02.py
import numpy as np
import pandas as pd
from genomic_mating.prediction.rrblup import calculate_rrblup
import os
import warnings
import traceback

print("--- Starting Debug Script ---")

# --- Simulate Data ---
np.random.seed(42) # for reproducibility
n_individuals = 50
n_markers = 100

print(f"Simulating data for {n_individuals} individuals and {n_markers} markers...")

# Simulate genotypes (0, 1, 2)
genotypes_np = np.random.randint(0, 3, size=(n_individuals, n_markers))
individual_ids = [f"SimInd_{i+1}" for i in range(n_individuals)]
marker_ids = [f"M_{j+1}" for j in range(n_markers)]
genotypes_df = pd.DataFrame(genotypes_np, index=individual_ids, columns=marker_ids)

# Simulate true marker effects
true_marker_effects = np.random.normal(0, np.sqrt(1.0 / n_markers), n_markers)

# Simulate true breeding values (TBV)
M_mean = np.mean(genotypes_np, axis=0)
M_centered = genotypes_np - M_mean
tbv = M_centered @ true_marker_effects

# Simulate phenotypes (y = intercept + tbv + error)
intercept_true = 10.0
heritability = 0.5
var_g = np.var(tbv)
var_e = var_g * (1.0 / heritability - 1.0) if heritability > 0 else np.var(tbv) * 2
var_e = max(var_e, 1e-6)
error = np.random.normal(0, np.sqrt(var_e), n_individuals)
y = intercept_true + tbv + error

phenotypes_df = pd.DataFrame({'Trait1': y}, index=individual_ids)
print(f"Simulated genotypes shape: {genotypes_df.shape}")
print(f"Simulated phenotypes shape: {phenotypes_df.shape}")

# --- Prepare data for RR-BLUP ---
y_pheno = phenotypes_df['Trait1'] # Phenotype Series
X_design = pd.DataFrame(np.ones((n_individuals, 1)), index=individual_ids, columns=['Intercept']) # Fixed effects DataFrame
M_geno = genotypes_df # Marker matrix as DataFrame

print("Preparing for RR-BLUP...")
# --- RR-BLUP Calculation ---
# Estimate lambda based on simulated variances
var_g_assumed = max(var_g, 1e-6)
var_e_assumed = max(var_e, 1e-6)
lambda_val = (var_e_assumed / (var_g_assumed + 1e-9)) * n_markers
lambda_val = max(lambda_val, 1e-6)

print(f"Simulated h2 = {heritability}, Estimated lambda = {lambda_val:.4f}")

try:
    print("Calling calculate_rrblup...")
    # Call the RR-BLUP function
    fixed_effects, marker_effects_series, gebvs = calculate_rrblup(
        y=y_pheno,
        M=M_geno,
        lambda_val=lambda_val,
        X=X_design
    )
    print("calculate_rrblup call finished successfully.")
    print("Fixed Effects:\n", fixed_effects)
    print("Marker Effects (head):\n", marker_effects_series.head())
    print("GEBVs (head):\n", gebvs.head())

except Exception as e:
    print(f"ERROR during RR-BLUP calculation: {e}")
    traceback.print_exc()
    print("\nRR-BLUP failed.")

print("--- Debug Script Finished ---")
