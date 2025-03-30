#!/usr/bin/env python
# coding: utf-8

# # Vignette 2: Cross Prediction
# 
# This notebook demonstrates how to predict the performance of potential crosses using the `genomic-mating` package. This involves:
# 1. **Simulating** genotype and phenotype data (as the test data is too small).
# 2. Training a genomic prediction model (RR-BLUP) to get marker effects.
# 3. Defining potential crosses.
# 4. Predicting the mean and standard deviation of progeny performance for each cross.

# In[8]:


# Import necessary libraries
import numpy as np
import pandas as pd
from genomic_mating.prediction.rrblup import calculate_rrblup
from genomic_mating.cross_prediction.predictors import calculate_progeny_std_dev_markers # Restored import
import os
import warnings
import traceback


# ## 1. Simulate Data and Train Model
# 
# Due to the small size of the test dataset causing numerical issues, we will simulate a larger dataset for this vignette.

# In[9]:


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

marker_effects = None # Initialize
intercept = None
marker_effects_series = None

try:
    print("Calling calculate_rrblup...")
    # Call the RR-BLUP function
    fixed_effects, marker_effects_series, gebvs = calculate_rrblup(
        y=y_pheno,
        M=M_geno,
        lambda_val=lambda_val,
        X=X_design
    )
    print("calculate_rrblup finished.")

    # Check for NaNs/Infs in results
    if fixed_effects.isnull().any() or not np.all(np.isfinite(fixed_effects.values)):
        warnings.warn("NaN or Inf values detected in RR-BLUP fixed effects.")
        print("Fixed Effects:\n", fixed_effects)
        raise ValueError("RR-BLUP fixed effects calculation resulted in NaN/Inf.")
        
    if marker_effects_series.isnull().any() or not np.all(np.isfinite(marker_effects_series.values)):
        warnings.warn("NaN or Inf values detected in RR-BLUP marker effects.")
        print("Marker Effects (first 5):\n", marker_effects_series.head())
        raise ValueError("RR-BLUP marker effects calculation resulted in NaN/Inf.")

    marker_effects = marker_effects_series.values # Get numpy array of marker effects
    intercept = fixed_effects.loc['Intercept'] # Get intercept value

    print(f"\nCalculated RR-BLUP effects successfully.")
    print(f"Number of marker effects: {len(marker_effects)}")
    print(f"Intercept: {intercept:.4f}")

except Exception as e:
    print(f"ERROR during RR-BLUP calculation: {e}")
    traceback.print_exc()
    # Set placeholders to prevent downstream errors
    marker_effects = None
    intercept = None
    marker_effects_series = None
    print("\nRR-BLUP failed. Cannot proceed with cross prediction.")


# ## 2. Define Potential Crosses
# 
# Select a subset of individuals as potential parents and define the crosses to evaluate.

# In[10]:


# Select potential parents (e.g., the first 20 simulated individuals)
n_parents = 20
parent_indices = np.arange(n_parents)
parent_ids = genotypes_df.index[parent_indices].tolist()
parent_genotypes_df = genotypes_df.iloc[parent_indices]
parent_genotypes = parent_genotypes_df.values

print(f"\nSelected {len(parent_ids)} potential parents: {parent_ids[:10]}...") # Print first 10

# Define crosses (all pairwise combinations, excluding selfs)
crosses = []
if len(parent_ids) >= 2:
    for i in range(len(parent_ids)):
        for j in range(i + 1, len(parent_ids)):
            crosses.append((parent_ids[i], parent_ids[j]))

print(f"Defined {len(crosses)} potential crosses.")
if crosses:
    print("Example crosses:", crosses[:5])


# ## 3. Predict Cross Performance
# 
# Use the marker effects and parental genotypes to predict the mean and genetic standard deviation for each cross.

# In[11]:


# Create a dictionary mapping parent ID to its index within the selected parents
parent_id_to_subset_index = {pid: idx for idx, pid in enumerate(parent_ids)}

cross_predictions = []

# Proceed with loop for mean and SD calculation
if marker_effects is None or intercept is None or marker_effects_series is None:
     print("\nSkipping cross prediction loop as marker effects or intercept were not calculated successfully.")
elif not crosses:
     print("\nSkipping cross prediction loop as no crosses were defined.")
else:
    print("\nCalculating mean and SD for each cross...")
    for p1_id, p2_id in crosses:
        predicted_mean = np.nan
        predicted_std_dev = np.nan
        predicted_variance = np.nan
        try:
            # Use the subset index for accessing parent_genotypes numpy array
            p1_idx = parent_id_to_subset_index[p1_id]
            p2_idx = parent_id_to_subset_index[p2_id]
            
            # Get parental genotypes from the subsetted numpy array
            p1_geno = parent_genotypes[p1_idx, :]
            p2_geno = parent_genotypes[p2_idx, :]
            
            # Predict mean performance (Mid-Parent Value)
            gebv_p1 = p1_geno @ marker_effects
            gebv_p2 = p2_geno @ marker_effects
            predicted_mean = intercept + 0.5 * (gebv_p1 + gebv_p2) # Add intercept back
            
            # Predict genetic standard deviation using marker effects (inside loop)
            # Add detailed try-except around this specific call
            try:
                predicted_std_dev_series = calculate_progeny_std_dev_markers(
                     parental_markers=parent_genotypes_df.loc[[p1_id, p2_id]], # Pass DataFrame slice for the two parents
                     marker_effects=marker_effects_series,
                     cross_list=[(p1_id, p2_id)] # Pass the single cross
                )
                if predicted_std_dev_series.empty:
                     raise ValueError("calculate_progeny_std_dev_markers returned empty Series.")
                 
                predicted_std_dev = predicted_std_dev_series.iloc[0] # Get the value
            except Exception as sd_e:
                 print(f"ERROR calculating SD for cross ({p1_id}, {p2_id}): {sd_e}")
                 traceback.print_exc()
                 predicted_std_dev = np.nan # Ensure NaN on error
            
            # Process SD result
            if np.isnan(predicted_std_dev):
                 # warnings.warn(f"Predicted standard deviation is NaN for cross ({p1_id}, {p2_id}).") # Reduce verbosity
                 predicted_variance = np.nan
            elif not np.isfinite(predicted_std_dev):
                 warnings.warn(f"Predicted standard deviation is not finite for cross ({p1_id}, {p2_id}): {predicted_std_dev}")
                 predicted_variance = np.nan
                 predicted_std_dev = np.nan # Set SD to NaN as well
            else:
                 predicted_variance = predicted_std_dev**2 # Square SD to get variance

        except Exception as e:
            print(f"ERROR processing cross ({p1_id}, {p2_id}) outside SD calculation: {e}")
            traceback.print_exc()
            # Keep predicted_mean, predicted_std_dev, predicted_variance as NaN
            predicted_mean = np.nan
            predicted_std_dev = np.nan
            predicted_variance = np.nan
            
        # Append results (even if errors occurred, append NaNs)
        cross_predictions.append({
            'Parent1': p1_id,
            'Parent2': p2_id,
            'PredictedMean': predicted_mean,
            'PredictedStdDev': predicted_std_dev,
            'PredictedVariance': predicted_variance
        })

# Convert results to DataFrame
cross_predictions_df = pd.DataFrame(cross_predictions)

print("\nCross Prediction Results:")
if not cross_predictions_df.empty:
    print(cross_predictions_df.head())
else:
    print("No crosses were predicted.")


# ## 4. Analyze Results
# 
# Examine the predicted means and standard deviations to identify promising crosses.

# In[12]:


if 'cross_predictions_df' in locals() and not cross_predictions_df.empty:
    # Check for NaNs before sorting
    if cross_predictions_df['PredictedMean'].isnull().all():
        print("\nSkipping analysis as PredictedMean contains only NaNs.")
    else:
        # Sort crosses by predicted mean (descending)
        top_crosses_mean = cross_predictions_df.sort_values(by='PredictedMean', ascending=False, na_position='last')
        print("\nTop Crosses by Predicted Mean:")
        print(top_crosses_mean.head())

    if cross_predictions_df['PredictedStdDev'].isnull().all():
         print("\nSkipping analysis as PredictedStdDev contains only NaNs.")
    else:
        # Sort crosses by predicted standard deviation (descending)
        top_crosses_std_dev = cross_predictions_df.sort_values(by='PredictedStdDev', ascending=False, na_position='last')
        print("\nTop Crosses by Predicted Standard Deviation (if calculated):")
        print(top_crosses_std_dev.head())
else:
    print("\nSkipping analysis as no cross predictions were generated.")


# This vignette shows the process of predicting cross performance using simulated data. The actual implementation of cross prediction functions might require specific genotype encodings or model outputs, so refer to the package documentation for details.
