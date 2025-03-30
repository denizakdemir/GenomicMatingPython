#!/usr/bin/env python
# coding: utf-8

# # Vignette 4: Multi-Objective Mate Selection
#
# This notebook demonstrates multi-objective mate selection using the `genomic-mating` package. It uses the small test dataset to find a Pareto front balancing genetic gain and coancestry.

# In[1]:


# Import necessary libraries
import numpy as np
import pandas as pd
import os # Ensure os is imported
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1
from genomic_mating.optimization.multi_objective import solve_multi_objective_mating # Import the actual solver
from genomic_mating.prediction.rrblup import calculate_rrblup # Import RR-BLUP
# from genomic_mating.cross_prediction.predictors import calculate_progeny_std_dev_markers # Still potentially useful, keep commented for now
import matplotlib.pyplot as plt
import warnings


# ## 1. Load Data and Prerequisites
#
# Load genotypes, phenotypes, and calculate GRM using the test data.

# In[2]:


# --- Data Loading ---
genotype_prefix = os.path.join('tests', 'data', 'genotypes') # Corrected path from project root
phenotype_file = os.path.join('tests', 'data', 'phenotypes.csv') # Corrected path from project root

print(f"Loading genotypes from: {genotype_prefix}.* ...")
genotypes_df, marker_map = read_genotype_data(genotype_prefix, format='plink')
print(f"Loaded genotypes: {genotypes_df.shape}")
print(f"Loading phenotypes from: {phenotype_file} ...")
phenotypes = read_phenotype_data(phenotype_file, id_column='ID')
print(f"Loaded phenotypes: {phenotypes.shape}")

individuals = genotypes_df.index.to_numpy()

# Align data
print("Aligning data...")
common_individuals = np.intersect1d(individuals, phenotypes.index)
if len(common_individuals) == 0:
    raise ValueError("No common individuals found between genotypes and phenotypes!")

genotypes_aligned_df = genotypes_df.loc[common_individuals]
phenotypes_aligned = phenotypes.loc[common_individuals]
individuals_aligned = common_individuals
print(f"Aligned data for {len(individuals_aligned)} individuals: {individuals_aligned}")

# --- Calculate GRM ---
print("Calculating GRM...")
grm = calculate_grm_vanraden1(genotypes_aligned_df)
print(f"Calculated GRM shape: {grm.shape}")

# --- Calculate EBVs using RR-BLUP ---
print("\nCalculating EBVs using RR-BLUP...")
# Define lambda (regularization parameter) - this might need tuning
lambda_rrblup = 0.1
try:
    # Assuming 'Trait1' is the phenotype to predict
    # No additional fixed effects (X=None), intercept is added automatically
    fixed_effects, marker_effects_series, ebv_series = calculate_rrblup(
        y=phenotypes_aligned['Trait1'],
        M=genotypes_aligned_df,
        lambda_val=lambda_rrblup,
        X=None
    )
    print("RR-BLUP calculation successful.")
    print("Calculated EBVs (head):")
    print(ebv_series.head())
    print("\nMarker Effects (head):")
    print(marker_effects_series.head())
except Exception as e:
    print(f"\nError during RR-BLUP calculation: {e}")
    print("Falling back to simulated EBVs for demonstration.")
    # Fallback to simulated EBVs if RR-BLUP fails
    np.random.seed(456)
    ebvs_sim = np.random.normal(loc=15, scale=3, size=len(individuals_aligned))
    ebv_series = pd.Series(ebvs_sim, index=individuals_aligned, name='EBV_Simulated')
    marker_effects_series = None # No marker effects in fallback
    print("\nUsing Simulated EBVs (head):")
    print(ebv_series.head())


# ## 2. Set Up and Run Multi-Objective Optimization
#
# Use the `solve_multi_objective_mating` function with the calculated EBVs and GRM.

# In[3]:


# Define parameters for the solver
num_matings = 3 # Number of crosses to select
population_size = 50 # NSGA-II parameter
num_generations = 50 # NSGA-II parameter (increased slightly)
random_seed = 123 # For reproducibility

# Ensure ebv_series exists (either from RR-BLUP or simulation)
if 'ebv_series' in locals() and ebv_series is not None:
    print(f"\nRunning multi-objective optimization with {len(individuals_aligned)} candidates...")
    try:
        results = solve_multi_objective_mating(
            candidates=list(individuals_aligned), # Pass as list
            ebvs=ebv_series,
            grm=grm,
            num_matings=num_matings,
            population_size=population_size,
            num_generations=num_generations,
            seed=random_seed,
            verbose=False # Set to True for detailed NSGA-II output
        )
        print(f"Optimization finished. Found {len(results['pareto_front_solutions'])} solutions on the Pareto front.")
        # Display first few solutions
        for i, sol in enumerate(results['pareto_front_solutions'][:3]):
             print(f"  Solution {i+1}: Gain={sol['objectives'][0]:.4f}, Coancestry={sol['objectives'][1]:.4f}, Plan={sol['mating_plan']}")
    except Exception as e:
        print(f"\nError during multi-objective optimization: {e}")
        results = None
else:
    print("\nSkipping optimization because EBVs could not be calculated or simulated.")
    results = None


# ## 3. Analyze Pareto Front / Trade-offs
#
# Visualize the trade-off between genetic gain and coancestry using the results from the optimization.

# In[4]:


# Plot the Pareto front if results were obtained
if results and results.get('pareto_front_solutions'):
    pareto_solutions = results['pareto_front_solutions']
    if pareto_solutions: # Check if the list is not empty
        try:
            # Extract objective values (Gain, Coancestry)
            obj_values = np.array([sol['objectives'] for sol in pareto_solutions])
            gain_values = obj_values[:, 0]
            coancestry_values = obj_values[:, 1]

            plt.figure(figsize=(8, 6))
            plt.scatter(coancestry_values, gain_values, c='blue', marker='o', label='Pareto Optimal Solutions')
            plt.title('Pareto Front: Genetic Gain vs. Average Coancestry')
            plt.xlabel('Average Coancestry (Minimized)')
            plt.ylabel('Average Genetic Gain (Maximized)')
            plt.grid(True)
            plt.legend()
            # Save plot instead of showing
            plot_filename = "vignettes/pareto_front_vignette4.png"
            plt.savefig(plot_filename)
            print(f"\nPareto front plot saved to '{plot_filename}'")
            # plt.show() # Avoid showing in script execution
        except Exception as e:
            print(f"\nCould not plot Pareto front: {e}")
    else:
        print("\nOptimization finished, but no solutions found on the Pareto front.")
else:
    print("\nSkipping Pareto front analysis as optimization results are not available.")


# This vignette demonstrates how to perform multi-objective mate selection to balance genetic gain and coancestry using the implemented solver.
