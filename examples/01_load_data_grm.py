# examples/01_load_data_grm.py
"""
Example script demonstrating loading genotype and phenotype data,
aligning them, and calculating the Genomic Relationship Matrix (GRM).
"""

import os
import numpy as np
import pandas as pd
from genomic_mating.data_management.genotype_io import read_genotype_data
from genomic_mating.data_management.phenotype_io import read_phenotype_data
from genomic_mating.relationship_matrix.grm import calculate_grm_vanraden1

# --- Configuration ---
# Assuming the script is run from the root directory of the project
# Adjust paths if necessary
TEST_DATA_DIR = os.path.join('tests', 'data')
GENOTYPE_PREFIX = os.path.join(TEST_DATA_DIR, 'genotypes')
PHENOTYPE_FILE = os.path.join(TEST_DATA_DIR, 'phenotypes.csv')

print("--- Example: Data Loading and GRM Calculation ---")

# --- 1. Load Data ---
print(f"\n[Step 1] Loading data...")
print(f"  Loading genotypes from: {GENOTYPE_PREFIX}.*")
try:
    genotypes_df, marker_map = read_genotype_data(GENOTYPE_PREFIX, format='plink')
    print(f"  Loaded genotypes: {genotypes_df.shape} (Individuals x Markers)")
    print("  Genotypes head:\n", genotypes_df.head())
except FileNotFoundError:
    print(f"  ERROR: Genotype files not found at prefix '{GENOTYPE_PREFIX}'. Make sure the test data exists.")
    exit()
except Exception as e:
    print(f"  ERROR loading genotypes: {e}")
    exit()

print(f"\n  Loading phenotypes from: {PHENOTYPE_FILE}")
try:
    phenotypes = read_phenotype_data(PHENOTYPE_FILE, id_column='ID')
    print(f"  Loaded phenotypes: {phenotypes.shape} (Individuals x Traits)")
    print("  Phenotypes head:\n", phenotypes.head())
except FileNotFoundError:
    print(f"  ERROR: Phenotype file not found at '{PHENOTYPE_FILE}'. Make sure the test data exists.")
    exit()
except Exception as e:
    print(f"  ERROR loading phenotypes: {e}")
    exit()

# --- 2. Align Data ---
print("\n[Step 2] Aligning data...")
individuals_geno = genotypes_df.index
individuals_pheno = phenotypes.index
common_individuals = individuals_geno.intersection(individuals_pheno)

if len(common_individuals) == 0:
    print("  ERROR: No common individuals found between genotypes and phenotypes!")
    exit()

genotypes_aligned_df = genotypes_df.loc[common_individuals]
phenotypes_aligned = phenotypes.loc[common_individuals]
print(f"  Aligned data for {len(common_individuals)} individuals.")
print(f"  Aligned genotypes shape: {genotypes_aligned_df.shape}")
print(f"  Aligned phenotypes shape: {phenotypes_aligned.shape}")

# --- 3. Calculate GRM ---
print("\n[Step 3] Calculating GRM (VanRaden Method 1)...")
try:
    grm = calculate_grm_vanraden1(genotypes_aligned_df)
    print(f"  Calculated GRM shape: {grm.shape}")
    print("  GRM head:\n", grm.head())
except Exception as e:
    print(f"  ERROR calculating GRM: {e}")
    exit()

print("\n--- Example Script Finished ---")
