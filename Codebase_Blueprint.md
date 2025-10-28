# Codebase Blueprint: Genomic Mating Platform

This document provides a detailed blueprint of the `genomic-mating` platform, outlining its structure, functionality, and usage.

## 1. Project Overview

The `genomic-mating` platform is a Python-based tool for designing optimal genomic mating strategies in plant breeding programs. It implements various algorithms for genomic prediction, cross prediction, and mating plan optimization.

**Core Features:**
- Loading and managing genotype and phenotype data.
- Calculating Genomic Relationship Matrices (GRM).
- Performing genomic prediction using various models (e.g., GBLUP, RR-BLUP).
- Predicting the performance of potential crosses.
- Optimizing mate selection and allocation based on single or multiple objectives.
- Simulating progeny from a given mating plan.

## 2. Project Structure

The project is organized into the following main directories:
- `src/`: Contains the core source code.
- `tests/`: Contains unit and integration tests.
- `vignettes/`: Contains example workflows and tutorials.
- `examples/`: Contains example scripts.

### 2.1. Source Code (`src/genomic_mating`)

The source code is modular, with each module responsible for a specific part of the workflow:

| Module                  | Description                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------- |
| `data_management`       | Handles loading and processing of genotype (PLINK, VCF) and phenotype data.                              |
| `relationship_matrix`   | Calculates Genomic Relationship Matrices (GRM) from genotype data.                                     |
| `prediction`            | Implements genomic prediction models like GBLUP, RR-BLUP, BayesA, BayesB, etc.                           |
| `cross_prediction`      | Predicts the outcomes of crosses based on parental genomic data.                                         |
| `selection`             | Implements algorithms for mate selection and allocation (e.g., OCS, mate allocation).                    |
| `optimization`          | Provides tools for multi-objective optimization of mating plans.                                         |
| `simulation`            | Tools for simulating progeny from given crosses.                                                         |
| `plotting`              | Utilities for visualizing results, such as Pareto fronts in multi-objective optimization.                |

## 3. Implementation Details

### 3.1. `data_management`

- **`genotype_io.py`**: Reads genotype data from VCF, PLINK, or HapMap formats.
- **`phenotype_io.py`**: Reads phenotype data from CSV or Excel files.

### 3.2. `relationship_matrix`

- **`grm.py`**: Calculates the GRM using VanRaden's Method 1.
- **`pedigree.py`**: Calculates the A-matrix from a pedigree.

### 3.3. `prediction`

- **`gblup.py`**: Implements GBLUP using Henderson's mixed model equations.
- **`rrblup.py`**: Implements RR-BLUP to calculate marker effects, fixed effects, and GEBVs.
- Other files (`bayesa.py`, `bayesb.py`, etc.) are placeholders for other Bayesian prediction models.

### 3.4. `cross_prediction`

- **`predictors.py`**: Contains functions to calculate mid-parent value, progeny standard deviation, usefulness criterion, optimal haploid value, and genetic complementation.

### 3.5. `selection`

- **`ocs.py`**: Implements Optimal Contribution Selection (OCS) using quadratic programming.
- **`mate_allocation.py`**: Contains functions for random mate allocation, allocation to minimize kinship, allocation to maximize a criterion, and allocation using simulated annealing.

### 3.6. `optimization`

- **`multi_objective.py`**:
    - `non_dominated_sort`: Performs non-dominated sorting on a set of solutions.
    - `solve_multi_objective_mating`: Solves the multi-objective mate selection problem using the NSGA-II algorithm from the `pymoo` library.

### 3.7. `simulation`

- **`progeny.py`**:
    - `generate_progeny_genotypes`: Simulates progeny genotypes from a given mating plan. It can use a genetic map to model recombination or assume independent assortment.

## 4. Detailed Workflows

### 4.1. Basic Workflow (Vignette 1)

1.  **Load Data**: Genotype and phenotype data are loaded.
2.  **Align Data**: Datasets are aligned to common individuals.
3.  **Calculate GRM**: The Genomic Relationship Matrix is calculated.
4.  **Genomic Prediction**: GBLUP is used to estimate GEBVs.

### 4.2. Cross Prediction Workflow (Vignette 2)

1.  **Train Model**: An RR-BLUP model is trained to obtain marker effects.
2.  **Define Crosses**: A list of potential crosses is defined.
3.  **Predict Performance**: The mean and standard deviation of progeny performance are predicted.
4.  **Analyze Results**: Crosses are ranked based on their predicted performance.

### 4.3. Mate Selection Workflow (Vignette 3)

1.  **Calculate Kinship**: The kinship matrix is calculated (GRM/2).
2.  **Obtain EBVs**: Estimated Breeding Values are obtained for selection candidates.
3.  **Run OCS**: Optimal Contribution Selection is performed to find the optimal contribution of each candidate to the next generation, balancing genetic gain and kinship.
4.  **Allocate Matings**: A mating list is generated based on the optimal contributions.

### 4.4. Multi-Objective Mate Selection Workflow (Vignette 4)
1. **Load Data and Prerequisites**: Load genotypes, phenotypes, calculate GRM, and calculate EBVs.
2. **Run Multi-Objective Optimization**: Use the `solve_multi_objective_mating` function to find a set of optimal solutions.
3. **Analyze Pareto Front**: Visualize the trade-off between the objectives (e.g., genetic gain vs. coancestry).

---
*This blueprint is now complete based on the exploration of the codebase.*
