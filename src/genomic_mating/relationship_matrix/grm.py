# src/genomic_mating/relationship_matrix/grm.py
"""Functions for calculating Genomic Relationship Matrices (GRM)."""

import numpy as np
import pandas as pd

def calculate_grm_vanraden1(genotypes: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the Genomic Relationship Matrix (GRM) using VanRaden's Method 1.

    Assumes genotypes are coded 0, 1, 2 representing the count of a specific
    allele (e.g., the alternate allele or the allele coded as '2' in VCF).

    Formula: G = Z Z^T / k
        where Z = M - P
        M = Genotype matrix (Individuals x Markers)
        P = Matrix where each column j contains 2*p_j (p_j is allele freq for marker j)
        k = 2 * sum(p_j * (1 - p_j)) over all markers j

    Args:
        genotypes (pd.DataFrame): DataFrame of genotypes (Individuals x Markers)
                                  coded as 0, 1, 2. Index should be individual IDs,
                                  columns should be marker IDs.

    Returns:
        pd.DataFrame: The calculated Genomic Relationship Matrix (GRM) with
                      individual IDs as both index and columns.

    Raises:
        ValueError: If the input DataFrame is empty or contains non-numeric data.
    """
    if not isinstance(genotypes, pd.DataFrame):
        raise TypeError("Input 'genotypes' must be a pandas DataFrame.")
    if genotypes.empty:
        raise ValueError("Input 'genotypes' DataFrame cannot be empty.")
    # Check if data is numeric (could be more specific, e.g., integer)
    if not np.issubdtype(genotypes.values.dtype, np.number):
         raise ValueError("Genotype data must be numeric (0, 1, 2).")
    # Optional: Add check for values being only 0, 1, 2?

    M = genotypes.values # Genotype matrix (n x m)
    n, m = M.shape

    if m == 0:
        # Handle case with no markers
        return pd.DataFrame(np.zeros((n, n)), index=genotypes.index, columns=genotypes.index)

    # Calculate allele frequencies (p) for the allele counted (coded 1 or 2)
    # Ensure calculation handles potential NaNs if they were allowed
    p = np.nansum(M, axis=0) / (2 * n) # Using nansum just in case, though current input assumes no NaNs

    # Calculate matrix P (2 * p for each marker)
    # Using broadcasting which is more efficient than np.tile
    P = 2 * p # Shape (m,)
    # P_matrix = np.tile(P, (n, 1)) # Less efficient way

    # Calculate matrix Z = M - P (using broadcasting)
    Z = M - P # P is broadcast across rows of M

    # Calculate the denominator k = 2 * sum(p_j * (1 - p_j))
    k = 2 * np.sum(p * (1 - p))

    if k == 0:
        # Handle case with no variation across all markers
        # Return an identity matrix scaled by n? Or zeros? Or raise error?
        # VanRaden suggests scaling by n if k=0, but zeros might be safer if truly no variance.
        # Let's return zeros for now, consistent with the test fixture.
        # Consider adding a warning or option for this case.
        print("Warning: Denominator k is zero, indicating no variance across markers. Returning zero matrix.")
        grm_values = np.zeros((n, n))
    else:
        # Calculate GRM: G = Z Z^T / k
        grm_values = (Z @ Z.T) / k

    # Create DataFrame with appropriate labels
    grm_df = pd.DataFrame(grm_values, index=genotypes.index, columns=genotypes.index)

    return grm_df
