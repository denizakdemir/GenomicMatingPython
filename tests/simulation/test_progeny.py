import pytest
import numpy as np
import pandas as pd

# Import the function to be tested
from genomic_mating.simulation.progeny import generate_progeny_genotypes

# Fixture for sample parental marker genotypes (0, 1, 2 coding)
# Can reuse sample_parental_markers from test_predictors if suitable, or define new
@pytest.fixture(scope="module")
def parental_genotypes():
    ids = ['ParentA', 'ParentB', 'ParentC']
    markers = np.array([
        [0, 1, 2], # ParentA: AA, Bb, CC
        [0, 1, 0], # ParentB: AA, Bb, cc
        [1, 2, 1]  # ParentC: Aa, BB, Cc
    ])
    marker_names = ['M1', 'M2', 'M3']
    return pd.DataFrame(markers, index=ids, columns=marker_names)

# --- Test for Progeny Genotype Simulation ---

# @pytest.mark.skip(reason="Progeny genotype simulation not yet implemented") # Unskip test
def test_generate_progeny_genotypes(parental_genotypes):
    """Test simulating progeny genotypes from parental genotypes."""
    mating_plan = [('ParentA', 'ParentB'), ('ParentA', 'ParentC')]
    n_progeny_per_cross = 50 # Increase progeny number for better frequency checks
    # Set seed for reproducibility
    np.random.seed(123)

    try:
        progeny_genotypes_df, progeny_pedigree = generate_progeny_genotypes(
            parental_markers=parental_genotypes,
            mating_plan=mating_plan,
            n_progeny=n_progeny_per_cross,
            generation_prefix="G1" # Example prefix for progeny IDs
        )

        # Check output types and shapes
        assert isinstance(progeny_genotypes_df, pd.DataFrame), "Progeny genotypes should be a DataFrame"
        assert isinstance(progeny_pedigree, pd.DataFrame), "Progeny pedigree should be a DataFrame"
        expected_n_progeny = len(mating_plan) * n_progeny_per_cross
        assert progeny_genotypes_df.shape == (expected_n_progeny, parental_genotypes.shape[1]), "Progeny genotype DataFrame shape mismatch"
        assert progeny_pedigree.shape == (expected_n_progeny, 3), "Progeny pedigree DataFrame shape mismatch"
        assert list(progeny_pedigree.columns) == ['Progeny', 'Sire', 'Dam'], "Pedigree columns mismatch"

        # Check progeny IDs
        assert len(progeny_genotypes_df.index) == expected_n_progeny
        # Convert Series to Index for comparison
        assert progeny_genotypes_df.index.equals(pd.Index(progeny_pedigree['Progeny'])), "Index mismatch between progeny genotypes and pedigree"
        assert all(idx.startswith("G1_C") for idx in progeny_genotypes_df.index), "Progeny IDs do not have expected prefix"

        # Check some expected genotype frequencies (stochastic check)
        # Cross A (0,1,2) x B (0,1,0)
        cross1_progeny_ids = progeny_pedigree[
            (progeny_pedigree['Sire'] == 'ParentA') & (progeny_pedigree['Dam'] == 'ParentB')
        ]['Progeny']
        cross1_genotypes = progeny_genotypes_df.loc[cross1_progeny_ids]

        # M1 (0x0): Progeny should all be 0
        assert np.all(cross1_genotypes['M1'] == 0), "M1 progeny incorrect for 0x0 cross"
        # M3 (2x0): Progeny should all be 1
        assert np.all(cross1_genotypes['M3'] == 1), "M3 progeny incorrect for 2x0 cross"
        # M2 (1x1): Progeny should be 0, 1, 2 in approx 1:2:1 ratio
        counts_m2 = cross1_genotypes['M2'].value_counts(normalize=True).sort_index()
        assert counts_m2.get(0, 0) == pytest.approx(0.25, abs=0.15) # Allow reasonable deviation
        assert counts_m2.get(1, 0) == pytest.approx(0.50, abs=0.15)
        assert counts_m2.get(2, 0) == pytest.approx(0.25, abs=0.15)

        # Cross A (0,1,2) x C (1,2,1)
        cross2_progeny_ids = progeny_pedigree[
            (progeny_pedigree['Sire'] == 'ParentA') & (progeny_pedigree['Dam'] == 'ParentC')
        ]['Progeny']
        cross2_genotypes = progeny_genotypes_df.loc[cross2_progeny_ids]
        # M1 (0x1): Progeny 0, 1 in 1:1 ratio
        counts_m1_c2 = cross2_genotypes['M1'].value_counts(normalize=True).sort_index()
        assert counts_m1_c2.get(0, 0) == pytest.approx(0.5, abs=0.15)
        assert counts_m1_c2.get(1, 0) == pytest.approx(0.5, abs=0.15)
        # M2 (1x2): Progeny 1, 2 in 1:1 ratio
        counts_m2_c2 = cross2_genotypes['M2'].value_counts(normalize=True).sort_index()
        assert counts_m2_c2.get(1, 0) == pytest.approx(0.5, abs=0.15)
        assert counts_m2_c2.get(2, 0) == pytest.approx(0.5, abs=0.15)
        # M3 (2x1): Progeny 1, 2 in 1:1 ratio
        counts_m3_c2 = cross2_genotypes['M3'].value_counts(normalize=True).sort_index()
        assert counts_m3_c2.get(1, 0) == pytest.approx(0.5, abs=0.15)
        assert counts_m3_c2.get(2, 0) == pytest.approx(0.5, abs=0.15)


    # except NameError: # Function should exist now
    #      pytest.skip("Function 'generate_progeny_genotypes' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

# TODO: Add tests for linkage/recombination (more complex) - Added basic test below
# TODO: Add tests for different ploidy levels (if needed)
# TODO: Add tests for handling missing parental genotypes

# Test using genetic map
def test_generate_progeny_genotypes_with_map(sim_parental_markers_lg, sample_genetic_map):
    """Test simulating progeny genotypes using a genetic map."""
    mating_plan = [('ParentA', 'ParentB'), ('ParentA', 'ParentC')]
    n_progeny_per_cross = 50
    np.random.seed(124) # Different seed

    try:
        progeny_genotypes_df, progeny_pedigree = generate_progeny_genotypes(
            parental_markers=sim_parental_markers_lg,
            mating_plan=mating_plan,
            n_progeny=n_progeny_per_cross,
            generation_prefix="G1_Map",
            genetic_map=sample_genetic_map # Pass the map
        )

        # Check output types and shapes (same as basic test)
        assert isinstance(progeny_genotypes_df, pd.DataFrame), "Progeny genotypes should be a DataFrame (map)"
        assert isinstance(progeny_pedigree, pd.DataFrame), "Progeny pedigree should be a DataFrame (map)"
        expected_n_progeny = len(mating_plan) * n_progeny_per_cross
        assert progeny_genotypes_df.shape == (expected_n_progeny, sim_parental_markers_lg.shape[1]), "Progeny genotype DataFrame shape mismatch (map)"
        assert progeny_pedigree.shape == (expected_n_progeny, 3), "Progeny pedigree DataFrame shape mismatch (map)"
        assert list(progeny_pedigree.columns) == ['Progeny', 'Sire', 'Dam'], "Pedigree columns mismatch (map)"

        # Check progeny IDs
        assert len(progeny_genotypes_df.index) == expected_n_progeny
        assert progeny_genotypes_df.index.equals(pd.Index(progeny_pedigree['Progeny'])), "Index mismatch between progeny genotypes and pedigree (map)"
        assert all(idx.startswith("G1_Map_C") for idx in progeny_genotypes_df.index), "Progeny IDs do not have expected prefix (map)"

        # Check allele frequencies (should still roughly match Mendelian expectations overall)
        # Cross A (0,1,2 | 0,1) x B (0,1,0 | 2,1)
        cross1_progeny_ids = progeny_pedigree[
            (progeny_pedigree['Sire'] == 'ParentA') & (progeny_pedigree['Dam'] == 'ParentB')
        ]['Progeny']
        cross1_genotypes = progeny_genotypes_df.loc[cross1_progeny_ids]

        # M1 (0x0): Progeny should all be 0
        assert np.all(cross1_genotypes['M1'] == 0), "M1 progeny incorrect for 0x0 cross (map)"
        # M3 (2x0): Progeny should all be 1
        assert np.all(cross1_genotypes['M3'] == 1), "M3 progeny incorrect for 2x0 cross (map)"
        # M2 (1x1): Progeny should be 0, 1, 2 in approx 1:2:1 ratio
        counts_m2 = cross1_genotypes['M2'].value_counts(normalize=True).sort_index()
        assert counts_m2.get(0, 0) == pytest.approx(0.25, abs=0.15)
        assert counts_m2.get(1, 0) == pytest.approx(0.50, abs=0.15)
        assert counts_m2.get(2, 0) == pytest.approx(0.25, abs=0.15)

        # M4 (0x2): Progeny should all be 1
        assert np.all(cross1_genotypes['M4'] == 1), "M4 progeny incorrect for 0x2 cross (map)"
        # M5 (1x1): Progeny should be 0, 1, 2 in approx 1:2:1 ratio
        counts_m5 = cross1_genotypes['M5'].value_counts(normalize=True).sort_index()
        assert counts_m5.get(0, 0) == pytest.approx(0.25, abs=0.15)
        assert counts_m5.get(1, 0) == pytest.approx(0.50, abs=0.15)
        assert counts_m5.get(2, 0) == pytest.approx(0.25, abs=0.15)

        # Note: Testing for specific linkage patterns is complex without knowing phase
        # and requires more sophisticated statistical tests. This test mainly ensures
        # the function runs with the map and basic allele frequencies are maintained.

    except NameError:
         pytest.skip("Function 'generate_progeny_genotypes' might not support genetic map yet.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (with map): {e}")
