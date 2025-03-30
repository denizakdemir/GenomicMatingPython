# tests/cross_prediction/test_predictors.py

import pytest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

# Import the functions to be tested
from genomic_mating.cross_prediction.predictors import (
    calculate_mid_parent_value,
    calculate_usefulness_criterion,
    calculate_progeny_std_dev_simple,
    calculate_progeny_std_dev_markers
)

# Fixture for sample GEBVs (can reuse GBLUP output structure)
@pytest.fixture(scope="module")
def sample_gebvs():
    ids = ['ParentA', 'ParentB', 'ParentC', 'ParentD']
    gebvs = np.array([1.5, -0.5, 2.0, 0.0])
    return pd.Series(gebvs, index=ids, name='GEBV_Trait1')

# Fixture for desired crosses
@pytest.fixture(scope="module")
def sample_crosses():
    # List of tuples (Sire, Dam)
    return [('ParentA', 'ParentB'), ('ParentA', 'ParentC'), ('ParentB', 'ParentD')]

# Expected Mid-Parent Values
@pytest.fixture(scope="module")
def expected_mpv(sample_gebvs, sample_crosses): # Make dependent on sample_gebvs
    mpv_results = {}
    missing_parents = set()
    for sire_id, dam_id in sample_crosses:
        try:
            sire_gebv = sample_gebvs.loc[sire_id]
            dam_gebv = sample_gebvs.loc[dam_id]
            mpv = 0.5 * (sire_gebv + dam_gebv)
            cross_name = f"{sire_id}_x_{dam_id}"
            mpv_results[cross_name] = mpv
        except KeyError as e:
            missing_parents.add(str(e).strip("'")) # Add missing parent ID

    if missing_parents:
        pytest.fail(f"Fixture setup error: Parents missing in sample_gebvs: {missing_parents}")

    mpv_series = pd.Series(mpv_results)
    mpv_series.name = f"MPV_{sample_gebvs.name}" if sample_gebvs.name else "MPV"
    return mpv_series


# --- Tests for Mid-Parent Value ---
# ... (Keep existing MPV tests: test_calculate_mid_parent_value, test_calculate_mid_parent_value_missing_parent, test_calculate_mid_parent_value_empty_cross_list, test_calculate_mid_parent_value_integer_gebvs) ...

def test_calculate_mid_parent_value(sample_gebvs, sample_crosses, expected_mpv):
    """Test the calculation of mid-parent values for given crosses."""
    try:
        calculated_mpv = calculate_mid_parent_value(
            parental_gebvs=sample_gebvs,
            cross_list=sample_crosses
        )

        assert isinstance(calculated_mpv, pd.Series), "Output should be a pandas Series"
        # Sort index before comparing to handle potential order differences
        assert calculated_mpv.sort_index().index.equals(expected_mpv.sort_index().index), "MPV index mismatch"
        assert calculated_mpv.name == expected_mpv.name, "MPV series name mismatch"

        # Compare floating-point values after aligning by index
        calculated_aligned = calculated_mpv.sort_index()
        expected_aligned = expected_mpv.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)

    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


def test_calculate_mid_parent_value_missing_parent(sample_gebvs):
    """Test MPV calculation when a parent in the cross list is missing from GEBVs."""
    crosses_with_missing = [('ParentA', 'ParentB'), ('ParentA', 'ParentE')]
    with pytest.raises(KeyError, match="Parents not found in parental_gebvs: ParentE"):
        calculate_mid_parent_value(
            parental_gebvs=sample_gebvs,
            cross_list=crosses_with_missing
        )


def test_calculate_mid_parent_value_empty_cross_list(sample_gebvs):
    """Test MPV calculation with an empty cross list."""
    empty_crosses = []
    expected_name = f"MPV_{sample_gebvs.name}" if sample_gebvs.name else "MPV"
    try:
        calculated_mpv = calculate_mid_parent_value(
            parental_gebvs=sample_gebvs,
            cross_list=empty_crosses
        )
        assert isinstance(calculated_mpv, pd.Series), "Output should be a pandas Series"
        assert calculated_mpv.empty, "Output Series should be empty"
        assert calculated_mpv.name == expected_name, "Empty Series name mismatch"
        assert calculated_mpv.dtype == float, "Empty Series should have float dtype"
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with empty cross list: {e}")


# Fixture for integer GEBVs
@pytest.fixture(scope="module")
def sample_gebvs_int():
    ids = ['ParentA', 'ParentB', 'ParentC', 'ParentD']
    gebvs = np.array([2, -1, 3, 0]) # Integer values
    return pd.Series(gebvs, index=ids, name='GEBV_IntTrait')

# Expected MPV when calculated from integer GEBVs (should be float)
@pytest.fixture(scope="module")
def expected_mpv_from_int(sample_gebvs_int, sample_crosses): # Make dependent
    mpv_results = {}
    missing_parents = set()
    for sire_id, dam_id in sample_crosses:
        try:
            sire_gebv = sample_gebvs_int.loc[sire_id]
            dam_gebv = sample_gebvs_int.loc[dam_id]
            mpv = 0.5 * (sire_gebv + dam_gebv)
            cross_name = f"{sire_id}_x_{dam_id}"
            mpv_results[cross_name] = mpv
        except KeyError as e:
            missing_parents.add(str(e).strip("'"))

    if missing_parents:
        pytest.fail(f"Fixture setup error: Parents missing in sample_gebvs_int: {missing_parents}")

    mpv_series = pd.Series(mpv_results)
    mpv_series.name = f"MPV_{sample_gebvs_int.name}" if sample_gebvs_int.name else "MPV"
    return mpv_series


def test_calculate_mid_parent_value_integer_gebvs(sample_gebvs_int, sample_crosses, expected_mpv_from_int):
    """Test MPV calculation when input GEBVs are integers."""
    try:
        calculated_mpv = calculate_mid_parent_value(
            parental_gebvs=sample_gebvs_int,
            cross_list=sample_crosses
        )
        assert isinstance(calculated_mpv, pd.Series), "Output should be a pandas Series"
        assert calculated_mpv.dtype == float, "Output Series should have float dtype"
        assert calculated_mpv.sort_index().index.equals(expected_mpv_from_int.sort_index().index), "MPV index mismatch (int input)"
        assert calculated_mpv.name == expected_mpv_from_int.name, "MPV series name mismatch (int input)"
        calculated_aligned = calculated_mpv.sort_index()
        expected_aligned = expected_mpv_from_int.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception with integer GEBVs: {e}")


# --- Fixtures for Progeny Standard Deviation ---
# ... (Keep existing fixtures: sample_progeny_std_dev, sample_kinship, sample_additive_variance, expected_progeny_std_dev_simple, sample_parental_markers, sample_marker_effects, expected_progeny_std_dev_markers) ...

@pytest.fixture(scope="module")
def sample_progeny_std_dev():
    cross_names = ['ParentA_x_ParentB', 'ParentA_x_ParentC', 'ParentB_x_ParentD']
    std_devs = np.array([0.8, 1.2, 0.5])
    return pd.Series(std_devs, index=cross_names, name='ProgenySD_Trait1')

@pytest.fixture(scope="module")
def sample_kinship():
    ids = ['ParentA', 'ParentB', 'ParentC', 'ParentD']
    kinship_mat = np.array([
        [0.5, 0.0, 0.1, 0.1], # ParentA
        [0.0, 0.5, 0.1, 0.2], # ParentB
        [0.1, 0.1, 0.6, 0.3], # ParentC
        [0.1, 0.2, 0.3, 0.5]  # ParentD
    ])
    return pd.DataFrame(kinship_mat, index=ids, columns=ids)

@pytest.fixture(scope="module")
def sample_additive_variance():
    return 4.0

@pytest.fixture(scope="module")
def expected_progeny_std_dev_simple(sample_kinship, sample_additive_variance, sample_crosses):
    sigma_A2 = sample_additive_variance
    progeny_std_devs = {}
    for sire, dam in sample_crosses:
        try:
            kinship = sample_kinship.loc[sire, dam]
            kinship = min(kinship, 1.0)
            variance = 0.5 * sigma_A2 * (1 - kinship)
            std_dev = np.sqrt(max(variance, 0.0))
            cross_name = f"{sire}_x_{dam}"
            progeny_std_devs[cross_name] = std_dev
        except KeyError:
             pytest.fail(f"Fixture setup error: Parent missing in sample_kinship for cross {sire}x{dam}")
    return pd.Series(progeny_std_devs, name='ProgenySD_Simple')

@pytest.fixture(scope="module")
def sample_parental_markers():
    ids = ['ParentA', 'ParentB', 'ParentC', 'ParentD']
    markers = np.array([
        [0, 1, 2, 0, 1], # ParentA
        [0, 1, 0, 2, 1], # ParentB
        [1, 1, 1, 0, 2], # ParentC
        [0, 0, 0, 2, 0]  # ParentD
    ])
    return pd.DataFrame(markers, index=ids, columns=[f'M{i+1}' for i in range(markers.shape[1])])

@pytest.fixture(scope="module")
def sample_marker_effects():
    effects = np.array([0.5, -0.2, 0.8, -0.1, 0.3])
    return pd.Series(effects, index=[f'M{i+1}' for i in range(len(effects))], name='MarkerEffects')

@pytest.fixture(scope="module")
def expected_progeny_std_dev_markers(sample_parental_markers, sample_marker_effects, sample_crosses):
    progeny_std_devs = {}
    effects = sample_marker_effects.values
    for sire_id, dam_id in sample_crosses:
        try:
            sire_geno = sample_parental_markers.loc[sire_id].values
            dam_geno = sample_parental_markers.loc[dam_id].values
        except KeyError:
             pytest.fail(f"Fixture setup error: Parent missing in sample_parental_markers for cross {sire_id}x{dam_id}")
        total_variance = 0.0
        for k in range(len(effects)):
            p1, p2, ak = sire_geno[k], dam_geno[k], effects[k]
            marker_variance = 0.0
            if (p1 == 0 and p2 == 1) or (p1 == 1 and p2 == 0): marker_variance = 0.25
            elif (p1 == 1 and p2 == 2) or (p1 == 2 and p2 == 1): marker_variance = 0.25
            elif p1 == 1 and p2 == 1: marker_variance = 0.5
            total_variance += marker_variance * (ak**2)
        std_dev = np.sqrt(max(total_variance, 0.0))
        cross_name = f"{sire_id}_x_{dam_id}"
        progeny_std_devs[cross_name] = std_dev
    return pd.Series(progeny_std_devs, name='ProgenySD_Markers')


# --- Tests for Progeny Standard Deviation Calculation ---
# ... (Keep existing SD tests: test_calculate_progeny_std_dev_simple, test_calculate_progeny_std_dev_markers) ...

def test_calculate_progeny_std_dev_simple(sample_kinship, sample_additive_variance, sample_crosses, expected_progeny_std_dev_simple):
    """Test calculation of progeny std dev using simple formula."""
    try:
        calculated_std_dev = calculate_progeny_std_dev_simple(
            parental_kinship=sample_kinship,
            additive_variance=sample_additive_variance,
            cross_list=sample_crosses
        )
        assert isinstance(calculated_std_dev, pd.Series), "Output should be a pandas Series"
        assert calculated_std_dev.sort_index().index.equals(expected_progeny_std_dev_simple.sort_index().index), "Progeny SD index mismatch"
        assert calculated_std_dev.name == expected_progeny_std_dev_simple.name, "Progeny SD series name mismatch"
        calculated_aligned = calculated_std_dev.sort_index()
        expected_aligned = expected_progeny_std_dev_simple.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-4, atol=1e-5)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


def test_calculate_progeny_std_dev_markers(sample_parental_markers, sample_marker_effects, sample_crosses, expected_progeny_std_dev_markers):
    """Test calculation of progeny std dev using marker effects."""
    try:
        calculated_std_dev = calculate_progeny_std_dev_markers(
            parental_markers=sample_parental_markers,
            marker_effects=sample_marker_effects,
            cross_list=sample_crosses
        )
        assert isinstance(calculated_std_dev, pd.Series), "Output should be a pandas Series"
        assert calculated_std_dev.sort_index().index.equals(expected_progeny_std_dev_markers.sort_index().index), "Progeny SD index mismatch (markers)"
        assert calculated_std_dev.name == expected_progeny_std_dev_markers.name, "Progeny SD series name mismatch (markers)"
        calculated_aligned = calculated_std_dev.sort_index()
        expected_aligned = expected_progeny_std_dev_markers.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


# --- Tests for Usefulness Criterion (Modified) ---

# Fixture for heritability
@pytest.fixture(scope="module")
def sample_heritability():
    return 0.5 # Example h^2

# Expected Usefulness Criterion values (Modified)
@pytest.fixture(scope="module")
def expected_uc_modified(expected_mpv, sample_progeny_std_dev, sample_heritability):
    i = 1.0
    h_sqrt = np.sqrt(sample_heritability)
    aligned_mpv, aligned_std = expected_mpv.align(sample_progeny_std_dev, join='inner')
    # UC = MPV + i * SD * h
    uc_values = aligned_mpv.values + i * aligned_std.values * h_sqrt
    base_name = expected_mpv.name.replace('MPV_', '') if expected_mpv.name else "Trait"
    uc_name = f"UC(i={i:.2f},h2={sample_heritability:.2f})_{base_name}"
    return pd.Series(uc_values, index=aligned_mpv.index, name=uc_name)

# Modified test for UC with heritability
def test_calculate_usefulness_criterion_with_h2(expected_mpv, sample_progeny_std_dev, sample_heritability, expected_uc_modified):
    """Test the calculation of the Usefulness Criterion including heritability."""
    selection_intensity = 1.0
    try:
        calculated_uc = calculate_usefulness_criterion(
            mid_parent_values=expected_mpv,
            progeny_std_devs=sample_progeny_std_dev,
            selection_intensity=selection_intensity,
            heritability=sample_heritability # Add heritability
        )
        assert isinstance(calculated_uc, pd.Series), "Output should be a pandas Series"
        assert calculated_uc.sort_index().index.equals(expected_uc_modified.sort_index().index), "UC index mismatch (with h2)"
        assert calculated_uc.name == expected_uc_modified.name, "UC series name mismatch (with h2)"
        calculated_aligned = calculated_uc.sort_index()
        expected_aligned = expected_uc_modified.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (with h2): {e}")

# New test for UC with internal SD calculation (simple method)
def test_calculate_uc_internal_sd_simple(
    sample_gebvs, sample_crosses, expected_mpv, # Inputs for MPV
    sample_kinship, sample_additive_variance, # Inputs for SD simple
    sample_heritability, expected_progeny_std_dev_simple # Inputs for UC & expected SD
):
    """Test UC calculation with internal SD calculation (simple method)."""
    selection_intensity = 1.0
    h_sqrt = np.sqrt(sample_heritability)

    # Calculate expected UC based on expected MPV and expected SD simple
    aligned_mpv, aligned_std_simple = expected_mpv.align(expected_progeny_std_dev_simple, join='inner')
    expected_uc_values = aligned_mpv.values + selection_intensity * aligned_std_simple.values * h_sqrt
    base_name = expected_mpv.name.replace('MPV_', '') if expected_mpv.name else "Trait"
    expected_uc_name = f"UC(i={selection_intensity:.2f},h2={sample_heritability:.2f})_{base_name}"
    expected_uc_series = pd.Series(expected_uc_values, index=aligned_mpv.index, name=expected_uc_name)

    try:
        calculated_uc = calculate_usefulness_criterion(
            parental_gebvs=sample_gebvs, # Provide GEBVs for MPV calc
            cross_list=sample_crosses, # Provide cross list
            selection_intensity=selection_intensity,
            heritability=sample_heritability,
            # Provide inputs for SD simple calculation
            parental_kinship=sample_kinship,
            additive_variance=sample_additive_variance
            # Do NOT provide progeny_std_devs
        )
        assert isinstance(calculated_uc, pd.Series), "Output should be a pandas Series (internal SD simple)"
        assert calculated_uc.sort_index().index.equals(expected_uc_series.sort_index().index), "UC index mismatch (internal SD simple)"
        assert calculated_uc.name == expected_uc_series.name, "UC series name mismatch (internal SD simple)"
        calculated_aligned = calculated_uc.sort_index()
        expected_aligned = expected_uc_series.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (internal SD simple): {e}")

# New test for UC with internal SD calculation (markers method)
def test_calculate_uc_internal_sd_markers(
    sample_gebvs, sample_crosses, expected_mpv, # Inputs for MPV
    sample_parental_markers, sample_marker_effects, # Inputs for SD markers
    sample_heritability, expected_progeny_std_dev_markers # Inputs for UC & expected SD
):
    """Test UC calculation with internal SD calculation (markers method)."""
    selection_intensity = 1.0
    h_sqrt = np.sqrt(sample_heritability)

    # Calculate expected UC based on expected MPV and expected SD markers
    aligned_mpv, aligned_std_markers = expected_mpv.align(expected_progeny_std_dev_markers, join='inner')
    expected_uc_values = aligned_mpv.values + selection_intensity * aligned_std_markers.values * h_sqrt
    base_name = expected_mpv.name.replace('MPV_', '') if expected_mpv.name else "Trait"
    expected_uc_name = f"UC(i={selection_intensity:.2f},h2={sample_heritability:.2f})_{base_name}"
    expected_uc_series = pd.Series(expected_uc_values, index=aligned_mpv.index, name=expected_uc_name)

    try:
        calculated_uc = calculate_usefulness_criterion(
            parental_gebvs=sample_gebvs, # Provide GEBVs for MPV calc
            cross_list=sample_crosses, # Provide cross list
            selection_intensity=selection_intensity,
            heritability=sample_heritability,
            # Provide inputs for SD markers calculation
            parental_markers=sample_parental_markers,
            marker_effects=sample_marker_effects
            # Do NOT provide progeny_std_devs
        )
        assert isinstance(calculated_uc, pd.Series), "Output should be a pandas Series (internal SD markers)"
        assert calculated_uc.sort_index().index.equals(expected_uc_series.sort_index().index), "UC index mismatch (internal SD markers)"
        assert calculated_uc.name == expected_uc_series.name, "UC series name mismatch (internal SD markers)"
        calculated_aligned = calculated_uc.sort_index()
        expected_aligned = expected_uc_series.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (internal SD markers): {e}")


# New test for UC error handling
def test_calculate_uc_error_handling(
    sample_gebvs, sample_crosses, expected_mpv, sample_progeny_std_dev,
    sample_kinship, sample_additive_variance, sample_heritability
):
    """Test error handling for calculate_usefulness_criterion."""
    # Error: Missing heritability (This check might change depending on how defaults are handled, but let's keep it for now)
    # The error message might change if heritability becomes optional with a default
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'heritability'"):
         calculate_usefulness_criterion( # Call without heritability
             mid_parent_values=expected_mpv,
             progeny_std_devs=sample_progeny_std_dev
             # selection_intensity=1.0 # Optional default
         )

    # Error: Invalid heritability
    with pytest.raises(ValueError, match="'heritability' must be between 0 and 1"):
         # Use keyword arguments for clarity and correctness
         calculate_usefulness_criterion(
             mid_parent_values=expected_mpv,
             progeny_std_devs=sample_progeny_std_dev,
             heritability=-0.1
         )
    with pytest.raises(ValueError, match="'heritability' must be between 0 and 1"):
         # Use keyword arguments
         calculate_usefulness_criterion(
             mid_parent_values=expected_mpv,
             progeny_std_devs=sample_progeny_std_dev,
             heritability=1.1
         )

    # Error: Missing inputs for internal SD calculation
    with pytest.raises(ValueError, match="Must provide either 'progeny_std_devs' or sufficient inputs"):
         calculate_usefulness_criterion(
             parental_gebvs=sample_gebvs,
             cross_list=sample_crosses,
             heritability=sample_heritability
             # Missing SD inputs
         )
    with pytest.raises(ValueError, match="Must provide either 'progeny_std_devs' or sufficient inputs"):
         calculate_usefulness_criterion(
             parental_gebvs=sample_gebvs,
             cross_list=sample_crosses,
             heritability=sample_heritability,
             parental_kinship=sample_kinship # Missing additive_variance
         )

    # Error: Providing conflicting inputs for SD calculation
    # (Current design prioritizes progeny_std_devs, so no error expected here, but test anyway)
    try:
         calculate_usefulness_criterion(
             parental_gebvs=sample_gebvs,
             cross_list=sample_crosses,
             heritability=sample_heritability,
             progeny_std_devs=sample_progeny_std_dev, # Provided
             parental_kinship=sample_kinship, # Also provided
             additive_variance=sample_additive_variance
         )
    except ValueError as e:
         # If the implementation changes to raise an error for conflicting inputs
         pytest.fail(f"Raised ValueError unexpectedly when providing both SD and its inputs: {e}")
    except Exception as e:
         pytest.fail(f"Raised unexpected exception when providing both SD and its inputs: {e}")


# --- Tests for Optimal Haploid Value (OHV) ---

# Import the new function to be tested (handle potential NameError in test)
# from genomic_mating.cross_prediction.predictors import calculate_optimal_haploid_value

# Fixture for expected OHV based on sample_parental_markers and sample_marker_effects
@pytest.fixture(scope="module")
def expected_ohv(sample_parental_markers, sample_marker_effects):
    """Calculate expected OHV for each parent."""
    ohv_values = {}
    markers = sample_parental_markers
    effects = sample_marker_effects
    # Align effects to markers
    common_markers = markers.columns.intersection(effects.index)
    markers_aligned = markers[common_markers]
    effects_aligned = effects.loc[common_markers].values

    for parent_id, geno_row in markers_aligned.iterrows():
        parent_ohv = 0.0
        parent_geno = geno_row.values
        for k in range(len(effects_aligned)):
            geno = parent_geno[k]
            effect = effects_aligned[k]
            if geno == 2: # AA
                parent_ohv += effect # Optimal gamete allele is 1
            elif geno == 1: # Aa
                # Optimal gamete allele is 1 if effect > 0, else 0
                parent_ohv += max(0.0, effect)
            # If geno == 0 (aa), optimal gamete allele is 0, adds 0 to sum

        ohv_values[parent_id] = parent_ohv

    return pd.Series(ohv_values, name='OHV')

# Test function for OHV calculation
def test_calculate_optimal_haploid_value(sample_parental_markers, sample_marker_effects, expected_ohv):
    """Test the calculation of Optimal Haploid Value (OHV)."""
    try:
        # Import function inside test or ensure it's imported at top
        from genomic_mating.cross_prediction.predictors import calculate_optimal_haploid_value

        calculated_ohv = calculate_optimal_haploid_value(
            parental_markers=sample_parental_markers,
            marker_effects=sample_marker_effects
        )

        assert isinstance(calculated_ohv, pd.Series), "Output should be a pandas Series"
        assert calculated_ohv.sort_index().index.equals(expected_ohv.sort_index().index), "OHV index mismatch"
        assert calculated_ohv.name == expected_ohv.name, "OHV series name mismatch"

        # Compare floating-point values after aligning by index
        calculated_aligned = calculated_ohv.sort_index()
        expected_aligned = expected_ohv.sort_index()
        assert_allclose(calculated_aligned.values, expected_aligned.values, rtol=1e-5, atol=1e-8)

    except NameError: # Function might not exist yet
         pytest.skip("Function 'calculate_optimal_haploid_value' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")

# TODO: Add error handling tests for OHV (e.g., misaligned markers/effects)
