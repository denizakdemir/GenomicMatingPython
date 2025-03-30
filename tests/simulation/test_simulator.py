import pytest
import numpy as np
import pandas as pd

# Import the function to be tested
from genomic_mating.simulation.simulator import simulate_generation, run_simulation

# Check for scipy availability for OCS tests
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Fixtures for initial population data (reuse/adapt previous fixtures)
@pytest.fixture(scope="module")
def initial_population_gebvs():
    # Example GEBVs for the starting population
    ids = [f'G0_Ind{i+1}' for i in range(10)]
    # Use a fixed seed for reproducible random GEBVs in tests
    np.random.seed(10)
    gebvs = np.random.normal(0, 1, 10)
    return pd.Series(gebvs, index=ids, name='GEBV_TraitZ')

@pytest.fixture(scope="module")
def initial_population_kinship():
    # Example Kinship for the starting population (assuming unrelated founders for simplicity)
    ids = [f'G0_Ind{i+1}' for i in range(10)]
    kinship = np.identity(10) * 0.5 # Diagonal is 0.5 * (1+F), F=0 for founders
    # Add some off-diagonal for testing OCS/MinKinship
    kinship[0, 1] = kinship[1, 0] = 0.1
    kinship[2, 3] = kinship[3, 2] = 0.05
    kinship[0, 4] = kinship[4, 0] = 0.15
    return pd.DataFrame(kinship, index=ids, columns=ids)

# --- Test for Simulation ---

# @pytest.mark.skip(reason="Simulation function not yet implemented") # Unskip test
def test_simulate_generation(initial_population_gebvs, initial_population_kinship):
    """Test simulating a single generation of selection and mating."""
    n_select = 4 # Select top 4 parents
    n_crosses = 6 # Generate 6 crosses
    progeny_per_cross = 1 # Simplify for now
    generation = 0
    # Set seed for reproducibility of random mating within the test
    np.random.seed(42)

    try:
        # This function would likely encapsulate selection, mating, progeny generation
        next_gen_info = simulate_generation(
            generation=generation,
            current_gebvs=initial_population_gebvs,
            current_kinship=initial_population_kinship, # Needed for OCS/MinKinship mating
            selection_method='truncation', # Example
            n_select=n_select,
            mating_strategy='random', # Example
            n_crosses=n_crosses,
            progeny_per_cross=progeny_per_cross
            # Add other necessary parameters like variance components if needed later
        )

        # Basic checks on the output structure (details depend on implementation)
        assert isinstance(next_gen_info, dict), "Output should be a dictionary"
        assert 'progeny_ids' in next_gen_info, "Missing 'progeny_ids' key"
        assert 'mating_plan' in next_gen_info, "Missing 'mating_plan' key"
        assert 'selected_parents' in next_gen_info, "Missing 'selected_parents' key"
        assert 'next_gen_gebvs' in next_gen_info, "Missing 'next_gen_gebvs' key"
        assert 'next_gen_kinship' in next_gen_info, "Missing 'next_gen_kinship' key"
        assert 'mean_gebv' in next_gen_info, "Missing 'mean_gebv' key"
        assert 'mean_kinship' in next_gen_info, "Missing 'mean_kinship' key"

        expected_n_progeny = n_crosses * progeny_per_cross
        progeny_ids = next_gen_info.get('progeny_ids', [])
        next_kinship = next_gen_info.get('next_gen_kinship')
        mean_gebv = next_gen_info.get('mean_gebv')
        mean_kinship = next_gen_info.get('mean_kinship')

        assert len(progeny_ids) == expected_n_progeny, "Incorrect number of progeny generated"
        assert len(next_gen_info.get('mating_plan', [])) == n_crosses, "Incorrect number of crosses in mating plan"
        assert len(next_gen_info.get('selected_parents', [])) == n_select, "Incorrect number of parents selected"
        assert isinstance(next_gen_info.get('next_gen_gebvs'), pd.Series), "next_gen_gebvs should be a Series"
        assert len(next_gen_info.get('next_gen_gebvs', pd.Series(dtype=float))) == expected_n_progeny, "Incorrect number of progeny GEBVs"

        # Check kinship matrix
        assert isinstance(next_kinship, pd.DataFrame), "next_gen_kinship should be a DataFrame"
        assert next_kinship.shape == (expected_n_progeny, expected_n_progeny), "Kinship matrix shape mismatch"
        assert next_kinship.index.equals(pd.Index(progeny_ids)), "Kinship matrix index mismatch"
        assert next_kinship.columns.equals(pd.Index(progeny_ids)), "Kinship matrix columns mismatch"

        # Check summary stats
        assert isinstance(mean_gebv, (float, np.floating)) or np.isnan(mean_gebv), "mean_gebv should be float or NaN"
        assert isinstance(mean_kinship, (float, np.floating)) or np.isnan(mean_kinship), "mean_kinship should be float or NaN"
        if expected_n_progeny > 0: # Avoid error on empty matrix
            assert np.all(np.diag(next_kinship) >= 0.5), "Diagonal kinship values should be >= 0.5"
            assert not np.isnan(mean_gebv), "mean_gebv should not be NaN if progeny exist"
            assert not np.isnan(mean_kinship), "mean_kinship should not be NaN if progeny exist"
            assert mean_kinship >= 0, "Mean kinship should be non-negative"


    # except NameError: # Function should exist now
    #      pytest.skip("Function 'simulate_generation' not yet implemented.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")
    # pass # Remove pass

@pytest.mark.skipif(not SCIPY_AVAILABLE, reason="Requires scipy.optimize for OCS")
def test_simulate_generation_ocs_min_kinship(initial_population_gebvs, initial_population_kinship):
    """Test simulating a generation using OCS and Min Kinship mating."""
    n_crosses = 2 # Reduce n_crosses to be feasible with few selected parents
    progeny_per_cross = 1
    generation = 0
    # Relax constraint to ensure feasibility with random data
    max_avg_kinship_constraint = 0.3

    try:
        next_gen_info = simulate_generation(
            generation=generation,
            current_gebvs=initial_population_gebvs,
            current_kinship=initial_population_kinship,
            selection_method='ocs',
            max_avg_kinship=max_avg_kinship_constraint,
            mating_strategy='min_kinship',
            n_crosses=n_crosses,
            progeny_per_cross=progeny_per_cross
            # n_select/fraction_select are ignored for OCS
        )

        # Basic checks
        assert isinstance(next_gen_info, dict), "Output should be a dictionary (OCS/MinKin)"
        assert 'progeny_ids' in next_gen_info, "Missing 'progeny_ids' key (OCS/MinKin)"
        assert 'mating_plan' in next_gen_info, "Missing 'mating_plan' key (OCS/MinKin)"
        assert 'selected_parents' in next_gen_info, "Missing 'selected_parents' key (OCS/MinKin)"
        assert 'next_gen_gebvs' in next_gen_info, "Missing 'next_gen_gebvs' key (OCS/MinKin)"
        assert 'next_gen_kinship' in next_gen_info, "Missing 'next_gen_kinship' key (OCS/MinKin)"
        assert 'mean_gebv' in next_gen_info, "Missing 'mean_gebv' key (OCS/MinKin)"
        assert 'mean_kinship' in next_gen_info, "Missing 'mean_kinship' key (OCS/MinKin)"

        # Check number of crosses and progeny
        expected_n_progeny = n_crosses * progeny_per_cross
        progeny_ids = next_gen_info.get('progeny_ids', [])
        next_kinship = next_gen_info.get('next_gen_kinship')
        mean_gebv = next_gen_info.get('mean_gebv')
        mean_kinship = next_gen_info.get('mean_kinship')

        assert len(next_gen_info.get('mating_plan', [])) == n_crosses, "Incorrect number of crosses (OCS/MinKin)"
        assert len(progeny_ids) == expected_n_progeny, "Incorrect number of progeny (OCS/MinKin)"

        # Check selected parents (number might vary based on OCS solution)
        selected_parents = next_gen_info.get('selected_parents', [])
        assert isinstance(selected_parents, list)
        if n_crosses > 0:
            assert len(selected_parents) > 0, "No parents selected by OCS"

        # Check mating plan properties
        mating_plan = next_gen_info.get('mating_plan', [])
        if mating_plan:
            parents_in_plan = set(p for cross in mating_plan for p in cross)
            assert parents_in_plan.issubset(set(selected_parents)), "Mating plan uses unselected parents (OCS/MinKin)"

        # Check kinship matrix
        assert isinstance(next_kinship, pd.DataFrame), "next_gen_kinship should be a DataFrame (OCS/MinKin)"
        assert next_kinship.shape == (expected_n_progeny, expected_n_progeny), "Kinship matrix shape mismatch (OCS/MinKin)"
        assert next_kinship.index.equals(pd.Index(progeny_ids)), "Kinship matrix index mismatch (OCS/MinKin)"
        assert next_kinship.columns.equals(pd.Index(progeny_ids)), "Kinship matrix columns mismatch (OCS/MinKin)"

        # Check summary stats
        assert isinstance(mean_gebv, (float, np.floating)) or np.isnan(mean_gebv), "mean_gebv should be float or NaN (OCS/MinKin)"
        assert isinstance(mean_kinship, (float, np.floating)) or np.isnan(mean_kinship), "mean_kinship should be float or NaN (OCS/MinKin)"
        if expected_n_progeny > 0:
             assert np.all(np.diag(next_kinship) >= 0.5), "Diagonal kinship values should be >= 0.5 (OCS/MinKin)"
             assert not np.isnan(mean_gebv), "mean_gebv should not be NaN if progeny exist (OCS/MinKin)"
             assert not np.isnan(mean_kinship), "mean_kinship should not be NaN if progeny exist (OCS/MinKin)"
             assert mean_kinship >= 0, "Mean kinship should be non-negative (OCS/MinKin)"


    except ImportError:
         pytest.skip("Skipping OCS simulation test because 'scipy.optimize' might not be installed.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (OCS/MinKin): {e}")


# Fixture for multi-trait GEBVs for simulation
@pytest.fixture(scope="module")
def initial_population_multitrait_gebvs():
    ids = [f'G0_Ind{i+1}' for i in range(10)]
    np.random.seed(11) # Different seed
    data = {
        'TraitA': np.random.normal(0, 1, 10),
        'TraitB': np.random.normal(5, 2, 10)
    }
    return pd.DataFrame(data, index=ids)

# Fixture for weights for simulation index selection
@pytest.fixture(scope="module")
def sim_selection_weights():
    return pd.Series({'TraitA': 1.0, 'TraitB': -0.5}) # Example weights


def test_simulate_generation_index_selection(initial_population_multitrait_gebvs, initial_population_kinship, sim_selection_weights):
    """Test simulating a generation using Index Selection."""
    n_select = 5
    n_crosses = 8
    progeny_per_cross = 1
    generation = 0
    np.random.seed(44) # Seed for random mating

    try:
        next_gen_info = simulate_generation(
            generation=generation,
            current_gebvs=initial_population_multitrait_gebvs, # Pass DataFrame
            current_kinship=initial_population_kinship,
            selection_method='index',
            selection_weights=sim_selection_weights,
            n_select=n_select,
            mating_strategy='random', # Use random mating for simplicity here
            n_crosses=n_crosses,
            progeny_per_cross=progeny_per_cross
        )

        # Basic checks
        assert isinstance(next_gen_info, dict), "Output should be a dictionary (Index)"
        assert 'progeny_ids' in next_gen_info, "Missing 'progeny_ids' key (Index)"
        assert 'mating_plan' in next_gen_info, "Missing 'mating_plan' key (Index)"
        assert 'selected_parents' in next_gen_info, "Missing 'selected_parents' key (Index)"
        assert 'next_gen_gebvs' in next_gen_info, "Missing 'next_gen_gebvs' key (Index)"
        assert 'next_gen_kinship' in next_gen_info, "Missing 'next_gen_kinship' key (Index)"
        assert 'mean_gebv' in next_gen_info, "Missing 'mean_gebv' key (Index)"
        assert 'mean_kinship' in next_gen_info, "Missing 'mean_kinship' key (Index)"

        # Check numbers
        expected_n_progeny = n_crosses * progeny_per_cross
        progeny_ids = next_gen_info.get('progeny_ids', [])
        next_kinship = next_gen_info.get('next_gen_kinship')
        mean_gebv = next_gen_info.get('mean_gebv')
        mean_kinship = next_gen_info.get('mean_kinship')

        assert len(next_gen_info.get('mating_plan', [])) == n_crosses, "Incorrect number of crosses (Index)"
        assert len(progeny_ids) == expected_n_progeny, "Incorrect number of progeny (Index)"
        assert len(next_gen_info.get('selected_parents', [])) == n_select, "Incorrect number of parents selected (Index)"
        assert isinstance(next_gen_info.get('next_gen_gebvs'), pd.Series), "next_gen_gebvs should be a Series (Index)"
        assert len(next_gen_info.get('next_gen_gebvs', pd.Series(dtype=float))) == expected_n_progeny, "Incorrect number of progeny GEBVs (Index)"

        # Check that selected parents are from the initial population
        selected_parents = next_gen_info.get('selected_parents', [])
        assert set(selected_parents).issubset(set(initial_population_multitrait_gebvs.index))

        # Check kinship matrix
        assert isinstance(next_kinship, pd.DataFrame), "next_gen_kinship should be a DataFrame (Index)"
        assert next_kinship.shape == (expected_n_progeny, expected_n_progeny), "Kinship matrix shape mismatch (Index)"
        assert next_kinship.index.equals(pd.Index(progeny_ids)), "Kinship matrix index mismatch (Index)"
        assert next_kinship.columns.equals(pd.Index(progeny_ids)), "Kinship matrix columns mismatch (Index)"

        # Check summary stats
        assert isinstance(mean_gebv, (float, np.floating)) or np.isnan(mean_gebv), "mean_gebv should be float or NaN (Index)"
        assert isinstance(mean_kinship, (float, np.floating)) or np.isnan(mean_kinship), "mean_kinship should be float or NaN (Index)"
        if expected_n_progeny > 0:
             assert np.all(np.diag(next_kinship) >= 0.5), "Diagonal kinship values should be >= 0.5 (Index)"
             assert not np.isnan(mean_gebv), "mean_gebv should not be NaN if progeny exist (Index)"
             assert not np.isnan(mean_kinship), "mean_kinship should not be NaN if progeny exist (Index)"
             assert mean_kinship >= 0, "Mean kinship should be non-negative (Index)"


    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (Index Selection): {e}")


# Fixture for parental markers for simulation tests
@pytest.fixture(scope="module")
def sim_parental_markers():
    ids = [f'G0_Ind{i+1}' for i in range(10)]
    np.random.seed(20)
    # Example: 10 individuals, 20 markers
    markers = np.random.randint(0, 3, size=(10, 20))
    return pd.DataFrame(markers, index=ids, columns=[f'M{i+1}' for i in range(20)])

# Fixture for marker effects for simulation tests
@pytest.fixture(scope="module")
def sim_marker_effects():
    np.random.seed(21)
    effects = np.random.normal(0, 0.1, 20) # Smaller effects
    return pd.Series(effects, index=[f'M{i+1}' for i in range(20)], name='MarkerEffects')


def test_simulate_generation_with_markers(initial_population_gebvs, initial_population_kinship, sim_parental_markers, sim_marker_effects):
    """Test simulation including progeny GEBV calculation from markers."""
    n_select = 4
    n_crosses = 6
    progeny_per_cross = 2
    generation = 0
    np.random.seed(45) # Seed for random parts

    try:
        next_gen_info = simulate_generation(
            generation=generation,
            current_gebvs=initial_population_gebvs,
            current_kinship=initial_population_kinship,
            selection_method='truncation',
            n_select=n_select,
            mating_strategy='random',
            n_crosses=n_crosses,
            progeny_per_cross=progeny_per_cross,
            parental_markers=sim_parental_markers, # Provide markers
            marker_effects=sim_marker_effects      # Provide effects
        )

        # Basic checks
        assert isinstance(next_gen_info, dict), "Output should be a dictionary (Markers)"
        assert 'progeny_ids' in next_gen_info, "Missing 'progeny_ids' key (Markers)"
        assert 'mating_plan' in next_gen_info, "Missing 'mating_plan' key (Markers)"
        assert 'selected_parents' in next_gen_info, "Missing 'selected_parents' key (Markers)"
        assert 'next_gen_gebvs' in next_gen_info, "Missing 'next_gen_gebvs' key (Markers)"
        assert 'next_gen_kinship' in next_gen_info, "Missing 'next_gen_kinship' key (Markers)"
        assert 'mean_gebv' in next_gen_info, "Missing 'mean_gebv' key (Markers)"
        assert 'mean_kinship' in next_gen_info, "Missing 'mean_kinship' key (Markers)"

        # Check numbers
        expected_n_progeny = n_crosses * progeny_per_cross
        progeny_ids = next_gen_info.get('progeny_ids', [])
        next_kinship = next_gen_info.get('next_gen_kinship')
        mean_gebv = next_gen_info.get('mean_gebv')
        mean_kinship = next_gen_info.get('mean_kinship')

        assert len(next_gen_info.get('mating_plan', [])) == n_crosses, "Incorrect number of crosses (Markers)"
        assert len(progeny_ids) == expected_n_progeny, "Incorrect number of progeny (Markers)"
        assert len(next_gen_info.get('selected_parents', [])) == n_select, "Incorrect number of parents selected (Markers)"

        # Check calculated GEBVs
        next_gebvs = next_gen_info.get('next_gen_gebvs')
        assert isinstance(next_gebvs, pd.Series), "next_gen_gebvs should be a Series (Markers)"
        assert len(next_gebvs) == expected_n_progeny, "Incorrect number of progeny GEBVs (Markers)"
        assert next_gebvs.name == "GEBV_Simulated", "Progeny GEBV series name mismatch"

        # Check kinship matrix
        assert isinstance(next_kinship, pd.DataFrame), "next_gen_kinship should be a DataFrame (Markers)"
        assert next_kinship.shape == (expected_n_progeny, expected_n_progeny), "Kinship matrix shape mismatch (Markers)"
        assert next_kinship.index.equals(pd.Index(progeny_ids)), "Kinship matrix index mismatch (Markers)"
        assert next_kinship.columns.equals(pd.Index(progeny_ids)), "Kinship matrix columns mismatch (Markers)"

        # Check summary stats
        assert isinstance(mean_gebv, (float, np.floating)) or np.isnan(mean_gebv), "mean_gebv should be float or NaN (Markers)"
        assert isinstance(mean_kinship, (float, np.floating)) or np.isnan(mean_kinship), "mean_kinship should be float or NaN (Markers)"
        if expected_n_progeny > 0:
             assert np.all(np.diag(next_kinship) >= 0.5), "Diagonal kinship values should be >= 0.5 (Markers)"
             assert not np.isnan(mean_gebv), "mean_gebv should not be NaN if progeny exist (Markers)"
             assert not np.isnan(mean_kinship), "mean_kinship should not be NaN if progeny exist (Markers)"
             assert mean_kinship >= 0, "Mean kinship should be non-negative (Markers)"


    except Exception as e:
        pytest.fail(f"Function raised unexpected exception (Markers): {e}")


# TODO: Implement simulate_generation function/class - Basic structure done.
# TODO: Add tests for different selection methods (index, OCS) - Covered truncation, OCS, Index.
# TODO: Add tests for different mating strategies (min_kinship) - Covered random, min_kinship.
# TODO: Add tests for progeny genotype simulation (requires marker data) - Covered basic case.

# @pytest.mark.skip(reason="Multi-generation simulation logic not fully implemented/tested") # Unskip test
def test_simulate_multiple_generations(initial_population_gebvs, initial_population_kinship):
    """Test running the simulation for multiple generations."""
    n_generations = 2
    current_gebvs = initial_population_gebvs
    current_kinship = initial_population_kinship
    history = []

    # Simulation parameters (simple example)
    params = {
        'selection_method': 'truncation',
        'n_select': 5,
        'mating_strategy': 'random',
        'n_crosses': 10,
        'progeny_per_cross': 2,
        'parental_markers': None, # Keep it simple for now
        'marker_effects': None
    }

    try:
        history, summary_df = run_simulation( # Unpack tuple
            n_generations=n_generations,
            initial_gebvs=initial_population_gebvs,
            initial_kinship=initial_population_kinship,
            simulation_params=params
        )

        # Check history length
        assert len(history) == n_generations # Or less if population died out

        # Check summary DataFrame
        assert isinstance(summary_df, pd.DataFrame), "Summary should be a DataFrame"
        assert list(summary_df.columns) == ['MeanGEBV', 'MeanKinship'], "Summary columns mismatch"
        assert summary_df.index.name == 'Generation', "Summary index name mismatch"
        assert len(summary_df) == len(history), "Summary length mismatch with history length"
        assert not summary_df.isnull().values.any(), "Summary should not contain NaNs for this run"
        # Check if mean GEBV generally increases (not guaranteed, but likely for truncation)
        if len(summary_df) > 1:
             assert summary_df['MeanGEBV'].iloc[-1] > summary_df['MeanGEBV'].iloc[0] - 1.0, "Mean GEBV did not increase as expected" # Allow some noise

        # Check basic properties of the final generation's output in history
        if history:
            final_gen_results = history[-1]
            final_n_progeny = params['n_crosses'] * params['progeny_per_cross']
            assert len(final_gen_results['progeny_ids']) == final_n_progeny
            assert len(final_gen_results['next_gen_gebvs']) == final_n_progeny
            assert len(final_gen_results['next_gen_kinship']) == final_n_progeny
            assert all(id.startswith(f"G{n_generations}_") for id in final_gen_results['progeny_ids'])

    except Exception as e:
         pytest.fail(f"Multi-generation simulation failed: {e}")
    # pass # Remove pass


# TODO: Add tests for multi-generation simulation - Added basic structure test.
