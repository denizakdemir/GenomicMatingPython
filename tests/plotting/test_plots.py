import pytest
import pytest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # Import seaborn
from genomic_mating.plotting import plots


# Test for the first plotting function
def test_plot_gain_inbreeding_over_generations_runs():
    """
    Test if the plot_gain_inbreeding_over_generations function
    can be called without raising errors with basic data.
    """
    # Dummy data representing simulation results over generations
    data = {
        'generation': np.arange(10),
        'mean_gain': np.linspace(0, 5, 10) + np.random.rand(10) * 0.5,
        'mean_inbreeding': np.linspace(0, 0.1, 10) + np.random.rand(10) * 0.01
    }
    df = pd.DataFrame(data)

    try:
        # Call the function, disable showing the plot during tests
        ax = plots.plot_gain_inbreeding_over_generations(df, show_plot=False)
        # Check if the function returned a matplotlib Axes object
        assert isinstance(ax, plt.Axes)
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_gain_inbreeding_over_generations raised an exception: {e}")


# Test for Pareto plot (Gain vs Inbreeding)
def test_plot_pareto_gain_inbreeding_runs():
    """
    Test if the plot_pareto_gain_inbreeding function
    can be called without raising errors with basic data.
    """
    # Dummy data for potential crosses
    data = {
        'predicted_gain': np.random.rand(50) * 10,
        'predicted_inbreeding': np.random.rand(50) * 0.2
    }
    # Add some clearly non-optimal points
    data['predicted_gain'][::5] *= 0.5 # Lower gain
    data['predicted_inbreeding'][::5] += 0.1 # Higher inbreeding
    # Ensure the DataFrame has a unique index for the function
    df = pd.DataFrame(data, index=[f"cross_{i}" for i in range(len(data['predicted_gain']))])

    try:
        # Call the function, disable showing the plot during tests
        ax = plots.plot_pareto_gain_inbreeding(df, show_plot=False)
        # Check if the function returned a matplotlib Axes object
        assert isinstance(ax, plt.Axes)
        # Check if the plot has the expected labels (basic check)
        assert "Predicted Inbreeding" in ax.get_xlabel()
        assert "Predicted Genetic Gain" in ax.get_ylabel()
        assert len(ax.collections) >= 1 # Should have at least one scatter plot collection
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_pareto_gain_inbreeding raised an exception: {e}")


# Test for 3D Pareto plot (Gain, Inbreeding, Usefulness)
def test_plot_pareto_3d_runs():
    """
    Test if the plot_pareto_3d function
    can be called without raising errors with basic data.
    """
    # Dummy data for potential crosses with a third objective
    data = {
        'predicted_gain': np.random.rand(60) * 10,
        'predicted_inbreeding': np.random.rand(60) * 0.2,
        'predicted_usefulness': np.random.rand(60) * 5 # Example third objective
    }
    # Add some clearly non-optimal points
    data['predicted_gain'][::6] *= 0.5
    data['predicted_inbreeding'][::6] += 0.1
    data['predicted_usefulness'][::6] *= 0.4

    df = pd.DataFrame(data, index=[f"cross_{i}" for i in range(len(data['predicted_gain']))])

    try:
        # Import Axes3D for type checking
        from mpl_toolkits.mplot3d import Axes3D
        # Call the function, disable showing the plot during tests
        # Specify columns and which to maximize (gain, usefulness)
        ax = plots.plot_pareto_3d(
            df,
            obj1_col='predicted_inbreeding',
            obj2_col='predicted_gain',
            obj3_col='predicted_usefulness',
            maximize_cols=['predicted_gain', 'predicted_usefulness'],
            show_plot=False
        )
        # Check if the function returned a matplotlib 3D Axes object
        assert isinstance(ax, Axes3D)
        # Check if the plot has the expected labels (basic check)
        assert "Inbreeding" in ax.get_xlabel()
        assert "Gain" in ax.get_ylabel()
        assert "Usefulness" in ax.get_zlabel()
        assert len(ax.collections) >= 1 # Should have at least one scatter plot collection
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_pareto_3d raised an exception: {e}")


# Test for Relationship Heatmap
def test_plot_relationship_heatmap_runs():
    """
    Test if the plot_relationship_heatmap function
    can be called without raising errors with basic data.
    """
    # Dummy relationship matrix (e.g., GRM)
    n_individuals = 10
    # Create a symmetric matrix with values roughly between 0 and 2
    grm_data = np.random.rand(n_individuals, n_individuals) * 1.5
    grm_data = (grm_data + grm_data.T) / 2 # Make symmetric
    np.fill_diagonal(grm_data, np.random.uniform(0.8, 1.2, n_individuals)) # Diagonal elements around 1
    
    individual_ids = [f"ID_{i+1}" for i in range(n_individuals)]
    grm_df = pd.DataFrame(grm_data, index=individual_ids, columns=individual_ids)

    try:
        # Call the function, disable showing the plot during tests
        # Use annot=True for small matrix to test annotation formatting
        ax = plots.plot_relationship_heatmap(grm_df, show_plot=False, annot=True, figsize=(8,6))
        # Check if the function returned a matplotlib Axes object
        assert isinstance(ax, plt.Axes)
        # Check if it has heatmap elements (e.g., QuadMesh)
        assert len(ax.collections) > 0 and isinstance(ax.collections[0], plt.cm.ScalarMappable)
        # Check if annotations were created (if annot=True)
        assert len(ax.texts) == n_individuals * n_individuals
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_relationship_heatmap raised an exception: {e}")


# Test for Multitrait Distribution Plot (Pair Plot)
def test_plot_multitrait_distribution_runs():
    """
    Test if the plot_multitrait_distribution function
    can be called without raising errors with basic data.
    """
    # Dummy data with multiple predicted traits
    n_individuals = 50
    data = {
        'Trait1_GEBV': np.random.randn(n_individuals) * 2 + 10,
        'Trait2_GEBV': np.random.randn(n_individuals) * 1.5 + 5,
        'Trait3_GEBV': np.random.randn(n_individuals) * 3 - 2,
        'Category': np.random.choice(['A', 'B'], n_individuals) # Optional hue variable
    }
    df = pd.DataFrame(data, index=[f"Ind_{i}" for i in range(n_individuals)])
    trait_cols = ['Trait1_GEBV', 'Trait2_GEBV', 'Trait3_GEBV']

    try:
        # Call the function, disable showing the plot during tests
        # Test with hue as well
        pair_grid = plots.plot_multitrait_distribution(
            df,
            trait_cols=trait_cols,
            hue_col='Category',
            show_plot=False,
            diag_kind='kde' # Example of passing extra kwarg
        )
        # Check if the function returned a seaborn PairGrid object
        assert isinstance(pair_grid, sns.PairGrid)
        # Check basic properties of the grid
        assert len(pair_grid.axes) == len(trait_cols) # Grid dimensions
        assert len(pair_grid.axes[0]) == len(trait_cols)
        # Close the plot figure explicitly after checking
        plt.close(pair_grid.fig)
    except Exception as e:
        pytest.fail(f"plot_multitrait_distribution raised an exception: {e}")


# Test for Optimal Contributions Plot
def test_plot_optimal_contributions_runs():
    """
    Test if the plot_optimal_contributions function
    can be called without raising errors with basic data.
    """
    # Dummy data for optimal contributions
    n_parents = 15
    parent_ids = [f"Parent_{i+1}" for i in range(n_parents)]
    contributions = np.random.dirichlet(np.ones(n_parents)) * 100 # Percentages
    contributions_series = pd.Series(contributions, index=parent_ids, name='Contribution (%)')
    # Include some zero contributions
    contributions_series.iloc[::3] = 0
    contributions_series = contributions_series.sort_values(ascending=False)

    try:
        # Call the function, disable showing the plot during tests
        ax = plots.plot_optimal_contributions(contributions_series, show_plot=False)
        # Check if the function returned a matplotlib Axes object
        assert isinstance(ax, plt.Axes)
        # Check basic properties
        assert "Parent ID" in ax.get_xlabel()
        assert "Contribution (%)" in ax.get_ylabel()
        assert len(ax.patches) == n_parents # Should have one bar per parent
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_optimal_contributions raised an exception: {e}")


# Test for Mating Network Plot
def test_plot_mating_network_runs():
    """
    Test if the plot_mating_network function
    can be called without raising errors with basic data.
    """
    # Dummy data for mating plan (list of pairs)
    n_parents = 10
    parent_ids = [f"P{i}" for i in range(n_parents)]
    mating_plan = []
    for i in range(n_parents // 2):
        # Create some crosses, avoiding selfing for simplicity
        p1 = parent_ids[i]
        p2 = parent_ids[n_parents - 1 - i]
        mating_plan.append((p1, p2))
        # Add a few more complex connections
        if i > 0:
            mating_plan.append((p1, parent_ids[i-1]))

    # Optional: Dummy node attributes (e.g., breeding values)
    node_attributes = pd.Series(np.random.rand(n_parents) * 5, index=parent_ids, name='GEBV')

    try:
        # Call the function, disable showing the plot during tests
        ax = plots.plot_mating_network(
            mating_plan,
            node_attributes=node_attributes,
            node_size_attr='GEBV', # Size nodes by GEBV
            show_plot=False
        )
        # Check if the function returned a matplotlib Axes object
        assert isinstance(ax, plt.Axes)
        # Check if nodes and edges were drawn (indirectly via collections)
        # NetworkX plots often create PathCollections for nodes and LineCollections for edges
        assert len(ax.collections) >= 2 # Expect at least nodes and edges
        # Close the plot figure explicitly after checking
        plt.close(ax.figure)
    except Exception as e:
        pytest.fail(f"plot_mating_network raised an exception: {e}")
