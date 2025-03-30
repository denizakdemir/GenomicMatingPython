import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from typing import Optional, Union, Tuple, List

from genomic_mating.optimization.multi_objective import non_dominated_sort

def plot_gain_inbreeding_over_generations(
    simulation_summary: pd.DataFrame,
    gain_col: str = 'mean_gain',
    inbreeding_col: str = 'mean_inbreeding',
    generation_col: str = 'generation',
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    title: str = 'Genetic Gain and Inbreeding Over Generations',
    show_plot: bool = True,
) -> Optional[plt.Axes]:
    """
    Plots the mean genetic gain and mean inbreeding coefficient over generations.

    Args:
        simulation_summary: DataFrame containing simulation results per generation.
                            Must include columns for generation number, mean genetic
                            gain, and mean inbreeding coefficient.
        gain_col: Name of the column representing mean genetic gain.
        inbreeding_col: Name of the column representing mean inbreeding.
        generation_col: Name of the column representing the generation number.
        output_path: Optional path to save the plot image file. If None,
                     the plot is not saved to a file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        show_plot: If True, display the plot using plt.show().

    Returns:
        The matplotlib Axes object containing the plot, or None if an error occurs.
        Returns the Axes object even if show_plot is True or output_path is set.
    """
    required_cols = [generation_col, gain_col, inbreeding_col]
    if not all(col in simulation_summary.columns for col in required_cols):
        missing = [col for col in required_cols if col not in simulation_summary.columns]
        print(f"Error: Missing required columns in DataFrame: {missing}")
        return None

    try:
        sns.set_style("whitegrid")
        fig, ax1 = plt.subplots(figsize=figsize)

        # Plot Gain on the primary y-axis
        color = 'tab:blue'
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Mean Genetic Gain', color=color)
        ax1.plot(simulation_summary[generation_col], simulation_summary[gain_col], color=color, marker='o', label='Mean Gain')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, axis='y', linestyle='--', alpha=0.7) # Ensure grid lines are visible

        # Create a secondary y-axis for Inbreeding
        ax2 = ax1.twinx()
        color = 'tab:red'
        ax2.set_ylabel('Mean Inbreeding Coefficient', color=color)
        ax2.plot(simulation_summary[generation_col], simulation_summary[inbreeding_col], color=color, marker='s', linestyle='--', label='Mean Inbreeding')
        ax2.tick_params(axis='y', labelcolor=color)
        # Set y-limits for inbreeding, e.g., from 0 to a reasonable max like 0.5 or 1.0
        # This prevents the scale from becoming too large if inbreeding is low.
        max_inbreeding = simulation_summary[inbreeding_col].max()
        ax2.set_ylim(0, max(max_inbreeding * 1.1, 0.05)) # Ensure a minimum range

        # Add title and legend
        plt.title(title)
        # Combine legends from both axes
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc='upper left')

        fig.tight_layout() # Adjust layout to prevent labels overlapping

        # Save the plot if output_path is provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        # Show the plot if requested
        if show_plot:
            plt.show()
        else:
             plt.close(fig) # Close the figure if not showing to free memory

        return ax1 # Return the primary axes object

    except Exception as e:
        print(f"An error occurred during plotting: {e}")
        # Ensure the plot is closed in case of error before saving/showing
        if 'fig' in locals() and plt.fignum_exists(fig.number):
             plt.close(fig)
        return None

# Add other plotting functions here later
# def plot_pareto_gain_inbreeding(...)
def plot_pareto_gain_inbreeding(
    cross_predictions: pd.DataFrame,
    gain_col: str = 'predicted_gain',
    inbreeding_col: str = 'predicted_inbreeding',
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 8),
    title: str = 'Pareto Front: Genetic Gain vs. Inbreeding',
    show_plot: bool = True,
) -> Optional[plt.Axes]:
    """
    Plots potential crosses, highlighting the Pareto optimal front for
    maximizing genetic gain and minimizing inbreeding.

    Args:
        cross_predictions: DataFrame where rows are potential crosses (indexed by
                           a unique ID, e.g., 'cross_id') and columns include
                           predicted genetic gain and predicted inbreeding.
        gain_col: Name of the column representing predicted genetic gain.
        inbreeding_col: Name of the column representing predicted inbreeding.
        output_path: Optional path to save the plot image file. If None,
                     the plot is not saved to a file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        show_plot: If True, display the plot using plt.show().

    Returns:
        The matplotlib Axes object containing the plot, or None if an error occurs.
    """
    required_cols = [gain_col, inbreeding_col]
    if not all(col in cross_predictions.columns for col in required_cols):
        missing = [col for col in required_cols if col not in cross_predictions.columns]
        print(f"Error: Missing required columns in DataFrame: {missing}")
        return None
    if cross_predictions.empty:
        print("Error: Input DataFrame 'cross_predictions' is empty.")
        return None

    try:
        # Prepare data for non-dominated sort (maximize gain, minimize inbreeding)
        objectives_df = cross_predictions[[gain_col, inbreeding_col]].copy()
        
        # Ensure index is unique and suitable for tracking solutions
        if not objectives_df.index.is_unique:
             # If index is not unique, reset it and use the new integer index
             print("Warning: DataFrame index is not unique. Resetting index for Pareto analysis.")
             objectives_df = objectives_df.reset_index(drop=True)
             # Keep track of original data for plotting
             plot_data = cross_predictions[[gain_col, inbreeding_col]].reset_index(drop=True)
        else:
             plot_data = cross_predictions[[gain_col, inbreeding_col]]


        # Find the Pareto front (Front 1)
        # non_dominated_sort assumes minimization by default.
        # We want to maximize gain, so we list it in maximize_objectives.
        fronts = non_dominated_sort(objectives_df, maximize_objectives=[gain_col])

        if not fronts: # Should not happen if input wasn't empty, but check anyway
            print("Error: Non-dominated sort returned no fronts.")
            return None

        pareto_front_indices = fronts[0] # Indices of solutions in the first front

        # Create the plot
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=figsize)

        # Plot all potential crosses
        ax.scatter(
            plot_data[inbreeding_col],
            plot_data[gain_col],
            alpha=0.6,
            label='Dominated Crosses',
            c='grey'
        )

        # Highlight the Pareto front crosses
        if pareto_front_indices: # Check if the front is not empty
            pareto_df = plot_data.loc[pareto_front_indices]
            ax.scatter(
                pareto_df[inbreeding_col],
                pareto_df[gain_col],
                c='red',
                label='Pareto Optimal Crosses',
                s=50, # Make Pareto points slightly larger
                edgecolor='black'
            )
            # Optionally, draw lines connecting Pareto points (sorted by inbreeding)
            pareto_df_sorted = pareto_df.sort_values(by=inbreeding_col)
            ax.plot(
                pareto_df_sorted[inbreeding_col],
                pareto_df_sorted[gain_col],
                color='red',
                linestyle='--',
                alpha=0.7
            )


        # Add labels and title
        ax.set_xlabel(f'Predicted Inbreeding ({inbreeding_col})')
        ax.set_ylabel(f'Predicted Genetic Gain ({gain_col})')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)

        fig.tight_layout()

        # Save or show plot
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return ax

    except Exception as e:
        print(f"An error occurred during plotting: {e}")
        if 'fig' in locals() and plt.fignum_exists(fig.number):
            plt.close(fig)
        return None


from mpl_toolkits.mplot3d import Axes3D # Import needed for 3D plotting

def plot_pareto_3d(
    cross_predictions: pd.DataFrame,
    obj1_col: str, # e.g., 'predicted_inbreeding' (often minimized)
    obj2_col: str, # e.g., 'predicted_gain' (often maximized)
    obj3_col: str, # e.g., 'predicted_usefulness' (often maximized)
    maximize_cols: Optional[List[str]] = None, # Specify which cols to maximize
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = '3D Pareto Front',
    show_plot: bool = True,
) -> Optional[Axes3D]:
    """
    Plots potential crosses in 3D, highlighting the Pareto optimal front
    for three objectives.

    Args:
        cross_predictions: DataFrame with potential crosses and objective values.
        obj1_col: Name of the column for the first objective (plotted on x-axis).
        obj2_col: Name of the column for the second objective (plotted on y-axis).
        obj3_col: Name of the column for the third objective (plotted on z-axis).
        maximize_cols: List of column names to maximize. Others are assumed minimized.
                       Defaults to maximizing obj2_col and obj3_col if not provided,
                       assuming obj1_col is like inbreeding (minimize).
        output_path: Optional path to save the plot image file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        show_plot: If True, display the plot using plt.show().

    Returns:
        The matplotlib 3D Axes object containing the plot, or None if an error occurs.
    """
    required_cols = [obj1_col, obj2_col, obj3_col]
    if not all(col in cross_predictions.columns for col in required_cols):
        missing = [col for col in required_cols if col not in cross_predictions.columns]
        print(f"Error: Missing required columns in DataFrame: {missing}")
        return None
    if cross_predictions.empty:
        print("Error: Input DataFrame 'cross_predictions' is empty.")
        return None

    # Default maximization behavior if not specified
    if maximize_cols is None:
        maximize_cols = [obj2_col, obj3_col] # Common case: max gain, max usefulness

    try:
        # Prepare data for non-dominated sort
        objectives_df = cross_predictions[required_cols].copy()

        # Ensure index is unique
        if not objectives_df.index.is_unique:
             print("Warning: DataFrame index is not unique. Resetting index for Pareto analysis.")
             objectives_df = objectives_df.reset_index(drop=True)
             plot_data = cross_predictions[required_cols].reset_index(drop=True)
        else:
             plot_data = cross_predictions[required_cols]

        # Find the Pareto front (Front 1)
        fronts = non_dominated_sort(objectives_df, maximize_objectives=maximize_cols)

        if not fronts:
            print("Error: Non-dominated sort returned no fronts.")
            return None

        pareto_front_indices = fronts[0]

        # Create the 3D plot
        sns.set_style("whitegrid")
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Plot all potential crosses
        ax.scatter(
            plot_data[obj1_col],
            plot_data[obj2_col],
            plot_data[obj3_col],
            alpha=0.4,
            label='Dominated Crosses',
            c='grey',
            depthshade=True # Adds depth perception
        )

        # Highlight the Pareto front crosses
        if pareto_front_indices:
            pareto_df = plot_data.loc[pareto_front_indices]
            ax.scatter(
                pareto_df[obj1_col],
                pareto_df[obj2_col],
                pareto_df[obj3_col],
                c='red',
                label='Pareto Optimal Crosses',
                s=60, # Make Pareto points larger
                edgecolor='black',
                depthshade=True
            )

        # Add labels and title
        ax.set_xlabel(f'{obj1_col.replace("_", " ").title()}')
        ax.set_ylabel(f'{obj2_col.replace("_", " ").title()}')
        ax.set_zlabel(f'{obj3_col.replace("_", " ").title()}')
        ax.set_title(title)
        ax.legend()

        # Improve layout and viewing angle if desired
        # ax.view_init(elev=20., azim=-35) # Example view angle adjustment
        fig.tight_layout()

        # Save or show plot
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return ax

    except Exception as e:
        print(f"An error occurred during 3D plotting: {e}")
        if 'fig' in locals() and plt.fignum_exists(fig.number):
            plt.close(fig)
        return None


def plot_relationship_heatmap(
    relationship_matrix: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = 'Relationship Matrix Heatmap',
    cmap: str = 'viridis', # Colormap (e.g., 'viridis', 'coolwarm', 'YlGnBu')
    annot: bool = False, # Whether to annotate cells with values (use for small matrices)
    fmt: str = ".2f", # Format string for annotations if annot=True
    show_plot: bool = True,
) -> Optional[plt.Axes]:
    """
    Plots a heatmap of the relationship matrix (e.g., GRM or pedigree A matrix).

    Args:
        relationship_matrix: DataFrame containing the square, symmetric relationship
                             matrix, with index and columns representing individual IDs.
        output_path: Optional path to save the plot image file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        cmap: Colormap to use for the heatmap.
        annot: If True, write the data value in each cell. Recommended only for
               small matrices.
        fmt: String formatting code to use when adding annotations.
        show_plot: If True, display the plot using plt.show().

    Returns:
        The matplotlib Axes object containing the heatmap, or None if an error occurs.
    """
    if not isinstance(relationship_matrix, pd.DataFrame):
        print("Error: Input 'relationship_matrix' must be a pandas DataFrame.")
        return None
    if relationship_matrix.empty:
        print("Error: Input DataFrame 'relationship_matrix' is empty.")
        return None
    if relationship_matrix.shape[0] != relationship_matrix.shape[1]:
        print("Error: Input DataFrame must be square.")
        return None
    # Optional: Check for symmetry? Could be slow for large matrices.
    # if not np.allclose(relationship_matrix.values, relationship_matrix.values.T):
    #     print("Warning: Input matrix may not be symmetric.")

    try:
        # Determine appropriate figure size if not provided, based on matrix size
        # This is a simple heuristic, might need adjustment
        if figsize is None:
            base_size = 8
            scale_factor = max(1, relationship_matrix.shape[0] / 20)
            figsize = (base_size * scale_factor, base_size * scale_factor * 0.8)

        plt.figure(figsize=figsize)
        ax = sns.heatmap(
            relationship_matrix,
            annot=annot,
            fmt=fmt,
            cmap=cmap,
            linewidths=.5,
            linecolor='lightgray',
            cbar_kws={'shrink': .7} # Adjust color bar size
        )
        plt.title(title, fontsize=14)
        # Improve tick label visibility for large matrices if needed
        if relationship_matrix.shape[0] > 50:
             ax.tick_params(axis='both', which='major', labelsize=8)
             plt.xticks(rotation=90) # Rotate x-axis labels if many individuals
             plt.yticks(rotation=0)
        else:
             ax.tick_params(axis='both', which='major', labelsize=10)

        plt.tight_layout() # Adjust layout

        # Save or show plot
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            plt.close(plt.gcf()) # Close the current figure

        return ax

    except Exception as e:
        print(f"An error occurred during heatmap plotting: {e}")
        if plt.fignum_exists(plt.gcf().number): # Check if figure exists before closing
            plt.close(plt.gcf())
        return None


def plot_multitrait_distribution(
    data: pd.DataFrame,
    trait_cols: List[str],
    hue_col: Optional[str] = None,
    output_path: Optional[str] = None,
    title: Optional[str] = 'Pairwise Trait Distributions', # Optional overall title
    diag_kind: str = 'auto', # Kind of plot for diagonal ('auto', 'hist', 'kde')
    kind: str = 'scatter', # Kind of plot for off-diagonal ('scatter', 'kde', 'hist', 'reg')
    show_plot: bool = True,
    **pairplot_kwargs # Allow passing additional kwargs to seaborn.pairplot
) -> Optional[sns.PairGrid]:
    """
    Plots pairwise relationships and distributions for multiple traits using seaborn.pairplot.

    Args:
        data: DataFrame containing the trait data and optionally a hue variable.
        trait_cols: List of column names representing the traits to plot.
        hue_col: Optional column name to use for coloring points/distributions.
        output_path: Optional path to save the plot image file.
        title: Optional super title for the entire plot grid.
        diag_kind: Kind of plot for the diagonal subplots.
        kind: Kind of plot for the off-diagonal subplots.
        show_plot: If True, display the plot using plt.show().
        **pairplot_kwargs: Additional keyword arguments passed directly to
                           seaborn.pairplot (e.g., plot_kws, diag_kws).

    Returns:
        The seaborn PairGrid object, or None if an error occurs.
    """
    required_cols = trait_cols + ([hue_col] if hue_col else [])
    if not all(col in data.columns for col in required_cols):
        missing = [col for col in required_cols if col not in data.columns]
        print(f"Error: Missing required columns in DataFrame: {missing}")
        return None
    if data.empty:
        print("Error: Input DataFrame 'data' is empty.")
        return None
    if not trait_cols:
        print("Error: 'trait_cols' list cannot be empty.")
        return None

    try:
        # Create the pairplot
        pair_grid = sns.pairplot(
            data,
            vars=trait_cols,
            hue=hue_col,
            kind=kind,
            diag_kind=diag_kind,
            **pairplot_kwargs
        )

        # Add overall title if provided
        if title:
            pair_grid.fig.suptitle(title, y=1.02) # Adjust y to prevent overlap

        # Save or show plot
        if output_path:
            # Use the figure associated with the PairGrid to save
            pair_grid.fig.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            # Close the figure associated with the PairGrid
            plt.close(pair_grid.fig)

        return pair_grid

    except Exception as e:
        print(f"An error occurred during pairplot generation: {e}")
        # Attempt to close figure if it exists
        if 'pair_grid' in locals() and hasattr(pair_grid, 'fig') and plt.fignum_exists(pair_grid.fig.number):
             plt.close(pair_grid.fig)
        elif plt.gcf().number is not None and plt.fignum_exists(plt.gcf().number):
             plt.close(plt.gcf()) # Close current figure as fallback
        return None


def plot_optimal_contributions(
    contributions: pd.Series,
    top_n: Optional[int] = None,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 7),
    title: str = 'Optimal Parental Contributions',
    xlabel: str = 'Parent ID',
    ylabel: str = 'Contribution (%)',
    show_plot: bool = True,
) -> Optional[plt.Axes]:
    """
    Plots the optimal contributions assigned to selected parents as a bar chart.

    Args:
        contributions: Series where index is parent ID and values are contributions
                       (e.g., percentages). Should ideally be sorted descending.
        top_n: If specified, only plot the top N contributors.
        output_path: Optional path to save the plot image file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        xlabel: Label for the x-axis (parents).
        ylabel: Label for the y-axis (contributions).
        show_plot: If True, display the plot using plt.show().

    Returns:
        The matplotlib Axes object containing the plot, or None if an error occurs.
    """
    if not isinstance(contributions, pd.Series):
        print("Error: Input 'contributions' must be a pandas Series.")
        return None
    if contributions.empty:
        print("Error: Input Series 'contributions' is empty.")
        return None

    try:
        # Filter for top N if requested
        plot_data = contributions.copy()
        if top_n is not None and top_n < len(plot_data):
            plot_data = plot_data.nlargest(top_n)
            title += f" (Top {top_n})"

        # Ensure data is sorted for better visualization
        plot_data = plot_data.sort_values(ascending=False)

        # Create the bar plot
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=figsize)

        bars = sns.barplot(x=plot_data.index, y=plot_data.values, ax=ax, palette="viridis")

        # Add labels and title
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=90) # Rotate labels if many parents

        # Optional: Add text labels on bars
        # for bar in bars.patches:
        #     ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
        #             f'{bar.get_height():.1f}%',
        #             ha='center', va='bottom', fontsize=9)

        ax.grid(True, axis='y', linestyle='--', alpha=0.7)
        fig.tight_layout()

        # Save or show plot
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return ax

    except Exception as e:
        print(f"An error occurred during contributions plotting: {e}")
        if 'fig' in locals() and plt.fignum_exists(fig.number):
            plt.close(fig)
        return None


import networkx as nx # Import networkx for graph plotting

def plot_mating_network(
    mating_plan: List[Tuple[str, str]],
    node_attributes: Optional[pd.Series] = None,
    node_size_attr: Optional[str] = None,
    node_color_attr: Optional[str] = None,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 10),
    title: str = 'Mating Network Diagram',
    node_size_scale: float = 500.0, # Base size for nodes
    node_cmap: str = 'viridis', # Colormap for node coloring
    layout: str = 'spring', # NetworkX layout algorithm ('spring', 'circular', 'kamada_kawai', etc.)
    show_plot: bool = True,
    **networkx_draw_kwargs # Allow passing extra args to nx.draw
) -> Optional[plt.Axes]:
    """
    Plots the mating plan as a network graph. Nodes represent parents,
    and edges represent planned crosses. Node size and color can optionally
    reflect attributes like breeding value or contribution.

    Args:
        mating_plan: List of tuples, where each tuple is a pair of parent IDs
                     representing a cross (e.g., [('P1', 'P5'), ('P2', 'P3')]).
        node_attributes: Optional Series or DataFrame where the index contains
                         parent IDs present in the mating plan, and columns are
                         attributes (e.g., GEBV, contribution).
        node_size_attr: Name of the attribute in node_attributes to use for
                        scaling node size.
        node_color_attr: Name of the attribute in node_attributes to use for
                         coloring nodes.
        output_path: Optional path to save the plot image file.
        figsize: Figure size (width, height) in inches.
        title: Title for the plot.
        node_size_scale: Scaling factor for node sizes based on attribute.
        node_cmap: Colormap used if node_color_attr is specified.
        layout: NetworkX layout algorithm to use for node positioning.
        show_plot: If True, display the plot using plt.show().
        **networkx_draw_kwargs: Additional keyword arguments passed to
                                nx.draw_networkx_nodes, nx.draw_networkx_edges, etc.

    Returns:
        The matplotlib Axes object containing the plot, or None if an error occurs.
    """
    if not mating_plan:
        print("Warning: Mating plan is empty. Nothing to plot.")
        return None

    try:
        # Create a graph from the mating plan
        G = nx.Graph()
        # Add edges (crosses)
        G.add_edges_from(mating_plan)
        # Nodes are implicitly added from edges

        # Prepare node attributes for plotting
        node_sizes = node_size_scale # Default size
        node_colors = 'skyblue' # Default color
        node_labels = {node: node for node in G.nodes()} # Default labels are IDs

        if node_attributes is not None:
            # Ensure attributes are aligned with nodes in the graph
            valid_nodes = list(G.nodes())
            attrs = node_attributes.reindex(valid_nodes) # Align and handle missing nodes

            # Determine if attrs is Series or DataFrame for attribute checking
            is_series = isinstance(attrs, pd.Series)
            is_dataframe = isinstance(attrs, pd.DataFrame)

            # Set node sizes based on attribute
            size_attr_found = False
            if node_size_attr:
                if is_dataframe and node_size_attr in attrs.columns:
                    sizes = attrs[node_size_attr].fillna(attrs[node_size_attr].min() * 0.5) # Handle NaNs
                    size_attr_found = True
                elif is_series and attrs.name == node_size_attr:
                    sizes = attrs.fillna(attrs.min() * 0.5) # Handle NaNs
                    size_attr_found = True

                if size_attr_found:
                    # Normalize sizes to be reasonable
                    min_s, max_s = sizes.min(), sizes.max()
                    if max_s > min_s:
                        node_sizes = node_size_scale * (0.1 + 0.9 * (sizes - min_s) / (max_s - min_s))
                    else:
                        node_sizes = node_size_scale # Uniform size if no variation
                    node_sizes = node_sizes.tolist() # Convert to list for nx.draw

            # Set node colors based on attribute
            color_attr_found = False
            cmap = None # Initialize cmap
            if node_color_attr:
                if is_dataframe and node_color_attr in attrs.columns:
                    colors_data = attrs[node_color_attr].fillna(attrs[node_color_attr].median()) # Handle NaNs
                    color_attr_found = True
                elif is_series and attrs.name == node_color_attr:
                    colors_data = attrs.fillna(attrs.median()) # Handle NaNs
                    color_attr_found = True

                if color_attr_found:
                    node_colors = colors_data.tolist() # Pass numeric data for colormap
                    cmap = plt.get_cmap(node_cmap)
            
            # If no valid color attribute found, cmap remains None, node_colors remains default


        # Choose layout algorithm
        if layout == 'spring':
            pos = nx.spring_layout(G, k=0.5, iterations=50) # Adjust k for spacing
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        elif layout == 'spectral':
            pos = nx.spectral_layout(G)
        else:
            print(f"Warning: Unknown layout '{layout}'. Using spring layout.")
            pos = nx.spring_layout(G)

        # Create the plot
        sns.set_style("white") # White background often looks better for networks
        fig, ax = plt.subplots(figsize=figsize)

        # Draw the network
        # Nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_size=node_sizes, node_color=node_colors,
            cmap=cmap, alpha=0.8, **networkx_draw_kwargs.get('node_options', {})
        )
        # Edges
        nx.draw_networkx_edges(
            G, pos, ax=ax, edge_color='gray', alpha=0.6,
            **networkx_draw_kwargs.get('edge_options', {})
        )
        # Labels
        nx.draw_networkx_labels(
            G, pos, ax=ax, labels=node_labels, font_size=10,
            **networkx_draw_kwargs.get('label_options', {})
        )

        # Add color bar if coloring by attribute
        if cmap is not None and isinstance(node_colors, list) and isinstance(node_colors[0], (int, float)):
             sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
             sm.set_array([]) # Dummy array for color bar
             cbar = plt.colorbar(sm, ax=ax, shrink=0.7)
             cbar.set_label(node_color_attr.replace("_", " ").title())


        # Final plot adjustments
        ax.set_title(title)
        ax.axis('off') # Turn off axis borders and ticks
        fig.tight_layout()

        # Save or show plot
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {output_path}")

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return ax

    except Exception as e:
        print(f"An error occurred during network plotting: {e}")
        if 'fig' in locals() and plt.fignum_exists(fig.number):
            plt.close(fig)
        return None
