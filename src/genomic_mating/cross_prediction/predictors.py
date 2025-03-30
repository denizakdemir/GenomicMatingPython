# src/genomic_mating/cross_prediction/predictors.py
"""Functions for predicting the performance of potential crosses."""

import warnings # Import warnings module
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional # Import Optional

def calculate_mid_parent_value(parental_gebvs: pd.Series, cross_list: List[Tuple[str, str]]) -> pd.Series:
    """
    Calculates the Mid-Parent Value (MPV) for a list of proposed crosses.

    MPV is the average of the Genomic Estimated Breeding Values (GEBVs) of the two parents.

    Args:
        parental_gebvs (pd.Series): Series containing GEBVs for potential parents,
                                    indexed by parent ID.
        cross_list (List[Tuple[str, str]]): A list of tuples, where each tuple
                                            represents a cross (sire_id, dam_id).

    Returns:
        pd.Series: Calculated MPVs for each cross, indexed by a string representation
                   of the cross (e.g., 'SireID_x_DamID'). The Series name will be
                   derived from the input parental_gebvs name, prefixed with 'MPV_'.

    Raises:
        TypeError: If inputs are not of the expected types.
        ValueError: If cross_list is empty or contains invalid entries.
        KeyError: If a parent listed in cross_list is not found in parental_gebvs.
    """
    if not isinstance(parental_gebvs, pd.Series):
        raise TypeError("Input 'parental_gebvs' must be a pandas Series.")
    if not isinstance(cross_list, list):
        raise TypeError("Input 'cross_list' must be a list of tuples.")
    if not cross_list:
        # Return an empty Series if the cross list is empty
        mpv_name = f"MPV_{parental_gebvs.name}" if parental_gebvs.name else "MPV"
        return pd.Series(dtype=float, name=mpv_name)

    mpv_results = {}
    missing_parents = set()

    for cross in cross_list:
        if not isinstance(cross, tuple) or len(cross) != 2:
            raise ValueError(f"Invalid entry in cross_list: {cross}. Must be a tuple of (sire_id, dam_id).")

        sire_id, dam_id = str(cross[0]), str(cross[1]) # Ensure IDs are strings

        try:
            sire_gebv = parental_gebvs.loc[sire_id]
        except KeyError:
            missing_parents.add(sire_id)
            continue # Skip this cross if sire is missing

        try:
            dam_gebv = parental_gebvs.loc[dam_id]
        except KeyError:
            missing_parents.add(dam_id)
            continue # Skip this cross if dam is missing

        mpv = 0.5 * (sire_gebv + dam_gebv)
        cross_name = f"{sire_id}_x_{dam_id}"
        mpv_results[cross_name] = mpv

    if missing_parents:
        raise KeyError(f"Parents not found in parental_gebvs: {', '.join(sorted(list(missing_parents)))}")

    # Create the output Series
    mpv_series = pd.Series(mpv_results)
    mpv_series.name = f"MPV_{parental_gebvs.name}" if parental_gebvs.name else "MPV"

    return mpv_series


def calculate_usefulness_criterion(
    heritability: float,
    selection_intensity: float = 1.0,
    mid_parent_values: Optional[pd.Series] = None,
    progeny_std_devs: Optional[pd.Series] = None,
    # --- OR --- provide inputs to calculate MPV and SD internally
    parental_gebvs: Optional[pd.Series] = None,
    cross_list: Optional[List[Tuple[str, str]]] = None,
    # --- AND --- provide inputs for one SD calculation method
    parental_kinship: Optional[pd.DataFrame] = None,
    additive_variance: Optional[float] = None,
    # --- OR ---
    parental_markers: Optional[pd.DataFrame] = None,
    marker_effects: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Calculates the Usefulness Criterion (UC) for potential crosses.

    UC = E[Cross Mean] + i * E[Cross Standard Deviation] * sqrt(h^2)
    Where E[Cross Mean] is approximated by the Mid-Parent Value (MPV), and h^2
    is the heritability.

    This function can either take pre-calculated MPV and progeny standard deviations
    or calculate them internally if the necessary inputs are provided.

    Args:
        heritability (float): The heritability (h^2) of the trait. Must be between 0 and 1.
        selection_intensity (float, optional): The selection intensity (i) to use.
                                               Defaults to 1.0.
        mid_parent_values (Optional[pd.Series]): Pre-calculated Mid-Parent Values (MPV)
                                                 for crosses, indexed by cross ID/name.
                                                 If None, parental_gebvs and cross_list
                                                 must be provided. Defaults to None.
        progeny_std_devs (Optional[pd.Series]): Pre-calculated predicted genetic standard
                                                deviation among progeny, indexed by cross ID/name.
                                                If None, inputs for one of the internal
                                                calculation methods must be provided.
                                                Defaults to None.
        parental_gebvs (Optional[pd.Series]): GEBVs for potential parents, indexed by ID.
                                              Required if mid_parent_values is None.
        cross_list (Optional[List[Tuple[str, str]]]): List of crosses (sire_id, dam_id).
                                                      Required if mid_parent_values or
                                                      progeny_std_devs are None.
        parental_kinship (Optional[pd.DataFrame]): Kinship matrix between parents.
                                                   Required for simple SD calculation if
                                                   progeny_std_devs is None.
        additive_variance (Optional[float]): Additive genetic variance (sigma_A^2).
                                             Required for simple SD calculation if
                                             progeny_std_devs is None.
        parental_markers (Optional[pd.DataFrame]): Parental marker genotypes (0,1,2).
                                                   Required for marker-based SD calculation
                                                   if progeny_std_devs is None.
        marker_effects (Optional[pd.Series]): Marker effect estimates. Required for
                                              marker-based SD calculation if
                                              progeny_std_devs is None.

    Returns:
        pd.Series: Calculated UC values for each cross, indexed by cross ID/name.
                   The Series name indicates the selection intensity and heritability used.

    Raises:
        TypeError: If inputs have incorrect types.
        ValueError: If required inputs are missing, heritability or selection_intensity
                    are invalid, or indices cannot be aligned.
    """
    # --- Input Validation ---
    if not isinstance(heritability, (int, float)):
        raise TypeError("'heritability' must be numeric.")
    if not (0.0 <= heritability <= 1.0):
        raise ValueError("'heritability' must be between 0 and 1 (inclusive).")
    if not isinstance(selection_intensity, (int, float)):
        raise TypeError("'selection_intensity' must be numeric.")
    if selection_intensity <= 0:
        raise ValueError("'selection_intensity' must be positive.")

    # --- Determine MPV ---
    if mid_parent_values is None:
        if parental_gebvs is None or cross_list is None:
            raise ValueError("Must provide either 'mid_parent_values' or both 'parental_gebvs' and 'cross_list'.")
        mpv_calculated = calculate_mid_parent_value(parental_gebvs, cross_list)
    else:
        if not isinstance(mid_parent_values, pd.Series):
             raise TypeError("Input 'mid_parent_values' must be a pandas Series or None.")
        mpv_calculated = mid_parent_values

    # --- Determine Progeny Standard Deviation ---
    if progeny_std_devs is None:
        if cross_list is None: # cross_list is needed for both internal methods
             raise ValueError("Must provide 'cross_list' when 'progeny_std_devs' is not given.")

        # Try simple method first
        if parental_kinship is not None and additive_variance is not None:
            sd_calculated = calculate_progeny_std_dev_simple(parental_kinship, additive_variance, cross_list)
        # Try marker method if simple inputs are missing
        elif parental_markers is not None and marker_effects is not None:
            sd_calculated = calculate_progeny_std_dev_markers(parental_markers, marker_effects, cross_list)
        else:
            raise ValueError("Must provide either 'progeny_std_devs' or sufficient inputs for internal SD calculation (kinship+VarA or markers+effects).")
    else:
        if not isinstance(progeny_std_devs, pd.Series):
             raise TypeError("Input 'progeny_std_devs' must be a pandas Series or None.")
        sd_calculated = progeny_std_devs

    # --- Final Calculation ---
    if mpv_calculated.empty or sd_calculated.empty:
        # Return empty series if either MPV or SD calculation resulted in empty
        base_name = mpv_calculated.name.replace('MPV_', '') if mpv_calculated.name else "Trait"
        uc_series_name = f"UC(i={selection_intensity:.2f},h2={heritability:.2f})_{base_name}"
        return pd.Series(dtype=float, name=uc_series_name)

    # Align MPV and SD series
    aligned_mpv, aligned_std = mpv_calculated.align(sd_calculated, join='inner')

    if aligned_mpv.empty:
        raise ValueError("No common crosses found between calculated MPV and Progeny SD. Check inputs and cross lists.")

    # Calculate UC = MPV + i * SD * sqrt(h^2)
    h_sqrt = np.sqrt(heritability)
    uc_values = aligned_mpv + selection_intensity * aligned_std * h_sqrt

    # Set the name for the output series
    base_name = mpv_calculated.name.replace('MPV_', '') if mpv_calculated.name else "Trait"
    uc_series_name = f"UC(i={selection_intensity:.2f},h2={heritability:.2f})_{base_name}"
    uc_values.name = uc_series_name

    return uc_values


def calculate_progeny_std_dev_simple(
    parental_kinship: pd.DataFrame,
    additive_variance: float,
    cross_list: List[Tuple[str, str]]
) -> pd.Series:
    """
    Calculates the expected progeny genetic standard deviation using a simple formula.

    Assumes the variance within a cross is related to the additive genetic variance
    and the kinship between parents: Var(progeny) = 0.5 * VarA * (1 - kinship_parents).
    The standard deviation is the square root of this variance.

    Args:
        parental_kinship (pd.DataFrame): DataFrame containing the kinship coefficients
                                         (or additive relationships / 2) between potential
                                         parents, indexed by parent IDs.
        additive_variance (float): The additive genetic variance (sigma_A^2) in the
                                   population for the trait of interest.
        cross_list (List[Tuple[str, str]]): A list of tuples, where each tuple
                                            represents a cross (sire_id, dam_id).

    Returns:
        pd.Series: Calculated progeny standard deviations for each cross, indexed by
                   a string representation of the cross (e.g., 'SireID_x_DamID').

    Raises:
        TypeError: If inputs are not of the expected types.
        ValueError: If additive_variance is non-positive, cross_list is empty, or
                    contains invalid entries.
        KeyError: If a parent listed in cross_list is not found in parental_kinship.
    """
    if not isinstance(parental_kinship, pd.DataFrame):
        raise TypeError("Input 'parental_kinship' must be a pandas DataFrame.")
    if not isinstance(additive_variance, (int, float)):
        raise TypeError("Input 'additive_variance' must be numeric.")
    if additive_variance <= 0:
        raise ValueError("Input 'additive_variance' must be positive.")
    if not isinstance(cross_list, list):
        raise TypeError("Input 'cross_list' must be a list of tuples.")
    if not cross_list:
        return pd.Series(dtype=float, name='ProgenySD_Simple') # Return empty Series

    std_dev_results = {}
    missing_parents = set()

    for cross in cross_list:
        if not isinstance(cross, tuple) or len(cross) != 2:
            raise ValueError(f"Invalid entry in cross_list: {cross}. Must be a tuple of (sire_id, dam_id).")

        sire_id, dam_id = str(cross[0]), str(cross[1])

        # Check if parents exist in kinship matrix
        if sire_id not in parental_kinship.index or sire_id not in parental_kinship.columns:
            missing_parents.add(sire_id)
            continue
        if dam_id not in parental_kinship.index or dam_id not in parental_kinship.columns:
            missing_parents.add(dam_id)
            continue

        try:
            # Get kinship between the two parents
            kinship = parental_kinship.loc[sire_id, dam_id]
        except KeyError:
             # This case might occur if the matrix isn't perfectly indexed, though checks above should prevent it
             raise KeyError(f"Could not retrieve kinship for cross {sire_id} x {dam_id}. Check kinship matrix indices.")

        # Calculate progeny variance: 0.5 * VarA * (1 - f_sd)
        # Ensure kinship doesn't exceed 1 (can happen with GRMs sometimes)
        kinship = min(kinship, 1.0)
        progeny_variance = 0.5 * additive_variance * (1.0 - kinship)

        # Variance cannot be negative (can happen due to numerical issues or invalid kinship)
        progeny_variance = max(progeny_variance, 0.0)

        # Calculate standard deviation
        progeny_std_dev = np.sqrt(progeny_variance)

        cross_name = f"{sire_id}_x_{dam_id}"
        std_dev_results[cross_name] = progeny_std_dev

    if missing_parents:
        raise KeyError(f"Parents not found in parental_kinship matrix: {', '.join(sorted(list(missing_parents)))}")

    # Create the output Series
    std_dev_series = pd.Series(std_dev_results, name='ProgenySD_Simple')

    return std_dev_series


def calculate_progeny_std_dev_markers(
    parental_markers: pd.DataFrame,
    marker_effects: pd.Series,
    cross_list: List[Tuple[str, str]]
) -> pd.Series:
    """
    Calculates the expected progeny genetic standard deviation using marker effects.

    Estimates variance based on expected segregation variance at each marker locus,
    assuming markers are coded 0, 1, 2 and are independent (no LD considered).
    Var(progeny) = sum[ Var(marker_k_progeny) * effect_k^2 ]

    Args:
        parental_markers (pd.DataFrame): DataFrame containing parental genotypes
                                         (coded 0, 1, 2), indexed by parent ID,
                                         with markers as columns.
        marker_effects (pd.Series): Series containing estimated marker effects,
                                    indexed by marker ID (must match columns in
                                    parental_markers).
        cross_list (List[Tuple[str, str]]): A list of tuples representing crosses
                                            (sire_id, dam_id).

    Returns:
        pd.Series: Calculated progeny standard deviations for each cross, indexed by
                   a string representation of the cross (e.g., 'SireID_x_DamID').

    Raises:
        TypeError: If inputs are not of the expected types.
        ValueError: If cross_list is empty, contains invalid entries, or if marker
                    indices/columns do not align.
        KeyError: If a parent or marker listed is not found.
    """
    if not isinstance(parental_markers, pd.DataFrame):
        raise TypeError("Input 'parental_markers' must be a pandas DataFrame.")
    if not isinstance(marker_effects, pd.Series):
        raise TypeError("Input 'marker_effects' must be a pandas Series.")
    if not isinstance(cross_list, list):
        raise TypeError("Input 'cross_list' must be a list of tuples.")
    if not cross_list:
        return pd.Series(dtype=float, name='ProgenySD_Markers') # Return empty Series

    # Align marker effects with marker columns
    common_markers = parental_markers.columns.intersection(marker_effects.index)
    if len(common_markers) == 0:
        raise ValueError("No common markers found between 'parental_markers' and 'marker_effects'.")
    if len(common_markers) != len(marker_effects):
        warnings.warn("Not all marker effects were found in the parental marker matrix columns.", UserWarning)
    if len(common_markers) != len(parental_markers.columns):
         warnings.warn("Not all markers in the parental matrix had corresponding effects.", UserWarning)

    parental_markers_aligned = parental_markers[common_markers]
    marker_effects_aligned = marker_effects.loc[common_markers]
    effects_np = marker_effects_aligned.values

    std_dev_results = {}
    missing_parents = set()

    for cross in cross_list:
        if not isinstance(cross, tuple) or len(cross) != 2:
            raise ValueError(f"Invalid entry in cross_list: {cross}. Must be a tuple of (sire_id, dam_id).")

        sire_id, dam_id = str(cross[0]), str(cross[1])

        # Check if parents exist
        if sire_id not in parental_markers_aligned.index:
            missing_parents.add(sire_id)
            continue
        if dam_id not in parental_markers_aligned.index:
            missing_parents.add(dam_id)
            continue

        sire_geno = parental_markers_aligned.loc[sire_id].values
        dam_geno = parental_markers_aligned.loc[dam_id].values
        total_progeny_variance = 0.0

        # Calculate variance contribution for each marker
        for k in range(len(effects_np)):
            p1 = sire_geno[k]
            p2 = dam_geno[k]
            ak_sq = effects_np[k]**2
            marker_seg_variance = 0.0

            # Determine segregation variance based on parental genotypes
            if (p1 == 0 and p2 == 1) or (p1 == 1 and p2 == 0):
                marker_seg_variance = 0.25 # Progeny are 0.5*0 + 0.5*1 -> Var = 0.25
            elif (p1 == 1 and p2 == 2) or (p1 == 2 and p2 == 1):
                marker_seg_variance = 0.25 # Progeny are 0.5*1 + 0.5*2 -> Var = 0.25
            elif p1 == 1 and p2 == 1:
                marker_seg_variance = 0.5  # Progeny are 0.25*0 + 0.5*1 + 0.25*2 -> Var = 0.5
            # Cases 0x0, 2x2, 0x2 result in marker_seg_variance = 0

            total_progeny_variance += marker_seg_variance * ak_sq

        # Calculate standard deviation
        progeny_std_dev = np.sqrt(max(total_progeny_variance, 0.0)) # Ensure non-negative

        cross_name = f"{sire_id}_x_{dam_id}"
        std_dev_results[cross_name] = progeny_std_dev

    if missing_parents:
        raise KeyError(f"Parents not found in parental_markers index: {', '.join(sorted(list(missing_parents)))}")

    # Create the output Series
    std_dev_series = pd.Series(std_dev_results, name='ProgenySD_Markers')

    return std_dev_series


def calculate_optimal_haploid_value(
    parental_markers: pd.DataFrame,
    marker_effects: pd.Series
) -> pd.Series:
    """
    Calculates the Optimal Haploid Value (OHV) for each parent.

    OHV represents the expected genetic value of the best possible doubled haploid
    line derivable from a parent, assuming optimal allele selection at each locus
    based on marker effects.

    Args:
        parental_markers (pd.DataFrame): DataFrame containing parental genotypes
                                         (coded 0, 1, 2), indexed by parent ID,
                                         with markers as columns.
        marker_effects (pd.Series): Series containing estimated marker effects,
                                    indexed by marker ID (must match columns in
                                    parental_markers).

    Returns:
        pd.Series: Calculated OHV for each parent, indexed by parent ID.

    Raises:
        TypeError: If inputs are not of the expected types.
        ValueError: If marker indices/columns do not align or inputs are empty.
        KeyError: If a marker listed is not found.
    """
    if not isinstance(parental_markers, pd.DataFrame):
        raise TypeError("Input 'parental_markers' must be a pandas DataFrame.")
    if not isinstance(marker_effects, pd.Series):
        raise TypeError("Input 'marker_effects' must be a pandas Series.")
    if parental_markers.empty or marker_effects.empty:
        raise ValueError("Input DataFrames/Series cannot be empty.")

    # Align marker effects with marker columns
    common_markers = parental_markers.columns.intersection(marker_effects.index)
    if len(common_markers) == 0:
        raise ValueError("No common markers found between 'parental_markers' and 'marker_effects'.")
    if len(common_markers) != len(marker_effects):
        warnings.warn("Not all marker effects were found in the parental marker matrix columns.", UserWarning)
    if len(common_markers) != len(parental_markers.columns):
         warnings.warn("Not all markers in the parental matrix had corresponding effects.", UserWarning)

    markers_aligned = parental_markers[common_markers]
    effects_aligned = marker_effects.loc[common_markers].values

    ohv_values = {}

    for parent_id, geno_row in markers_aligned.iterrows():
        parent_ohv = 0.0
        parent_geno = geno_row.values
        for k in range(len(effects_aligned)):
            geno = parent_geno[k]
            effect = effects_aligned[k]

            # Determine the allele (0 or 1) in the optimal gamete
            optimal_allele = 0 # Default for genotype 0 (aa)
            if geno == 2: # AA
                optimal_allele = 1
            elif geno == 1: # Aa
                # Choose allele 1 if effect is positive, else allele 0
                optimal_allele = 1 if effect > 0 else 0

            # Add the effect of the optimal allele to the OHV
            # (Effect corresponds to allele 1, so only add if optimal_allele is 1)
            if optimal_allele == 1:
                parent_ohv += effect

        ohv_values[parent_id] = parent_ohv

    # Create the output Series
    ohv_series = pd.Series(ohv_values, name='OHV')

    return ohv_series


def calculate_genetic_complementation(
    parental_markers: pd.DataFrame,
    marker_effects: pd.Series,
    cross_list: List[Tuple[str, str]]
) -> pd.Series:
    """
    Calculates a genetic complementation score for potential crosses.

    This score sums the absolute values of marker effects at loci where one
    parent is homozygous for one allele (0) and the other parent is homozygous
    for the alternative allele (2).

    Args:
        parental_markers (pd.DataFrame): DataFrame containing parental genotypes
                                         (coded 0, 1, 2), indexed by parent ID,
                                         with markers as columns.
        marker_effects (pd.Series): Series containing estimated marker effects,
                                    indexed by marker ID (must match columns in
                                    parental_markers).
        cross_list (List[Tuple[str, str]]): A list of tuples representing crosses
                                            (sire_id, dam_id).

    Returns:
        pd.Series: Calculated complementation score for each cross, indexed by
                   a string representation of the cross (e.g., 'SireID_x_DamID').

    Raises:
        TypeError: If inputs are not of the expected types.
        ValueError: If cross_list is empty, contains invalid entries, or if marker
                    indices/columns do not align.
        KeyError: If a parent or marker listed is not found.
    """
    if not isinstance(parental_markers, pd.DataFrame):
        raise TypeError("Input 'parental_markers' must be a pandas DataFrame.")
    if not isinstance(marker_effects, pd.Series):
        raise TypeError("Input 'marker_effects' must be a pandas Series.")
    if not isinstance(cross_list, list):
        raise TypeError("Input 'cross_list' must be a list of tuples.")
    if not cross_list:
        return pd.Series(dtype=float, name='ComplementationScore') # Return empty Series

    # Align marker effects with marker columns
    common_markers = parental_markers.columns.intersection(marker_effects.index)
    if len(common_markers) == 0:
        raise ValueError("No common markers found between 'parental_markers' and 'marker_effects'.")
    if len(common_markers) != len(marker_effects):
        warnings.warn("Not all marker effects were found in the parental marker matrix columns.", UserWarning)
    if len(common_markers) != len(parental_markers.columns):
         warnings.warn("Not all markers in the parental matrix had corresponding effects.", UserWarning)

    parental_markers_aligned = parental_markers[common_markers]
    marker_effects_aligned = marker_effects.loc[common_markers]
    effects_np = marker_effects_aligned.values

    complementation_scores = {}
    missing_parents = set()

    for cross in cross_list:
        if not isinstance(cross, tuple) or len(cross) != 2:
            raise ValueError(f"Invalid entry in cross_list: {cross}. Must be a tuple of (sire_id, dam_id).")

        sire_id, dam_id = str(cross[0]), str(cross[1])

        # Check if parents exist
        if sire_id not in parental_markers_aligned.index:
            missing_parents.add(sire_id)
            continue
        if dam_id not in parental_markers_aligned.index:
            missing_parents.add(dam_id)
            continue

        sire_geno = parental_markers_aligned.loc[sire_id].values
        dam_geno = parental_markers_aligned.loc[dam_id].values
        cross_score = 0.0

        # Calculate score contribution for each marker
        for k in range(len(effects_np)):
            p1 = sire_geno[k]
            p2 = dam_geno[k]

            # Check for complementation (0 vs 2)
            if (p1 == 0 and p2 == 2) or (p1 == 2 and p2 == 0):
                cross_score += abs(effects_np[k])

        cross_name = f"{sire_id}_x_{dam_id}"
        complementation_scores[cross_name] = cross_score

    if missing_parents:
        raise KeyError(f"Parents not found in parental_markers index: {', '.join(sorted(list(missing_parents)))}")

    # Create the output Series
    score_series = pd.Series(complementation_scores, name='ComplementationScore')

    return score_series
