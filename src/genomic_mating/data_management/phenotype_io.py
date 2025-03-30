# src/genomic_mating/data_management/phenotype_io.py
import pandas as pd
from pathlib import Path
from typing import Union, Optional


def read_phenotype_data(
    file_path: Union[str, Path],
    id_column: str = "ID",
    trait_columns: Optional[list[str]] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Reads phenotype data from a file (CSV, Excel).

    Args:
        file_path (Union[str, Path]): Path to the phenotype file.
        id_column (str): Name of the column containing individual identifiers.
            Defaults to "ID".
        trait_columns (Optional[list[str]]): List of column names representing
            phenotypic traits. If None, all columns except the id_column are
            considered traits. Defaults to None.
        **kwargs: Additional keyword arguments passed to pandas read function
                  (e.g., read_csv, read_excel).

    Returns:
        pd.DataFrame: DataFrame with individuals as index and traits as columns.

    Raises:
        FileNotFoundError: If the file_path does not exist.
        ValueError: If the id_column is not found in the file.
        ValueError: If specified trait_columns are not found in the file.
        ValueError: If the file format is not supported (currently CSV/Excel).
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Phenotype file not found: {file_path}")

    # Read the file based on suffix
    if file_path.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(file_path, **kwargs)
        except Exception as e:
            raise ValueError(f"Error reading CSV file {file_path}: {e}") from e
    elif file_path.suffix.lower() in [".xls", ".xlsx"]:
        try:
            # Add openpyxl as a dependency if supporting Excel
            df = pd.read_excel(file_path, **kwargs)
        except ImportError:
             raise ImportError("Reading Excel files requires the 'openpyxl' package. Please install it.")
        except Exception as e:
            raise ValueError(f"Error reading Excel file {file_path}: {e}") from e
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}. Only CSV and Excel files are supported.")

    # Check if ID column exists
    if id_column not in df.columns:
        raise ValueError(f"ID column '{id_column}' not found in the file {file_path}. Available columns: {list(df.columns)}")

    # Determine trait columns
    if trait_columns is None:
        # If not specified, use all columns except the ID column
        trait_columns_to_use = df.columns.drop(id_column).tolist()
        if not trait_columns_to_use:
             raise ValueError(f"No trait columns found in {file_path} besides the ID column '{id_column}'.")
    else:
        # Check if all specified trait columns exist
        missing_traits = [col for col in trait_columns if col not in df.columns]
        if missing_traits:
            raise ValueError(f"Trait column(s) {missing_traits} not found in the file {file_path}. Available columns: {list(df.columns)}")
        # Ensure specified trait columns don't include the ID column
        if id_column in trait_columns:
            raise ValueError(f"The ID column '{id_column}' cannot also be listed in trait_columns.")
        trait_columns_to_use = trait_columns

    # Set the index and select trait columns
    try:
        df = df.set_index(id_column)
        # Check for duplicate IDs after setting index
        if df.index.has_duplicates:
            duplicates = df.index[df.index.duplicated()].unique().tolist()
            raise ValueError(f"Duplicate IDs found in column '{id_column}': {duplicates}")

        final_df = df[trait_columns_to_use]
    except KeyError as e:
         # This might happen if id_column was somehow dropped or renamed by kwargs
         raise ValueError(f"Error processing columns. Could not find column: {e}") from e
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred during data processing: {e}") from e


    return final_df
