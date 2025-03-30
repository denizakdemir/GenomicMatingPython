# src/genomic_mating/data_management/genotype_io.py
import re # Import regex module
import re # Import regex module
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Tuple, List
from cyvcf2 import VCF # Import cyvcf2
try:
    from pandas_plink import read_plink1_bin
except ImportError:
    read_plink1_bin = None # Placeholder if not installed

# Function to parse VCF using cyvcf2
def _read_vcf(file_path: Path, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Helper function to read VCF using cyvcf2."""
    try:
        vcf = VCF(str(file_path))
    except Exception as e:
        raise ValueError(f"Error opening VCF file {file_path} with cyvcf2: {e}") from e

    samples = vcf.samples
    marker_data = []
    genotype_data = [] # List of lists for genotypes

    try:
        for variant in vcf:
            marker_id = variant.ID if variant.ID is not None else f"{variant.CHROM}:{variant.POS}"
            # Ensure unique marker IDs if needed (e.g., append REF/ALT)
            # For simplicity, using ID or CHROM:POS for now.
            marker_data.append({
                "MarkerID": marker_id,
                "chr": variant.CHROM,
                "pos": variant.POS,
                "ref": variant.REF,
                "alt": ",".join(variant.ALT), # Handle multiple ALTs
            })
            # Get genotypes as 0, 1, 2 (or 3 for unknown/missing)
            # Calculate dosage (0, 1, 2) based on allele indices from genotypes
            # variant.genotypes returns list like [[0, 0, False], [0, 1, False], [1, 1, False]]
            # Sum allele indices (0=REF, 1=ALT1, 2=ALT2...). Handle missing data (./. -> [-1,-1,...]).
            dosages = []
            for gt in variant.genotypes:
                allele1, allele2, _ = gt # Ignore phasing
                if allele1 < 0 or allele2 < 0: # Handle missing genotype (e.g., -1)
                    dosages.append(np.nan)
                else:
                    # Simple dosage: count of the first ALT allele (index 1)
                    dosage = (allele1 == 1) + (allele2 == 1)
                    # Note: For multi-allelic like rs5 (ALT=G,T), 0/2 (A/T) and 1/2 (G/T)
                    # this simple dosage might not be ideal. gt_types=1 (HET) was perhaps
                    # a simplification. For now, stick to first ALT count.
                    # rs5: 0/1 -> 1; 0/2 -> 0; 1/2 -> 1
                    dosages.append(dosage)
            genotype_data.append(dosages)

    except Exception as e:
        raise ValueError(f"Error processing VCF records in {file_path}: {e}") from e
    finally:
        vcf.close()

    if not marker_data:
        # Handle empty VCF or VCF with no variants
        return pd.DataFrame(index=samples), pd.DataFrame(columns=["MarkerID", "chr", "pos", "ref", "alt"]).set_index("MarkerID")

    # Create DataFrames
    marker_map = pd.DataFrame(marker_data).set_index("MarkerID")

    # Transpose genotype data so rows are variants, columns are samples
    # Ensure dtype handles potential NaNs (float) then convert to integer if no NaNs
    genotypes_np = np.array(genotype_data, dtype=float) # Use float first for NaNs
    # Create DataFrame with samples as columns first, then transpose
    genotypes_df = pd.DataFrame(genotypes_np.T, index=samples, columns=marker_map.index)

    # Convert to integer type if no NaNs are present, otherwise keep as float
    if not genotypes_df.isnull().values.any():
         # Use nullable integer type Int32 or Int64 if pandas version supports it,
         # otherwise use a standard int type like np.int32.
         # Using np.int32 for compatibility with test fixture.
         genotypes_df = genotypes_df.astype(np.int32)

    # Removed the print statement here
    return genotypes_df, marker_map


def _read_hapmap(file_path: Path, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Helper function to read HapMap format manually."""
    marker_data_list = []
    genotype_data_dict = {} # Use dict: {sample_id: [dosages]}
    sample_ids = []
    header_parsed = False
    std_hapmap_cols = 11 # Standard number of info columns

    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith('#'): # Skip empty lines and comments
                continue

            fields = re.split(r'\s+', line)

            if not header_parsed:
                # Assume first non-comment line is header
                header_cols = fields
                try:
                    # Find indices of required columns
                    rs_idx = header_cols.index('rs#')
                    alleles_idx = header_cols.index('alleles')
                    chrom_idx = header_cols.index('chrom')
                    pos_idx = header_cols.index('pos')
                    # Identify sample columns (those after the standard 11 cols)
                    if len(header_cols) <= std_hapmap_cols:
                         raise ValueError("No sample columns found in HapMap header.")
                    sample_ids = header_cols[std_hapmap_cols:]
                    # Initialize genotype data storage
                    genotype_data_dict = {sample_id: [] for sample_id in sample_ids}
                except ValueError as e:
                    raise ValueError(f"HapMap header missing required column: {e}. Header found: {header_cols}") from e
                header_parsed = True
                continue # Move to next line (data)

            # Process data lines
            if not header_parsed:
                 raise ValueError("HapMap data found before header line.") # Should not happen if file is valid

            # Expect marker info + 2 fields per sample
            expected_fields = std_hapmap_cols + (len(sample_ids) * 2)
            if len(fields) != expected_fields:
                raise ValueError(
                    f"Inconsistent number of fields in data line {line_num + 1}. "
                    f"Expected {expected_fields} (11 info + 2 per sample), found {len(fields)}: {line}"
                )

            marker_id = fields[rs_idx]
            alleles_str = fields[alleles_idx]
            chrom = fields[chrom_idx]
            pos = fields[pos_idx]

            # Basic validation for alleles format
            if '/' not in alleles_str or len(alleles_str.split('/')) != 2:
                 raise ValueError(f"Invalid alleles format '{alleles_str}' for marker {marker_id}. Expected format 'A/B'.")
            allele1, allele2 = alleles_str.split('/')

            marker_data_list.append({
                "MarkerID": marker_id,
                "chr": chrom,
                "pos": int(pos), # Convert pos to int
                "allele1": allele1,
                "allele2": allele2
            })

            # Extract genotypes for this marker (2 fields per sample)
            genotype_fields = fields[std_hapmap_cols:]
            for i, sample_id in enumerate(sample_ids):
                geno_allele1 = genotype_fields[i * 2]
                geno_allele2 = genotype_fields[i * 2 + 1]

                # Combine and check for missing
                if geno_allele1.upper() == 'N' or geno_allele2.upper() == 'N':
                    dosages = np.nan
                else:
                    # Count occurrences of allele2 (dosage allele)
                    dosage = (geno_allele1.upper() == allele2.upper()) + (geno_allele2.upper() == allele2.upper())
                    dosages = dosage
                genotype_data_dict[sample_id].append(dosages)


    if not marker_data_list:
        return pd.DataFrame(index=sample_ids), pd.DataFrame(columns=["MarkerID", "chr", "pos", "allele1", "allele2"]).set_index("MarkerID")

    # Create marker map
    marker_map = pd.DataFrame(marker_data_list).set_index("MarkerID")
    # Ensure correct dtypes
    marker_map['pos'] = marker_map['pos'].astype(np.int64)
    marker_map['chr'] = marker_map['chr'].astype(str)
    marker_map['allele1'] = marker_map['allele1'].astype('string')
    marker_map['allele2'] = marker_map['allele2'].astype('string')
    marker_map.index = marker_map.index.astype('string')

    # Create genotype DataFrame (samples are keys, lists of dosages are values)
    genotypes_df = pd.DataFrame(genotype_data_dict, index=marker_map.index)
    genotypes_df = genotypes_df.astype(float) # Ensure float for potential NaNs

    # Transpose to samples x markers
    genotypes_df = genotypes_df.T
    genotypes_df.index = genotypes_df.index.astype('string')
    genotypes_df.columns = genotypes_df.columns.astype('string')
    genotypes_df.columns.name = "MarkerID"

    # Convert genotype dtype if no NaNs
    if not genotypes_df.isnull().values.any():
        genotypes_df = genotypes_df.astype(np.int32)

    return genotypes_df, marker_map


def read_genotype_data(
    file_path: Union[str, Path],
    format: str = "vcf", # e.g., 'vcf', 'plink', 'hapmap'
    **kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reads genotype data from various formats.

    Args:
        file_path (Union[str, Path]): Path to the genotype file(s).
            (PLINK might require base path for .bed/.bim/.fam).
        format (str): The format of the genotype data ('vcf', 'plink', 'hapmap').
                      Defaults to 'vcf'.
        **kwargs: Additional keyword arguments specific to the format reader.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing:
            - Genotypes (pd.DataFrame): Individuals x Markers matrix.
                                        Values could be 0, 1, 2 for additive encoding,
                                        or other representations.
            - Marker Map (pd.DataFrame): Information about markers (e.g., chr, pos).
                                         Index = Marker ID, Columns = chr, pos, etc.

    Raises:
        FileNotFoundError: If the required file(s) do not exist.
        ValueError: If the format is unsupported or invalid.
        ImportError: If a required library for the format is not installed.
    """
    file_path = Path(file_path)
    # print(f"Attempting to read genotype data from: {file_path} (Format: {format})") # Optional: Keep for debugging or replace with logging

    # Check file existence based on format
    if format.lower() == "plink":
        # For PLINK, check if all three files exist based on the prefix
        bed_path = file_path.with_suffix(".bed")
        bim_path = file_path.with_suffix(".bim")
        fam_path = file_path.with_suffix(".fam")
        if not bed_path.exists():
            raise FileNotFoundError(f"PLINK .bed file not found: {bed_path}")
        if not bim_path.exists():
            raise FileNotFoundError(f"PLINK .bim file not found: {bim_path}")
        if not fam_path.exists():
            raise FileNotFoundError(f"PLINK .fam file not found: {fam_path}")
    elif not file_path.exists():
        # For other formats, check the specified file path directly
        raise FileNotFoundError(f"Genotype file not found: {file_path}")

    # Proceed with reading based on format
    if format.lower() == "vcf":
        try:
            return _read_vcf(file_path, **kwargs)
        except ImportError:
             raise ImportError("Reading VCF files requires the 'cyvcf2' package. Please install it.")
        except Exception as e:
             # Catch potential errors from _read_vcf
             raise ValueError(f"Failed to read VCF file {file_path}: {e}") from e

    elif format.lower() == "plink":
        if read_plink1_bin is None:
            raise ImportError("Reading PLINK files requires the 'pandas-plink' package. Please install it.")

        # Construct full paths for plink files
        bed_path = file_path.with_suffix(".bed")
        bim_path = file_path.with_suffix(".bim")
        fam_path = file_path.with_suffix(".fam")

        # File existence already checked above
        try:
            # Read PLINK data using pandas-plink
            # G is an xarray.DataArray with coords for variant and sample
            G = read_plink1_bin(str(bed_path), str(bim_path), str(fam_path), verbose=False, **kwargs)

            # Extract marker map from variant coordinates
            variant_info = G.variant.to_dataframe() # Index is variant_idx, columns: chrom, snp, cm, pos, a0, a1
            marker_map = variant_info[['chrom', 'pos', 'a0', 'a1']].copy()
            marker_map.rename(columns={'chrom': 'chr', 'a0': 'allele1', 'a1': 'allele2'}, inplace=True)
            marker_map.index = variant_info['snp'] # Use 'snp' column as MarkerID index
            marker_map.index.name = "MarkerID"
            # Ensure correct dtypes
            marker_map['pos'] = marker_map['pos'].astype(np.int64)
            marker_map['chr'] = marker_map['chr'].astype(str) # Ensure chr is string

            # Extract genotypes
            # Convert xarray DataArray to pandas DataFrame
            # G has dims (sample, variant), to_pandas() keeps this structure
            genotypes_df = G.to_pandas() # Samples are rows, variants are columns
            # Set index using sample coordinates ('iid' from .fam)
            sample_info = G.sample.to_dataframe() # Index is sample_idx, columns: fid, iid, father, mother, gender, trait
            genotypes_df.index = sample_info['iid']
            genotypes_df.index.name = None # Match VCF output index name
            # Set columns using variant coordinates ('snp' from .bim)
            genotypes_df.columns = variant_info['snp']
            genotypes_df.columns.name = "MarkerID"

            # Convert genotype dtype (pandas-plink usually returns float64)
            # Handle potential NaNs if present, otherwise convert to int32
            if not genotypes_df.isnull().values.any():
                genotypes_df = genotypes_df.astype(np.int32)
            else:
                # Keep as float if NaNs are present
                pass # Already float

            return genotypes_df, marker_map

        except FileNotFoundError as e:
            # This might be redundant due to checks above, but good practice
            raise FileNotFoundError(f"Required PLINK file not found during read: {e}")
        except Exception as e:
            raise ValueError(f"Failed to read PLINK fileset {file_path}: {e}") from e

    elif format.lower() == "hapmap":
        try:
            return _read_hapmap(file_path, **kwargs)
        except Exception as e:
            raise ValueError(f"Failed to read HapMap file {file_path}: {e}") from e
    else:
        raise ValueError(f"Unsupported genotype format: {format}")

    # Should not be reached if format is supported
    # return pd.DataFrame(), pd.DataFrame() # Return empty DataFrames for now
