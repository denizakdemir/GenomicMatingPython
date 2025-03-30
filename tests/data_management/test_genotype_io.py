import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from pandas.testing import assert_frame_equal

from genomic_mating.data_management import read_genotype_data

# Define the path to the test data directory
TEST_DATA_DIR = Path(__file__).parent.parent / "data"
VALID_VCF_PATH = TEST_DATA_DIR / "genotypes.vcf"
VALID_PLINK_PATH_PREFIX = TEST_DATA_DIR / "genotypes" # Prefix for .bed, .bim, .fam
VALID_HAPMAP_PATH = TEST_DATA_DIR / "genotypes.hapmap"
MISSING_BED_PLINK_PATH_PREFIX = TEST_DATA_DIR / "genotypes_missing_bed" # For testing missing file
NON_EXISTENT_PATH = TEST_DATA_DIR / "non_existent" # Generic non-existent prefix
UNSUPPORTED_FORMAT_PATH = TEST_DATA_DIR / "phenotypes.csv" # Use phenotype file as unsupported genotype format


@pytest.fixture(scope="module")
def expected_vcf_genotypes():
    """Expected genotype DataFrame from tests/data/genotypes.vcf"""
    data = {
        "rs1": [0, 1, 2],
        "rs2": [1, 2, 0],
        "rs3": [2, 0, 1],
        "rs4": [0, 0, 1],
        # rs5 (A/G,T): 0/1 -> 1; 0/2 -> 0; 1/2 -> 1 (dosage = count of first ALT 'G')
        "rs5": [1, 0, 1],
    }
    index = pd.Index(["Ind1", "Ind2", "Ind3"], name=None) # Sample index name is None
    # Ensure correct dtype (matches the implementation output)
    df = pd.DataFrame(data, index=index).astype(np.int32)
    # Set the column index name to match the actual output
    df.columns.name = "MarkerID"
    return df


@pytest.fixture(scope="module")
def expected_vcf_marker_map():
    """Expected marker map DataFrame from tests/data/genotypes.vcf"""
    data = {
        "chr": ["chr1", "chr1", "chr1", "chr2", "chr2"],
        "pos": [1000, 2000, 3000, 1500, 2500],
        "ref": ["A", "C", "G", "T", "A"],
        "alt": ["G", "T", "A", "C", "G,T"],
    }
    index = pd.Index(["rs1", "rs2", "rs3", "rs4", "rs5"], name="MarkerID")
    # Ensure correct dtypes (pos is int, others object/string)
    df = pd.DataFrame(data, index=index)
    df['pos'] = df['pos'].astype(np.int64)
    df['chr'] = df['chr'].astype(str) # Ensure chr is string
    return df


@pytest.fixture(scope="module")
def expected_plink_genotypes():
    """Expected genotype DataFrame from tests/data/genotypes PLINK files."""
    # Dosage calculated as count of allele2 from .bim
    # rs1(G/A): VCF(0/0,0/1,1/1) -> Dosage(A): 2, 1, 0
    # rs2(T/C): VCF(0/1,1/1,0/0) -> Dosage(C): 1, 0, 2
    # rs3(A/G): VCF(1/1,0/0,0/1) -> Dosage(G): 0, 2, 1
    # rs4(C/T): VCF(0/0,0/0,0/1) -> Dosage(T): 2, 2, 1
    # rs5(G/A): VCF(0/1,0/2,1/2) -> Dosage(A): 1, NaN, NaN (Allele T not in BIM)
    data = {
        "rs1": [2, 1, 0],
        "rs2": [1, 0, 2],
        "rs3": [0, 2, 1],
        "rs4": [2, 2, 1],
        # rs5 excluded by --max-alleles 2
    }
    # Index dtype should be 'string' to match pandas-plink/xarray output
    index = pd.Index(["Ind1", "Ind2", "Ind3"], name=None, dtype='string')
    # Dtype should be integer now as rs5 (causing NaN) is excluded
    df = pd.DataFrame(data, index=index).astype(np.int32)
    df.columns.name = "MarkerID"
    # Ensure column dtype is also string to match pandas-plink/xarray output
    df.columns = df.columns.astype('string')
    return df


@pytest.fixture(scope="module")
def expected_plink_marker_map():
    """Expected marker map DataFrame from tests/data/genotypes.bim (after plink2 conversion)"""
    data = {
        "chr": ["1", "1", "1", "2"], # Chromosome read as string by pandas-plink
        "pos": [1000, 2000, 3000, 1500],
        "allele1": ["G", "T", "A", "C"], # Allele1 (a0)
        "allele2": ["A", "C", "G", "T"], # Allele2 (a1)
        # rs5 excluded by --max-alleles 2
    }
    # Index dtype should be 'string' to match pandas-plink/xarray output
    index = pd.Index(["rs1", "rs2", "rs3", "rs4"], name="MarkerID", dtype='string')
    df = pd.DataFrame(data, index=index)
    df['pos'] = df['pos'].astype(np.int64)
    df['chr'] = df['chr'].astype(str)
    # Ensure allele columns are also string type
    df['allele1'] = df['allele1'].astype('string')
    df['allele2'] = df['allele2'].astype('string')
    return df


@pytest.fixture(scope="module")
def expected_hapmap_genotypes():
    """Expected genotype DataFrame from tests/data/genotypes.hapmap"""
    # Dosage = count of second allele in 'alleles' column
    # rs1 (G/A): AA=2, GG=0, AG=1 -> HapMap(AA, GG, AG) -> Dosage(A): 2, 0, 1
    # rs2 (T/C): TC=1, CC=2, TT=0 -> HapMap(TC, CC, TT) -> Dosage(C): 1, 2, 0
    # rs3 (A/G): GG=2, AA=0, AG=1 -> HapMap(GG, AA, AG) -> Dosage(G): 2, 0, 1
    # rs4 (C/T): CC=0, CC=0, CT=1 -> HapMap(CC, CC, CT) -> Dosage(T): 0, 0, 1
    data = {
        "rs1": [2, 0, 1],
        "rs2": [1, 2, 0],
        "rs3": [2, 0, 1],
        "rs4": [0, 0, 1],
    }
    index = pd.Index(["Ind1", "Ind2", "Ind3"], name=None, dtype='string')
    df = pd.DataFrame(data, index=index).astype(np.int32)
    df.columns.name = "MarkerID"
    df.columns = df.columns.astype('string')
    return df


@pytest.fixture(scope="module")
def expected_hapmap_marker_map():
    """Expected marker map DataFrame from tests/data/genotypes.hapmap"""
    data = {
        "chr": ["1", "1", "1", "2"],
        "pos": [1000, 2000, 3000, 1500],
        "allele1": ["G", "T", "A", "C"], # First allele from 'alleles'
        "allele2": ["A", "C", "G", "T"], # Second allele from 'alleles'
    }
    index = pd.Index(["rs1", "rs2", "rs3", "rs4"], name="MarkerID", dtype='string')
    df = pd.DataFrame(data, index=index)
    df['pos'] = df['pos'].astype(np.int64)
    df['chr'] = df['chr'].astype(str)
    df['allele1'] = df['allele1'].astype('string')
    df['allele2'] = df['allele2'].astype('string')
    return df


# --- VCF Test Cases ---

def test_read_genotype_vcf_success(expected_vcf_genotypes, expected_vcf_marker_map):
    """Test reading a valid VCF file."""
    try:
        genotypes, marker_map = read_genotype_data(VALID_VCF_PATH, format="vcf")

        assert isinstance(genotypes, pd.DataFrame), "Genotypes should be a DataFrame"
        assert isinstance(marker_map, pd.DataFrame), "Marker map should be a DataFrame"
        assert not genotypes.empty, "Genotypes DataFrame should not be empty"
        assert not marker_map.empty, "Marker map DataFrame should not be empty"
        assert marker_map.index.name == "MarkerID", "Marker map index should be named 'MarkerID'"

        # Check dtypes before comparison
        assert genotypes.values.dtype == expected_vcf_genotypes.values.dtype
        assert marker_map['pos'].dtype == expected_vcf_marker_map['pos'].dtype

        # Compare DataFrames
        # Sort columns before comparison to ensure order doesn't cause failure
        genotypes_sorted = genotypes.sort_index(axis=1)
        expected_genotypes_sorted = expected_vcf_genotypes.sort_index(axis=1)
        marker_map_sorted = marker_map.sort_index(axis=0) # Sort marker map by index (MarkerID)
        expected_marker_map_sorted = expected_vcf_marker_map.sort_index(axis=0)

        assert_frame_equal(genotypes_sorted, expected_genotypes_sorted, check_dtype=True)
        assert_frame_equal(marker_map_sorted, expected_marker_map_sorted, check_dtype=True)

    except FileNotFoundError:
         pytest.fail("Test VCF file not found, check test setup.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


def test_read_genotype_vcf_file_not_found():
    """Test reading a non-existent VCF file."""
    with pytest.raises(FileNotFoundError):
        read_genotype_data(NON_EXISTENT_PATH.with_suffix(".vcf"), format="vcf")


def test_read_genotype_unsupported_format():
    """Test reading with an explicitly unsupported format."""
    with pytest.raises(ValueError, match="Unsupported genotype format"):
        read_genotype_data(VALID_VCF_PATH, format="unsupported")


def test_read_genotype_wrong_format_specified():
    """Test reading a VCF file but specifying the wrong format (e.g., plink)."""
    # This might raise FileNotFoundError because plink expects .bed/.bim/.fam
    # or a different error depending on implementation.
    # Use a file whose stem does not correspond to existing .bed/.bim/.fam files
    # e.g., phenotypes.csv -> stem 'phenotypes' -> phenotypes.bed etc. don't exist
    with pytest.raises(FileNotFoundError):
         read_genotype_data(UNSUPPORTED_FORMAT_PATH, format="plink")


# --- PLINK Test Cases ---

# Note: These tests require a valid .bed file corresponding to genotypes.bim/fam.
# If read_plink1_bin fails because the .bed is missing or invalid, these will fail.
# We will first test the case where the .bed file is explicitly missing.

def test_read_genotype_plink_missing_bed():
    """Test reading PLINK when the .bed file is missing."""
    # Create dummy .bim and .fam for this test case to ensure they exist
    bim_path = MISSING_BED_PLINK_PATH_PREFIX.with_suffix(".bim")
    fam_path = MISSING_BED_PLINK_PATH_PREFIX.with_suffix(".fam")
    bed_path = MISSING_BED_PLINK_PATH_PREFIX.with_suffix(".bed")

    # Ensure the .bed file does NOT exist
    if bed_path.exists():
        bed_path.unlink()

    # Create dummy files if they don't exist
    if not bim_path.exists():
        bim_path.touch()
    if not fam_path.exists():
        fam_path.touch()

    with pytest.raises(FileNotFoundError, match="PLINK .bed file not found"):
        read_genotype_data(MISSING_BED_PLINK_PATH_PREFIX, format="plink")

    # Clean up dummy files
    if bim_path.exists(): bim_path.unlink()
    if fam_path.exists(): fam_path.unlink()


# @pytest.mark.skip(reason="Requires a valid .bed file generated from test data")
def test_read_genotype_plink_success(expected_plink_genotypes, expected_plink_marker_map):
    """Test reading a valid PLINK fileset (requires corresponding .bed file)."""
    # This test assumes a valid .bed file exists at VALID_PLINK_PATH_PREFIX
    bed_path = VALID_PLINK_PATH_PREFIX.with_suffix(".bed")
    if not bed_path.exists():
        pytest.skip(f"Skipping PLINK success test: {bed_path} not found. Generate it from VCF/BIM/FAM.")

    try:
        genotypes, marker_map = read_genotype_data(VALID_PLINK_PATH_PREFIX, format="plink")

        assert isinstance(genotypes, pd.DataFrame), "Genotypes should be a DataFrame"
        assert isinstance(marker_map, pd.DataFrame), "Marker map should be a DataFrame"
        assert not genotypes.empty, "Genotypes DataFrame should not be empty"
        assert not marker_map.empty, "Marker map DataFrame should not be empty"
        assert marker_map.index.name == "MarkerID", "Marker map index should be named 'MarkerID'"
        assert genotypes.columns.name == "MarkerID", "Genotypes columns should be named 'MarkerID'"

        # Check dtypes before comparison (allow float for genotypes due to NaN)
        assert genotypes.values.dtype == expected_plink_genotypes.values.dtype
        assert marker_map['pos'].dtype == expected_plink_marker_map['pos'].dtype
        assert marker_map['chr'].dtype == expected_plink_marker_map['chr'].dtype

        # Compare DataFrames (sort for robustness)
        genotypes_sorted = genotypes.sort_index(axis=1).sort_index(axis=0)
        expected_genotypes_sorted = expected_plink_genotypes.sort_index(axis=1).sort_index(axis=0)
        marker_map_sorted = marker_map.sort_index(axis=0)
        expected_marker_map_sorted = expected_plink_marker_map.sort_index(axis=0)

        # Genotypes should be exact integers now
        assert_frame_equal(genotypes_sorted, expected_genotypes_sorted, check_dtype=True)
        assert_frame_equal(marker_map_sorted, expected_marker_map_sorted, check_dtype=True)

    except FileNotFoundError:
         pytest.fail(f"Test PLINK files ({VALID_PLINK_PATH_PREFIX}.*) not found, check test setup.")
    except ImportError:
         pytest.fail("pandas-plink not installed, check test setup.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


def test_read_genotype_plink_file_not_found():
    """Test reading a non-existent PLINK fileset."""
    with pytest.raises(FileNotFoundError):
        # Expecting .bed, .bim, or .fam to be missing
        read_genotype_data(NON_EXISTENT_PATH, format="plink")


# --- HapMap Test Cases ---

def test_read_genotype_hapmap_success(expected_hapmap_genotypes, expected_hapmap_marker_map):
    """Test reading a valid HapMap file."""
    try:
        genotypes, marker_map = read_genotype_data(VALID_HAPMAP_PATH, format="hapmap")

        assert isinstance(genotypes, pd.DataFrame), "Genotypes should be a DataFrame"
        assert isinstance(marker_map, pd.DataFrame), "Marker map should be a DataFrame"
        assert not genotypes.empty, "Genotypes DataFrame should not be empty"
        assert not marker_map.empty, "Marker map DataFrame should not be empty"
        assert marker_map.index.name == "MarkerID", "Marker map index should be named 'MarkerID'"
        assert genotypes.columns.name == "MarkerID", "Genotypes columns should be named 'MarkerID'"

        # Check dtypes
        assert genotypes.values.dtype == expected_hapmap_genotypes.values.dtype
        assert marker_map['pos'].dtype == expected_hapmap_marker_map['pos'].dtype
        assert marker_map['chr'].dtype == expected_hapmap_marker_map['chr'].dtype
        assert marker_map['allele1'].dtype == expected_hapmap_marker_map['allele1'].dtype
        assert marker_map['allele2'].dtype == expected_hapmap_marker_map['allele2'].dtype

        # Compare DataFrames (sort for robustness)
        genotypes_sorted = genotypes.sort_index(axis=1).sort_index(axis=0)
        expected_genotypes_sorted = expected_hapmap_genotypes.sort_index(axis=1).sort_index(axis=0)
        marker_map_sorted = marker_map.sort_index(axis=0)
        expected_marker_map_sorted = expected_hapmap_marker_map.sort_index(axis=0)

        assert_frame_equal(genotypes_sorted, expected_genotypes_sorted, check_dtype=True)
        assert_frame_equal(marker_map_sorted, expected_marker_map_sorted, check_dtype=True)

    except FileNotFoundError:
         pytest.fail(f"Test HapMap file ({VALID_HAPMAP_PATH}) not found, check test setup.")
    except Exception as e:
        pytest.fail(f"Function raised unexpected exception: {e}")


def test_read_genotype_hapmap_file_not_found():
    """Test reading a non-existent HapMap file."""
    with pytest.raises(FileNotFoundError):
        read_genotype_data(NON_EXISTENT_PATH.with_suffix(".hapmap"), format="hapmap")


# --- General Test Cases ---
# TODO: Add tests for required library import errors (e.g., pandas-plink, cyvcf2).
# TODO: Add tests for specific kwargs passed to underlying readers.
