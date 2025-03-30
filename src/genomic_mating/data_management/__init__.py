# src/genomic_mating/data_management/__init__.py
from .phenotype_io import read_phenotype_data
from .genotype_io import read_genotype_data

__all__ = ["read_phenotype_data", "read_genotype_data"]
