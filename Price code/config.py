from dataclasses import dataclass


@dataclass
class PipelineConfig:
    bucket: str = "cse6242-standon60"
    raw_key: str = "pp-complete.csv"
    reference_key: str = "lookup_pc_lsoa.parquet"
    processed_prefix: str = "processed/transactions"
    output_prefix: str = "output/current_medians"
    annual_prefix: str = "output/annual_medians"
    dead_letter_prefix: str = "dead_letter"
    min_transactions: int = 10
    max_years: int = 10
    initial_window_years: int = 3
    database_name: str = "cse6242"
