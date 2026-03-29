"""
annual_medians.py — Compute per-year group median prices.

Runs on AWS Athena for Apache Spark. The `spark` session is injected by Athena;
this script does NOT create one.

Groups: (lsoa_code, property_type, old_new, duration, calendar_year)
Output: one row per group with annual_median_price and transaction_count.
"""

import logging
import sys
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config import PipelineConfig

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger("annual_medians")

# ---------------------------------------------------------------------------
# 6.1  Read processed layer, filter Category A, compute annual medians
# ---------------------------------------------------------------------------

def compute_annual_medians(spark: SparkSession, processed_path: str) -> DataFrame:
    """
    Read Category A transactions and compute median price per
    (lsoa_code, property_type, old_new, duration, calendar_year).
    Groups with zero transactions are naturally absent.
    """
    df = (
        spark.read.parquet(processed_path)
        .filter(F.col("ppd_category") == "A")
    )

    return (
        df.groupBy(
            "lsoa_code", "property_type", "old_new", "duration",
            F.col("year").alias("calendar_year"),
        )
        .agg(
            F.percentile_approx("price", 0.5).cast("double").alias("annual_median_price"),
            F.count("*").alias("transaction_count"),
        )
    )


# ---------------------------------------------------------------------------
# 6.2  Write Annual_Medians_Table and register Athena table
# ---------------------------------------------------------------------------

def write_output(
    output_df: DataFrame,
    output_path: str,
    database_name: str,
    spark: SparkSession,
) -> None:
    output_df.coalesce(1).write.format("parquet").mode("overwrite").save(output_path)

    spark.sql(f"CREATE DATABASE IF NOT EXISTS `{database_name}`")
    spark.sql(f"DROP TABLE IF EXISTS `{database_name}`.`annual_medians`")
    spark.sql(
        f"""
        CREATE TABLE `{database_name}`.`annual_medians`
        USING PARQUET
        LOCATION '{output_path}'
        """
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_annual_medians(spark: SparkSession, config: PipelineConfig) -> None:
    start_time = datetime.utcnow()
    logger.info("annual_medians started at %s", start_time.isoformat())

    processed_path = f"s3://{config.bucket}/{config.processed_prefix}"
    output_path = f"s3://{config.bucket}/{config.annual_prefix}"

    output_df = compute_annual_medians(spark, processed_path)
    write_output(output_df, output_path, config.database_name, spark)

    end_time = datetime.utcnow()
    logger.info(
        "annual_medians completed | start=%s end=%s elapsed=%s",
        start_time.isoformat(),
        end_time.isoformat(),
        str(end_time - start_time),
    )


# ---------------------------------------------------------------------------
# Entry point — Athena injects `spark`; guard prevents execution on import.
# ---------------------------------------------------------------------------

if "spark" in dir() or "spark" in vars():  # noqa: F821
    _config = PipelineConfig()
    try:
        run_annual_medians(spark, _config)  # noqa: F821
        logger.info("stage=annual_medians status=SUCCESS")
    except Exception as exc:
        logger.error(
            "stage=annual_medians status=FAILED error_type=%s message=%s",
            type(exc).__name__,
            str(exc),
        )
        raise
