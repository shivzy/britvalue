"""Compute per-group current median price using recent-window expansion.

Runs on AWS Athena for Apache Spark. The `spark` session is injected by Athena.

Algorithm:
  Pass 1: Compute per-group anchor stats and determine effective window W.
  Pass 2: Filter to transactions within W, compute median.
"""

import logging
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

from config import PipelineConfig

logger = logging.getLogger(__name__)

GROUP_COLS = ["lsoa_code", "property_type", "old_new", "duration"]


def load_category_a(spark: SparkSession, processed_path: str) -> DataFrame:
    """Read processed transactions and filter to Category A only."""
    return spark.read.parquet(processed_path).filter(F.col("ppd_category") == "A")


def compute_anchor_stats(df: DataFrame) -> DataFrame:
    """Add max_date, max_year, and years_back columns per group."""
    window = (
        __import__("pyspark.sql.window", fromlist=["Window"])
        .Window.partitionBy(*GROUP_COLS)
    )

    df = df.withColumn("max_date", F.max("date_of_transfer").over(window))
    df = df.withColumn("max_year", F.year("max_date").cast(IntegerType()))
    df = df.withColumn(
        "years_back",
        (F.col("max_year") - F.year("date_of_transfer")).cast(IntegerType()),
    )
    return df


def compute_effective_window(
    df: DataFrame,
    min_transactions: int,
    max_years: int,
    initial_window_years: int,
) -> DataFrame:
    """Pass 1: determine effective window W per group.

    :return: DataFrame with GROUP_COLS + [max_date, max_year, effective_w, excluded]
    """
    counts_df = (
        df.groupBy(*GROUP_COLS, "max_date", "max_year", "years_back")
        .agg(F.count("*").alias("cnt_at_w"))
    )

    agg_df = (
        counts_df.groupBy(*GROUP_COLS, "max_date", "max_year")
        .agg(
            F.collect_list(
                F.struct(F.col("years_back"), F.col("cnt_at_w"))
            ).alias("wb_counts")
        )
    )

    min_tx = min_transactions
    max_w = max_years - 1
    init_w = initial_window_years - 1

    def _find_w(wb_counts):
        if not wb_counts:
            return -1
        count_map = {}
        for row in wb_counts:
            count_map[row["years_back"]] = row["cnt_at_w"]
        cumulative = 0
        for w in range(0, max_w + 1):
            cumulative += count_map.get(w, 0)
            if w >= init_w and cumulative >= min_tx:
                return w
        return -1

    find_w_udf = F.udf(_find_w, IntegerType())

    result = agg_df.withColumn("effective_w", find_w_udf(F.col("wb_counts")))
    result = result.withColumn("excluded", F.col("effective_w") == -1)
    return result.drop("wb_counts")


def compute_medians(anchored_df: DataFrame, window_df: DataFrame) -> DataFrame:
    """Pass 2: join effective_w, filter to window, compute median price per group."""
    qualifying = window_df.filter(~F.col("excluded")).select(*GROUP_COLS, "effective_w")
    joined = anchored_df.join(qualifying, on=GROUP_COLS, how="inner")
    in_window = joined.filter(F.col("years_back") <= F.col("effective_w"))

    output = (
        in_window.groupBy(*GROUP_COLS, "max_date", "max_year", "effective_w")
        .agg(
            F.percentile_approx("price", 0.5).cast("double").alias("median_price"),
            F.count("*").alias("transaction_count"),
        )
    )

    output = output.withColumn(
        "window_start_date",
        F.to_date(
            F.concat_ws(
                "-",
                (F.col("max_year") - F.col("effective_w")).cast("string"),
                F.lit("01"),
                F.lit("01"),
            ),
            "yyyy-MM-dd",
        ),
    )
    output = output.withColumnRenamed("max_date", "window_end_date")

    return output.select(
        "lsoa_code", "property_type", "old_new", "duration",
        "median_price", "window_start_date", "window_end_date", "transaction_count",
    )


def write_output(output_df: DataFrame, output_path: str, database_name: str, spark: SparkSession) -> None:
    """Write output to S3 and register Athena table."""
    output_df.coalesce(1).write.format("parquet").mode("overwrite").save(output_path)

    spark.sql(f"CREATE DATABASE IF NOT EXISTS `{database_name}`")
    spark.sql(f"DROP TABLE IF EXISTS `{database_name}`.`current_medians`")
    spark.sql(
        f"""
        CREATE TABLE `{database_name}`.`current_medians`
        USING PARQUET
        LOCATION '{output_path}'
        """
    )


def run_current_medians(spark: SparkSession, config: PipelineConfig) -> None:
    start_time = datetime.utcnow()
    logger.info("stage=current_medians status=STARTED start=%s", start_time.isoformat())

    processed_path = f"s3://{config.bucket}/{config.processed_prefix}"
    output_path = f"s3://{config.bucket}/{config.output_prefix}"

    cat_a_df = load_category_a(spark, processed_path)
    anchored_df = compute_anchor_stats(cat_a_df)
    anchored_df.cache()

    window_df = compute_effective_window(
        anchored_df,
        min_transactions=config.min_transactions,
        max_years=config.max_years,
        initial_window_years=config.initial_window_years,
    )

    excluded_count = window_df.filter(F.col("excluded")).count()
    if excluded_count > 0:
        logger.warning("excluded_groups=%d (cannot satisfy min_transactions=%d within max_years=%d)",
                       excluded_count, config.min_transactions, config.max_years)

    output_df = compute_medians(anchored_df, window_df)
    output_count = output_df.cache().count()

    logger.info("qualifying_groups=%d excluded_groups=%d", output_count, excluded_count)

    write_output(output_df, output_path, config.database_name, spark)

    end_time = datetime.utcnow()
    logger.info("stage=current_medians status=SUCCESS output_record_count=%d excluded_groups=%d",
                output_count, excluded_count)


if "spark" in dir() or "spark" in vars():  # noqa: F821
    _config = PipelineConfig()
    try:
        run_current_medians(spark, _config)  # noqa: F821
        logger.info("stage=current_medians status=SUCCESS")
    except Exception as exc:
        logger.error("stage=current_medians status=FAILED error_type=%s message=%s", type(exc).__name__, str(exc))
        raise
