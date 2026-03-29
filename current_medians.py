"""
current_medians.py — Compute per-group current median price using recent-window expansion.

Runs on AWS Athena for Apache Spark. The `spark` session is injected by Athena;
this script does NOT create one.

Algorithm (single-pass window):
  Pass 1: Filter Category A, compute per-group anchor stats (max_date, years_back),
          aggregate cumulative counts per years_back, determine effective window W.
  Pass 2: Join W back to transactions, filter years_back <= W, compute median.
"""

import logging
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

from config import PipelineConfig

logger = logging.getLogger(__name__)

# Group key columns
GROUP_COLS = ["lsoa_code", "property_type", "old_new", "duration"]


# ---------------------------------------------------------------------------
# 4.1  Read processed layer, filter Category A, compute anchor stats
# ---------------------------------------------------------------------------

def load_category_a(spark: SparkSession, processed_path: str) -> DataFrame:
    """Read processed transactions and filter to Category A only."""
    return (
        spark.read.parquet(processed_path)
        .filter(F.col("ppd_category") == "A")
    )


def compute_anchor_stats(df: DataFrame) -> DataFrame:
    """
    Add per-group anchor columns to each transaction row:
      - max_date:   most recent date_of_transfer in the group
      - max_year:   calendar year of max_date
      - years_back: max_year - year(date_of_transfer)
    """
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


# ---------------------------------------------------------------------------
# 4.2  Recent-window expansion — Pass 1
# ---------------------------------------------------------------------------

def compute_effective_window(
    df: DataFrame,
    min_transactions: int,
    max_years: int,
    initial_window_years: int,
) -> DataFrame:
    """
    Pass 1: For each group, determine the effective window W.

    Returns a DataFrame with GROUP_COLS + [max_date, max_year, effective_w, excluded].
    excluded=True means the group cannot satisfy min_transactions within max_years.

    Strategy:
      - Aggregate per (group, years_back) to get count_at_w.
      - Collect as a map from years_back -> count.
      - Use a UDF to find the smallest W in [initial_window_years-1, max_years-1]
        where cumulative count >= min_transactions.
    """
    # Count transactions at each years_back value per group
    counts_df = (
        df.groupBy(*GROUP_COLS, "max_date", "max_year", "years_back")
        .agg(F.count("*").alias("cnt_at_w"))
    )

    # Collect (years_back, cnt) pairs per group, then find W via UDF
    agg_df = (
        counts_df.groupBy(*GROUP_COLS, "max_date", "max_year")
        .agg(
            F.collect_list(
                F.struct(F.col("years_back"), F.col("cnt_at_w"))
            ).alias("wb_counts")
        )
    )

    # UDF: given list of {years_back, cnt_at_w} structs, find effective W
    min_tx = min_transactions
    max_w = max_years - 1          # inclusive upper bound (0-indexed)
    init_w = initial_window_years - 1  # inclusive lower bound (0-indexed)

    def _find_w(wb_counts):
        """
        wb_counts: list of Row(years_back=int, cnt_at_w=int)
        Returns effective W (int) or -1 if excluded.
        """
        if not wb_counts:
            return -1
        # Build cumulative count: cum[w] = sum of cnt where years_back <= w
        count_map = {}
        for row in wb_counts:
            count_map[row["years_back"]] = row["cnt_at_w"]

        cumulative = 0
        for w in range(0, max_w + 1):
            cumulative += count_map.get(w, 0)
            if w >= init_w and cumulative >= min_tx:
                return w
        return -1  # excluded

    find_w_udf = F.udf(_find_w, IntegerType())

    result = agg_df.withColumn("effective_w", find_w_udf(F.col("wb_counts")))
    result = result.withColumn("excluded", F.col("effective_w") == -1)
    return result.drop("wb_counts")


# ---------------------------------------------------------------------------
# 4.4  Pass 2 — filter, compute median, build Output_Table
# ---------------------------------------------------------------------------

def compute_medians(
    anchored_df: DataFrame,
    window_df: DataFrame,
) -> DataFrame:
    """
    Pass 2: join effective_w back to transactions, filter years_back <= W,
    compute percentile_approx(price, 0.5) per group.

    Returns Output_Table DataFrame.
    """
    # Keep only qualifying groups (not excluded)
    # Drop max_date and max_year — anchored_df already carries them, avoiding ambiguity
    qualifying = window_df.filter(~F.col("excluded")).select(
        *GROUP_COLS, "effective_w"
    )

    # Join W onto each transaction row
    joined = anchored_df.join(qualifying, on=GROUP_COLS, how="inner")

    # Filter to transactions within the effective window
    in_window = joined.filter(F.col("years_back") <= F.col("effective_w"))

    # Aggregate: median price, transaction count, window dates
    output = (
        in_window.groupBy(*GROUP_COLS, "max_date", "max_year", "effective_w")
        .agg(
            F.percentile_approx("price", 0.5).cast("double").alias("median_price"),
            F.count("*").alias("transaction_count"),
        )
    )

    # Build window_start_date: January 1st of (max_year - effective_w)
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

    # window_end_date = max_date of the group
    output = output.withColumnRenamed("max_date", "window_end_date")

    return output.select(
        "lsoa_code",
        "property_type",
        "old_new",
        "duration",
        "median_price",
        "window_start_date",
        "window_end_date",
        "transaction_count",
    )


# ---------------------------------------------------------------------------
# Write output and register Athena table
# ---------------------------------------------------------------------------

def write_output(
    output_df: DataFrame,
    output_path: str,
    database_name: str,
    spark: SparkSession,
) -> None:
    """Write Output_Table to S3 and register/replace Athena table."""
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


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def run_current_medians(spark: SparkSession, config: PipelineConfig) -> None:
    start_time = datetime.utcnow()
    logger.info("stage=current_medians status=STARTED start=%s", start_time.isoformat())

    processed_path = f"s3://{config.bucket}/{config.processed_prefix}"
    output_path = f"s3://{config.bucket}/{config.output_prefix}"

    # 4.1 Load Category A transactions and compute anchor stats
    cat_a_df = load_category_a(spark, processed_path)
    anchored_df = compute_anchor_stats(cat_a_df)
    anchored_df.cache()

    # 4.2 Pass 1 — determine effective window W per group
    window_df = compute_effective_window(
        anchored_df,
        min_transactions=config.min_transactions,
        max_years=config.max_years,
        initial_window_years=config.initial_window_years,
    )

    # Log excluded groups
    excluded_count = window_df.filter(F.col("excluded")).count()
    if excluded_count > 0:
        logger.warning(
            "stage=current_medians excluded_groups=%d "
            "(cannot satisfy min_transactions=%d within max_years=%d)",
            excluded_count,
            config.min_transactions,
            config.max_years,
        )

    # 4.4 Pass 2 — compute medians and build Output_Table
    output_df = compute_medians(anchored_df, window_df)
    output_count = output_df.cache().count()

    logger.info(
        "stage=current_medians qualifying_groups=%d excluded_groups=%d",
        output_count,
        excluded_count,
    )

    # Write and register
    write_output(output_df, output_path, config.database_name, spark)

    end_time = datetime.utcnow()
    logger.info(
        "stage=current_medians status=SUCCESS start=%s end=%s "
        "output_record_count=%d excluded_groups=%d",
        start_time.isoformat(),
        end_time.isoformat(),
        output_count,
        excluded_count,
    )


# ---------------------------------------------------------------------------
# Entry point — Athena injects `spark` into the module's global namespace.
# The guard prevents execution when the module is imported in tests.
# ---------------------------------------------------------------------------

if "spark" in dir() or "spark" in vars():  # noqa: F821
    _config = PipelineConfig()
    try:
        run_current_medians(spark, _config)  # noqa: F821
        logger.info("stage=current_medians status=SUCCESS")
    except Exception as exc:
        logger.error(
            "stage=current_medians status=FAILED error_type=%s message=%s",
            type(exc).__name__,
            str(exc),
        )
        raise
