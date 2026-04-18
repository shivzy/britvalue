"""Parse, validate, enrich, and write Price Paid Data transactions.

Runs on AWS Athena for Apache Spark. The `spark` session is injected by Athena.
"""

import logging
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType, IntegerType, LongType, StringType,
    StructField, StructType, TimestampType,
)
from config import PipelineConfig

logger = logging.getLogger(__name__)

RAW_SCHEMA = StructType([
    StructField("transaction_id",   StringType(), True),
    StructField("price",            LongType(),   True),
    StructField("date_of_transfer", StringType(), True),
    StructField("postcode",         StringType(), True),
    StructField("property_type",    StringType(), True),
    StructField("old_new",          StringType(), True),
    StructField("duration",         StringType(), True),
    StructField("paon",             StringType(), True),
    StructField("saon",             StringType(), True),
    StructField("street",           StringType(), True),
    StructField("locality",         StringType(), True),
    StructField("town_city",        StringType(), True),
    StructField("district",         StringType(), True),
    StructField("county",           StringType(), True),
    StructField("ppd_category",     StringType(), True),
    StructField("record_status",    StringType(), True),
])

DEAD_LETTER_SCHEMA = StructType([
    StructField("raw_row",      StringType(),    True),
    StructField("reason",       StringType(),    True),
    StructField("ingestion_ts", TimestampType(), True),
])


def _raw_row_expr() -> F.Column:
    """Concatenate all 16 raw columns into a comma-separated string."""
    cols = [c.name for c in RAW_SCHEMA.fields]
    return F.concat_ws(",", *[F.col(c).cast(StringType()) for c in cols])


def validate_and_route(df: DataFrame, ingestion_ts: datetime) -> tuple[DataFrame, DataFrame]:
    """Split df into (valid_df, dead_letter_df).

    :param df: raw transactions DataFrame
    :param ingestion_ts: timestamp to attach to dead-letter records
    :return: (valid, dead_letter) tuple
    """
    ts_lit = F.lit(ingestion_ts).cast(TimestampType())

    reason_col = (
        F.when(
            F.col("transaction_id").isNull()
            | F.col("price").isNull()
            | F.col("date_of_transfer").isNull()
            | F.col("postcode").isNull(),
            F.lit("MISSING_FIELD"),
        )
        .when(F.col("price") <= 0, F.lit("INVALID_PRICE"))
        .when(F.trim(F.col("postcode")) == "", F.lit("NULL_POSTCODE"))
        .otherwise(F.lit(None).cast(StringType()))
    )

    tagged = df.withColumn("_reason", reason_col)

    dead = (
        tagged.filter(F.col("_reason").isNotNull())
        .select(
            _raw_row_expr().alias("raw_row"),
            F.col("_reason").alias("reason"),
            ts_lit.alias("ingestion_ts"),
        )
    )

    valid = tagged.filter(F.col("_reason").isNull()).drop("_reason")
    return valid, dead


def parse_dates(df: DataFrame) -> DataFrame:
    """Convert date_of_transfer string to DateType and add year column."""
    df = df.withColumn(
        "date_of_transfer",
        F.to_date(F.col("date_of_transfer"), "yyyy-MM-dd HH:mm").cast(DateType()),
    )
    df = df.withColumn("year", F.year(F.col("date_of_transfer")).cast(IntegerType()))
    return df


def enrich_with_lsoa(
    valid_df: DataFrame,
    lookup_path: str,
    spark: SparkSession,
    ingestion_ts: datetime,
) -> tuple[DataFrame, DataFrame]:
    """Left-join valid_df against the postcode->LSOA lookup.

    :return: (enriched_df, unmatched_dead_letter_df)
    """
    lookup = spark.read.parquet(lookup_path)
    lookup = lookup.withColumn(
        "postcode_norm", F.upper(F.trim(F.col("postcode")))
    ).select(F.col("postcode_norm").alias("_lookup_pc"), F.col("lsoa_code"))

    joined = valid_df.withColumn(
        "_pc_norm", F.upper(F.trim(F.col("postcode")))
    ).join(F.broadcast(lookup), F.col("_pc_norm") == F.col("_lookup_pc"), "left")

    ts_lit = F.lit(ingestion_ts).cast(TimestampType())

    unmatched_dead = (
        joined.filter(F.col("lsoa_code").isNull())
        .select(
            _raw_row_expr().alias("raw_row"),
            F.lit("UNMATCHED_POSTCODE").alias("reason"),
            ts_lit.alias("ingestion_ts"),
        )
    )

    enriched = joined.filter(F.col("lsoa_code").isNotNull()).drop("_pc_norm", "_lookup_pc")
    return enriched, unmatched_dead


def write_processed(enriched_df: DataFrame, processed_path: str, database_name: str, spark: SparkSession) -> None:
    """Write enriched transactions partitioned by year and register Athena table."""
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    (
        enriched_df.write
        .format("parquet")
        .mode("overwrite")
        .partitionBy("year")
        .save(processed_path)
    )

    spark.sql(f"CREATE DATABASE IF NOT EXISTS `{database_name}`")
    spark.sql(f"DROP TABLE IF EXISTS `{database_name}`.`transactions`")
    spark.sql(
        f"""
        CREATE TABLE `{database_name}`.`transactions`
        USING PARQUET
        LOCATION '{processed_path}'
        """
    )
    spark.sql(f"MSCK REPAIR TABLE `{database_name}`.`transactions`")


def write_dead_letter(dead_df: DataFrame, dead_letter_base: str) -> None:
    """Write dead-letter records partitioned by reason."""
    (
        dead_df.write
        .format("parquet")
        .mode("append")
        .partitionBy("reason")
        .save(dead_letter_base)
    )


def run_ingest(spark: SparkSession, config: PipelineConfig) -> None:
    start_time = datetime.utcnow()
    logger.info("ingest stage started at %s", start_time.isoformat())

    raw_path = f"s3://{config.bucket}/{config.raw_key}"
    lookup_path = f"s3://{config.bucket}/{config.reference_key}"
    processed_path = f"s3://{config.bucket}/{config.processed_prefix}"
    dead_letter_path = f"s3://{config.bucket}/{config.dead_letter_prefix}"

    ingestion_ts = datetime.utcnow()

    raw_df = spark.read.schema(RAW_SCHEMA).option("header", "false").csv(raw_path)
    valid_df, dead_df = validate_and_route(raw_df, ingestion_ts)
    valid_df = parse_dates(valid_df)
    enriched_df, unmatched_dead_df = enrich_with_lsoa(valid_df, lookup_path, spark, ingestion_ts)

    write_processed(enriched_df, processed_path, config.database_name, spark)
    write_dead_letter(dead_df.union(unmatched_dead_df), dead_letter_path)

    end_time = datetime.utcnow()
    logger.info("ingest stage completed | start=%s end=%s", start_time.isoformat(), end_time.isoformat())


if "spark" in dir() or "spark" in vars():  # noqa: F821
    _config = PipelineConfig()
    try:
        run_ingest(spark, _config)  # noqa: F821
        logger.info("stage=ingest status=SUCCESS")
    except Exception as exc:
        logger.error("stage=ingest status=FAILED error_type=%s message=%s", type(exc).__name__, str(exc))
        raise
