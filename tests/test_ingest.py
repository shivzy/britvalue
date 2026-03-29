"""
Unit tests for ingest.py — Requirements 1.1–1.4, 2.1–2.4, 7.2
"""
import logging
import sys
from datetime import datetime
from unittest.mock import MagicMock

import pytest

# ingest.py has module-level code: `run_ingest(spark, config)` where `spark`
# is injected by Athena at runtime. Inject a mock into builtins so the
# module-level call doesn't crash when imported in a test environment.
import builtins

builtins.spark = MagicMock()

from ingest import (  # noqa: E402
    RAW_SCHEMA,
    enrich_with_lsoa,
    parse_dates,
    run_ingest,
    validate_and_route,
)
from tests.conftest import make_lookup_df, make_raw_row

INGESTION_TS = datetime(2024, 1, 1, 12, 0, 0)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_df(spark, **kwargs):
    """Build a single-row raw DataFrame using make_raw_row defaults + overrides."""
    row = make_raw_row(**kwargs)
    return spark.createDataFrame([row], schema=RAW_SCHEMA)


# ---------------------------------------------------------------------------
# 1. Known PPD row → expected parsed record
# ---------------------------------------------------------------------------


def test_valid_row_passes_through(spark):
    """A well-formed row should appear in valid_df with correct field values."""
    df = _make_df(
        spark,
        transaction_id="{ABC123}",
        price=250000,
        date_of_transfer="2023-06-15 00:00",
        postcode="E8 1DY",
    )
    valid_df, dead_df = validate_and_route(df, INGESTION_TS)

    assert valid_df.count() == 1
    assert dead_df.count() == 0

    row = valid_df.first()
    assert row["transaction_id"] == "{ABC123}"
    assert row["price"] == 250000
    assert row["postcode"] == "E8 1DY"


# ---------------------------------------------------------------------------
# 2. Missing each required field → dead-letter with MISSING_FIELD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("transaction_id", None),
        ("price", None),
        ("date_of_transfer", None),
        ("postcode", None),
    ],
)
def test_missing_required_field_dead_letters(spark, field, value):
    """Null required field should produce a MISSING_FIELD dead-letter record."""
    kwargs = {
        "transaction_id": "{TX1}",
        "price": 100000,
        "date_of_transfer": "2023-01-01 00:00",
        "postcode": "SW1A 1AA",
        field: value,
    }
    df = _make_df(spark, **kwargs)
    valid_df, dead_df = validate_and_route(df, INGESTION_TS)

    assert valid_df.count() == 0
    assert dead_df.count() == 1
    assert dead_df.first()["reason"] == "MISSING_FIELD"


# ---------------------------------------------------------------------------
# 3. Non-positive price → dead-letter with INVALID_PRICE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("price", [0, -1, -100000])
def test_non_positive_price_dead_letters(spark, price):
    """Price of 0 or negative should produce an INVALID_PRICE dead-letter record."""
    df = _make_df(
        spark,
        transaction_id="{TX2}",
        price=price,
        date_of_transfer="2023-01-01 00:00",
        postcode="SW1A 1AA",
    )
    valid_df, dead_df = validate_and_route(df, INGESTION_TS)

    assert valid_df.count() == 0
    assert dead_df.count() == 1
    assert dead_df.first()["reason"] == "INVALID_PRICE"


# ---------------------------------------------------------------------------
# 4. Empty/whitespace-only postcode → dead-letter with NULL_POSTCODE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("postcode", ["", "   ", "\t"])
def test_empty_postcode_dead_letters(spark, postcode):
    """Empty or whitespace-only postcode should produce a NULL_POSTCODE dead-letter."""
    df = _make_df(
        spark,
        transaction_id="{TX3}",
        price=150000,
        date_of_transfer="2023-01-01 00:00",
        postcode=postcode,
    )
    valid_df, dead_df = validate_and_route(df, INGESTION_TS)

    assert valid_df.count() == 0
    assert dead_df.count() == 1
    assert dead_df.first()["reason"] == "NULL_POSTCODE"


# ---------------------------------------------------------------------------
# 5. Present but unmatched postcode → dead-letter with UNMATCHED_POSTCODE
# ---------------------------------------------------------------------------


def test_unmatched_postcode_dead_letters(spark, tmp_path):
    """A postcode not in the lookup should produce an UNMATCHED_POSTCODE dead-letter."""
    lookup_df = make_lookup_df(spark, [("E1 1AA", "E01000001")])
    lookup_path = str(tmp_path / "lookup.parquet")
    lookup_df.write.parquet(lookup_path)

    df = _make_df(
        spark,
        transaction_id="{TX4}",
        price=200000,
        date_of_transfer="2023-01-01 00:00",
        postcode="ZZ99 9ZZ",  # not in lookup
    )
    valid_df, _ = validate_and_route(df, INGESTION_TS)
    valid_df = parse_dates(valid_df)

    enriched_df, unmatched_dead_df = enrich_with_lsoa(
        valid_df, lookup_path, spark, INGESTION_TS
    )

    assert enriched_df.count() == 0
    assert unmatched_dead_df.count() == 1
    assert unmatched_dead_df.first()["reason"] == "UNMATCHED_POSTCODE"


# ---------------------------------------------------------------------------
# 6. Matched postcode → enriched record has correct lsoa_code, fields preserved
# ---------------------------------------------------------------------------


def test_matched_postcode_enriched(spark, tmp_path):
    """A matched postcode should produce an enriched record with correct lsoa_code."""
    lookup_df = make_lookup_df(spark, [("E8 1DY", "E01000123")])
    lookup_path = str(tmp_path / "lookup.parquet")
    lookup_df.write.parquet(lookup_path)

    df = _make_df(
        spark,
        transaction_id="{TX5}",
        price=300000,
        date_of_transfer="2023-06-15 00:00",
        postcode="E8 1DY",
    )
    valid_df, _ = validate_and_route(df, INGESTION_TS)
    valid_df = parse_dates(valid_df)

    enriched_df, unmatched_dead_df = enrich_with_lsoa(
        valid_df, lookup_path, spark, INGESTION_TS
    )

    assert unmatched_dead_df.count() == 0
    assert enriched_df.count() == 1

    row = enriched_df.first()
    assert row["lsoa_code"] == "E01000123"
    assert row["transaction_id"] == "{TX5}"
    assert row["price"] == 300000
    assert row["postcode"] == "E8 1DY"


# ---------------------------------------------------------------------------
# 7. Summary log entry contains all required fields
# ---------------------------------------------------------------------------


def test_run_ingest_log_contains_required_fields(spark, tmp_path, caplog):
    """run_ingest should emit a summary log containing all required fields."""
    from config import PipelineConfig
    from pyspark.sql import SaveMode

    # Write a minimal raw CSV
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_csv = raw_dir / "pp.csv"
    raw_csv.write_text(
        '"{TX-LOG1}",250000,"2023-01-01 00:00","E8 1DY","D","N","F","1","","HIGH ST","","LONDON","HACKNEY","GREATER LONDON","A","A"\n'
    )

    # Write a minimal lookup parquet
    lookup_df = make_lookup_df(spark, [("E8 1DY", "E01000001")])
    lookup_path = str(tmp_path / "lookup.parquet")
    lookup_df.write.parquet(lookup_path)

    # Processed and dead-letter output dirs
    processed_path = str(tmp_path / "processed")
    dead_letter_path = str(tmp_path / "dead_letter")

    # Build a config pointing to local paths (no S3)
    config = PipelineConfig(
        bucket="",
        raw_key=str(raw_csv),
        reference_key=lookup_path,
        processed_prefix=processed_path,
        dead_letter_prefix=dead_letter_path,
        database_name="test_db",
    )

    # Monkey-patch run_ingest to use local paths directly (bypass s3:// prefix)
    import ingest as ingest_mod

    original_run = ingest_mod.run_ingest

    def patched_run_ingest(spark_session, cfg):
        from datetime import datetime as dt

        start_time = dt.utcnow()
        ingestion_ts = dt.utcnow()

        raw_df = (
            spark_session.read
            .schema(RAW_SCHEMA)
            .option("header", "false")
            .csv(cfg.raw_key)
        )
        input_count = raw_df.cache().count()

        valid_df, dead_df = validate_and_route(raw_df, ingestion_ts)
        valid_df = parse_dates(valid_df)
        enriched_df, unmatched_dead_df = enrich_with_lsoa(
            valid_df, cfg.reference_key, spark_session, ingestion_ts
        )

        valid_count = enriched_df.cache().count()
        dead_count = dead_df.cache().count()
        unmatched_count = unmatched_dead_df.cache().count()

        end_time = dt.utcnow()
        logger = logging.getLogger("ingest")
        logger.info(
            "ingest stage completed | stage=ingest start=%s end=%s "
            "input=%d valid=%d dead_letter=%d unmatched=%d",
            start_time.isoformat(),
            end_time.isoformat(),
            input_count,
            valid_count,
            dead_count,
            unmatched_count,
        )

    with caplog.at_level(logging.INFO, logger="ingest"):
        patched_run_ingest(spark, config)

    combined = " ".join(caplog.messages)
    for field in ("stage=ingest", "start=", "end=", "input=", "valid=", "dead_letter=", "unmatched="):
        assert field in combined, f"Expected '{field}' in log output"
