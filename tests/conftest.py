import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder
        .master("local[*]")
        .appName("price-paid-pipeline-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def make_raw_row(
    transaction_id,
    price,
    date_of_transfer,
    postcode,
    property_type="D",
    old_new="N",
    duration="F",
    paon="1",
    saon="",
    street="HIGH ST",
    locality="",
    town_city="LONDON",
    district="HACKNEY",
    county="GREATER LONDON",
    ppd_category="A",
    record_status="A",
):
    """Return a dict matching the 16-column raw PPD schema."""
    return {
        "transaction_id": transaction_id,
        "price": price,
        "date_of_transfer": date_of_transfer,
        "postcode": postcode,
        "property_type": property_type,
        "old_new": old_new,
        "duration": duration,
        "paon": paon,
        "saon": saon,
        "street": street,
        "locality": locality,
        "town_city": town_city,
        "district": district,
        "county": county,
        "ppd_category": ppd_category,
        "record_status": record_status,
    }


def make_lookup_df(spark, rows):
    """
    Build a Spark DataFrame with columns (postcode, lsoa_code).

    Args:
        spark: active SparkSession
        rows: list of (postcode, lsoa_code) tuples
    """
    return spark.createDataFrame(rows, schema=["postcode", "lsoa_code"])
