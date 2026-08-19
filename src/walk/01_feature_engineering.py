# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Feature Engineering with Feature Store
# MAGIC %md
# MAGIC # Walk: Feature Engineering
# MAGIC
# MAGIC This notebook creates a **Feature Store table** from our Lending Club data. The Feature Store ensures that the exact same transformations applied during training are automatically applied at inference time. No more train/serve skew.
# MAGIC
# MAGIC We'll:
# MAGIC 1. Load the raw data and apply the same cleaning logic from crawl
# MAGIC 2. Write the cleaned features to a Feature Store table
# MAGIC 3. The training notebook will read from this table directly

# COMMAND ----------

# DBTITLE 1,Setup
# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Parameters
dbutils.widgets.text("catalog", "main", "Catalog")

# COMMAND ----------

# DBTITLE 1,Configuration
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = "lending_club_walk"
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.loan_features"
VOLUME_PATH = "/Volumes/samples/databricks/datasets/lending-club-loan-stats/LoanStats_2018Q2.csv"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# DBTITLE 1,Load and clean
# MAGIC %md
# MAGIC ## Load raw data and apply cleaning logic
# MAGIC
# MAGIC We replicate the same data prep from crawl but package it as a reusable function. This becomes the **feature computation logic** that the Feature Store will version and serve.

# COMMAND ----------

# DBTITLE 1,Feature computation function
from pyspark.sql import functions as F, DataFrame


def compute_loan_features(raw_df: DataFrame) -> DataFrame:
    """Transform raw Lending Club data into model-ready features.
    
    This is the single source of truth for feature logic.
    Both training and inference use this function.
    """
    # --- Label engineering ---
    default_statuses = ["Charged Off", "Late (31-120 days)", "Late (16-30 days)"]
    exclude_statuses = ["Current", "In Grace Period"]

    df = (
        raw_df
        .filter(~F.col("loan_status").isin(exclude_statuses))
        .filter(F.col("loan_status").isNotNull())
        .withColumn(
            "is_default",
            F.when(F.col("loan_status").isin(default_statuses), 1).otherwise(0),
        )
    )

    # --- Drop leaky / useless columns ---
    leaky_cols = [
        "loan_status", "funded_amnt", "funded_amnt_inv",
        "out_prncp", "out_prncp_inv",
        "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
        "total_rec_int", "total_rec_late_fee",
        "recoveries", "collection_recovery_fee",
        "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
        "last_credit_pull_d", "issue_d", "pymnt_plan",
        "initial_list_status", "policy_code",
    ]
    id_text_cols = ["id", "member_id", "url", "desc", "emp_title", "title", "zip_code"]
    hardship_cols = [c for c in df.columns if c.startswith("hardship_") or c.startswith("debt_settlement") or c.startswith("settlement_")]
    joint_cols = [c for c in df.columns if "joint" in c or c.startswith("sec_app_")]

    drop_cols = [c for c in set(leaky_cols + id_text_cols + hardship_cols + joint_cols) if c in df.columns]
    df = df.drop(*drop_cols)

    # --- Clean numeric-as-string columns ---
    df = df.withColumn("int_rate", F.regexp_replace("int_rate", "%", "").cast("double"))
    df = df.withColumn("revol_util", F.regexp_replace("revol_util", "%", "").cast("double"))
    df = df.withColumn("term", F.trim(F.regexp_replace("term", " months", "")).cast("double"))
    df = df.withColumn(
        "emp_length",
        F.when(F.col("emp_length").isin("n/a", "N/A"), None)
        .otherwise(
            F.regexp_replace(
                F.regexp_replace("emp_length", r"\+? years?", ""),
                "< 1", "0"
            )
        ).cast("double"),
    )

    # --- Add a unique key for Feature Store lookups ---
    df = df.withColumn("loan_id", F.monotonically_increasing_id())

    return df

# COMMAND ----------

# DBTITLE 1,Apply feature computation
raw_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(VOLUME_PATH)
)

features_df = compute_loan_features(raw_df)
print(f"Feature table: {features_df.count():,} rows x {len(features_df.columns)} columns")
features_df.display()

# COMMAND ----------

# DBTITLE 1,Write to Feature Store
# MAGIC %md
# MAGIC ## Write to Feature Store
# MAGIC
# MAGIC The Feature Store table is a Delta table with metadata that tracks:
# MAGIC - Which columns are features vs. keys vs. labels
# MAGIC - The computation logic that produced them
# MAGIC - A primary key for point lookups at serving time

# COMMAND ----------

# DBTITLE 1,Create Feature Store table
from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()

# Drop the table if it exists (for idempotent reruns)
spark.sql(f"DROP TABLE IF EXISTS {FEATURE_TABLE}")

fe.create_table(
    name=FEATURE_TABLE,
    primary_keys=["loan_id"],
    df=features_df,
    description="Lending Club loan features for default prediction. Cleaned and labeled from raw data.",
)

print(f"✓ Feature table written: {FEATURE_TABLE}")
print(f"  Primary key: loan_id")
print(f"  Rows: {features_df.count():,}")