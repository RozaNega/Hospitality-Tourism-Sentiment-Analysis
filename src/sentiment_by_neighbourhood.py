
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

SENTIMENT_DIR = PROJECT_DIR / "data" / "sentiment"

OUTPUT_DIR = PROJECT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = ["New York", "London"]

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

# Exclude neighbourhoods with fewer than 100 reviews
MIN_REVIEWS = 100

# Show the top 10 neighbourhoods in each ranking
TOP_N = 10


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("AirbnbSentimentByNeighbourhood")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# ============================================================
# 3. ANALYZE SENTIMENT BY NEIGHBOURHOOD
# ============================================================

def analyze_neighbourhood(city):

    input_path = SENTIMENT_DIR / city / "reviews_with_sentiment"

    print(f"\nProcessing neighbourhoods for {city}...")

    df = spark.read.parquet(str(input_path))

    # Use the cleaned neighbourhood field
    df = (
        df.filter(
            F.col("neighbourhood_cleansed").isNotNull()
            & (F.trim(F.col("neighbourhood_cleansed")) != "")
        )
        .filter(F.col("sentiment").isin(SENTIMENT_ORDER))
    )

    # Count reviews by neighbourhood and sentiment
    neighbourhood_counts = (
        df.groupBy("neighbourhood_cleansed", "sentiment")
        .agg(F.count("*").alias("review_count"))
    )

    # Calculate total reviews per neighbourhood
    neighbourhood_window = Window.partitionBy(
        "neighbourhood_cleansed"
    )

    results = (
        neighbourhood_counts
        .withColumn(
            "neighbourhood_total",
            F.sum("review_count").over(neighbourhood_window)
        )
        .filter(F.col("neighbourhood_total") >= MIN_REVIEWS)
        .withColumn(
            "percentage",
            F.round(
                F.col("review_count") /
                F.col("neighbourhood_total") * 100,
                2
            )
        )
        .withColumn("city", F.lit(city))
        .select(
            "city",
            "neighbourhood_cleansed",
            "sentiment",
            "review_count",
            "neighbourhood_total",
            "percentage"
        )
    )

    # Collect only aggregated neighbourhood results
    result_pd = results.toPandas()

    print(
        f"\n{city.upper()} NEIGHBOURHOOD SENTIMENT RESULTS"
    )

    print(f"Neighbourhoods meeting threshold: "
          f"{result_pd['neighbourhood_cleansed'].nunique()}")

    print("\nTOP 10 NEIGHBOURHOODS BY POSITIVE SENTIMENT")

    positive = (
        result_pd[result_pd["sentiment"] == "Positive"]
        .sort_values("percentage", ascending=False)
        .head(TOP_N)
    )

    print(positive.to_string(index=False))

    print("\nTOP 10 NEIGHBOURHOODS BY NEGATIVE SENTIMENT")

    negative = (
        result_pd[result_pd["sentiment"] == "Negative"]
        .sort_values("percentage", ascending=False)
        .head(TOP_N)
    )

    print(negative.to_string(index=False))

    return result_pd


# ============================================================
# 4. PROCESS BOTH CITIES
# ============================================================

try:

    all_results = []

    for city in CITIES:

        city_results = analyze_neighbourhood(city)

        all_results.append(city_results)

    neighbourhood_data = pd.concat(
        all_results,
        ignore_index=True
    )


    # ========================================================
    # 5. SAVE COMPLETE RESULTS
    # ========================================================

    csv_path = (
        OUTPUT_DIR / "sentiment_by_neighbourhood.csv"
    )

    neighbourhood_data.to_csv(csv_path, index=False)

    print(f"\nComplete results saved: {csv_path}")


    # ========================================================
    # 6. CREATE POSITIVE SENTIMENT CHARTS
    # ========================================================

    for city in CITIES:

        city_data = neighbourhood_data[
            (neighbourhood_data["city"] == city)
            & (neighbourhood_data["sentiment"] == "Positive")
        ]

        top_positive = (
            city_data
            .sort_values("percentage", ascending=False)
            .head(TOP_N)
            .sort_values("percentage")
        )

        plt.figure(figsize=(11, 7))

        plt.barh(
            top_positive["neighbourhood_cleansed"],
            top_positive["percentage"]
        )

        plt.title(
            f"Top {TOP_N} Neighbourhoods by Positive Sentiment - {city}"
        )

        plt.xlabel("Positive Reviews (%)")
        plt.ylabel("Neighbourhood")
        plt.xlim(0, 100)

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR /
            f"{city.lower().replace(' ', '_')}_top_positive_neighbourhoods.png"
        )

        plt.savefig(output_file, dpi=300)
        plt.close()

        print(f"Saved chart: {output_file}")


    # ========================================================
    # 7. CREATE NEGATIVE SENTIMENT CHARTS
    # ========================================================

    for city in CITIES:

        city_data = neighbourhood_data[
            (neighbourhood_data["city"] == city)
            & (neighbourhood_data["sentiment"] == "Negative")
        ]

        top_negative = (
            city_data
            .sort_values("percentage", ascending=False)
            .head(TOP_N)
            .sort_values("percentage")
        )

        plt.figure(figsize=(11, 7))

        plt.barh(
            top_negative["neighbourhood_cleansed"],
            top_negative["percentage"]
        )

        plt.title(
            f"Top {TOP_N} Neighbourhoods by Negative Sentiment - {city}"
        )

        plt.xlabel("Negative Reviews (%)")
        plt.ylabel("Neighbourhood")
        plt.xlim(0, 100)

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR /
            f"{city.lower().replace(' ', '_')}_top_negative_neighbourhoods.png"
        )

        plt.savefig(output_file, dpi=300)
        plt.close()

        print(f"Saved chart: {output_file}")


    # ========================================================
    # 8. SAVE CITY SUMMARY
    # ========================================================

    summary = (
        neighbourhood_data
        .pivot_table(
            index=["city", "neighbourhood_cleansed"],
            columns="sentiment",
            values="percentage",
            fill_value=0
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR / "neighbourhood_sentiment_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print(f"\nNeighbourhood summary saved: {summary_path}")


    # ========================================================
    # 9. COMPLETION
    # ========================================================

    print("\n======================================")
    print("NEIGHBOURHOOD SENTIMENT ANALYSIS COMPLETED")
    print("======================================")

    print(f"Output folder: {OUTPUT_DIR}")

    print(
        f"Minimum reviews required per neighbourhood: {MIN_REVIEWS}"
    )

finally:

    spark.stop()
