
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


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("AirbnbYearlySentimentTrends")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# ============================================================
# 3. PROCESS YEARLY SENTIMENT DATA
# ============================================================

def analyze_city_trends(city):

    input_path = SENTIMENT_DIR / city / "reviews_with_sentiment"

    print(f"\nProcessing yearly trends for {city}...")

    df = spark.read.parquet(str(input_path))

    # Extract year from review date
    df = (
        df.withColumn(
            "review_year",
            F.year(F.to_date(F.col("review_date")))
        )
        .filter(F.col("review_year").isNotNull())
        .filter(F.col("sentiment").isin(SENTIMENT_ORDER))
    )

    # Count reviews by year and sentiment
    yearly_counts = (
        df.groupBy("review_year", "sentiment")
        .agg(F.count("*").alias("review_count"))
    )

    # Calculate total reviews per year
    yearly_window = Window.partitionBy("review_year")

    yearly_results = (
        yearly_counts
        .withColumn(
            "yearly_total",
            F.sum("review_count").over(yearly_window)
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("review_count") /
                F.col("yearly_total") * 100,
                2
            )
        )
        .withColumn("city", F.lit(city))
        .select(
            "city",
            "review_year",
            "sentiment",
            "review_count",
            "yearly_total",
            "percentage"
        )
        .orderBy("review_year", "sentiment")
    )

    # Collect only the aggregated results
    results = yearly_results.toPandas()

    print(f"\n{city} YEARLY SENTIMENT RESULTS")

    print(results.to_string(index=False))

    return results


# ============================================================
# 4. ANALYZE BOTH CITIES
# ============================================================

try:

    all_results = []

    for city in CITIES:

        city_results = analyze_city_trends(city)

        all_results.append(city_results)

    yearly_data = pd.concat(
        all_results,
        ignore_index=True
    )


    # ========================================================
    # 5. SAVE YEARLY RESULTS
    # ========================================================

    csv_path = OUTPUT_DIR / "yearly_sentiment_results.csv"

    yearly_data.to_csv(csv_path, index=False)

    print(f"\nYearly results saved: {csv_path}")


    # ========================================================
    # 6. CREATE YEARLY SENTIMENT CHARTS
    # ========================================================

    for city in CITIES:

        city_data = yearly_data[
            yearly_data["city"] == city
        ]

        plt.figure(figsize=(11, 6))

        for sentiment in SENTIMENT_ORDER:

            sentiment_data = city_data[
                city_data["sentiment"] == sentiment
            ].sort_values("review_year")

            plt.plot(
                sentiment_data["review_year"],
                sentiment_data["percentage"],
                marker="o",
                label=sentiment
            )

        plt.title(f"Yearly Sentiment Trends - {city}")

        plt.xlabel("Year")
        plt.ylabel("Percentage of Reviews")

        plt.xticks(
            sorted(city_data["review_year"].unique()),
            rotation=45
        )

        plt.ylim(0, 100)

        plt.grid(True, alpha=0.3)
        plt.legend(title="Sentiment")

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR /
            f"{city.lower().replace(' ', '_')}_yearly_sentiment.png"
        )

        plt.savefig(output_file, dpi=300)
        plt.close()

        print(f"Saved chart: {output_file}")


    # ========================================================
    # 7. COMPARE POSITIVE SENTIMENT BY CITY AND YEAR
    # ========================================================

    positive_data = yearly_data[
        yearly_data["sentiment"] == "Positive"
    ]

    comparison = positive_data.pivot(
        index="review_year",
        columns="city",
        values="percentage"
    )

    plt.figure(figsize=(11, 6))

    for city in CITIES:

        if city in comparison.columns:

            plt.plot(
                comparison.index,
                comparison[city],
                marker="o",
                label=city
            )

    plt.title("Yearly Positive Sentiment Comparison")

    plt.xlabel("Year")
    plt.ylabel("Positive Reviews (%)")

    plt.xticks(
        comparison.index,
        rotation=45
    )

    plt.ylim(0, 100)

    plt.grid(True, alpha=0.3)
    plt.legend(title="City")

    plt.tight_layout()

    comparison_path = (
        OUTPUT_DIR / "yearly_positive_sentiment_comparison.png"
    )

    plt.savefig(comparison_path, dpi=300)
    plt.close()

    print(f"\nSaved comparison chart: {comparison_path}")


    # ========================================================
    # 8. COMPLETION
    # ========================================================

    print("\n======================================")
    print("YEARLY SENTIMENT ANALYSIS COMPLETED")
    print("======================================")

    print(f"Output folder: {OUTPUT_DIR}")

    print(
        "\nNote: The 2026 results may represent only part "
        "of the year because the dataset is a snapshot."
    )

finally:

    spark.stop()
