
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
    .appName("AirbnbSentimentByRoomType")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# ============================================================
# 3. ANALYZE SENTIMENT BY ROOM TYPE
# ============================================================

def analyze_room_type(city):

    input_path = SENTIMENT_DIR / city / "reviews_with_sentiment"

    print(f"\nProcessing room types for {city}...")

    df = spark.read.parquet(str(input_path))

    # Remove records without a room type or valid sentiment
    df = (
        df.filter(
            F.col("room_type").isNotNull()
            & (F.trim(F.col("room_type")) != "")
        )
        .filter(F.col("sentiment").isin(SENTIMENT_ORDER))
    )

    # Count reviews by room type and sentiment
    room_counts = (
        df.groupBy("room_type", "sentiment")
        .agg(F.count("*").alias("review_count"))
    )

    # Calculate total reviews for each room type
    room_window = Window.partitionBy("room_type")

    room_results = (
        room_counts
        .withColumn(
            "room_type_total",
            F.sum("review_count").over(room_window)
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("review_count") /
                F.col("room_type_total") * 100,
                2
            )
        )
        .withColumn("city", F.lit(city))
        .select(
            "city",
            "room_type",
            "sentiment",
            "review_count",
            "room_type_total",
            "percentage"
        )
        .orderBy("room_type", "sentiment")
    )

    # Collect only the aggregated results
    results = room_results.toPandas()

    print(f"\n{city.upper()} SENTIMENT BY ROOM TYPE")

    print(results.to_string(index=False))

    return results


# ============================================================
# 4. PROCESS BOTH CITIES
# ============================================================

try:

    all_results = []

    for city in CITIES:

        city_results = analyze_room_type(city)

        all_results.append(city_results)

    room_data = pd.concat(
        all_results,
        ignore_index=True
    )


    # ========================================================
    # 5. SAVE COMBINED RESULTS
    # ========================================================

    csv_path = OUTPUT_DIR / "sentiment_by_room_type.csv"

    room_data.to_csv(csv_path, index=False)

    print(f"\nResults saved: {csv_path}")


    # ========================================================
    # 6. CREATE SENTIMENT CHART FOR EACH CITY
    # ========================================================

    for city in CITIES:

        city_data = room_data[
            room_data["city"] == city
        ]

        pivot_data = city_data.pivot(
            index="room_type",
            columns="sentiment",
            values="percentage"
        ).fillna(0)

        # Keep sentiment columns in a consistent order
        pivot_data = pivot_data.reindex(
            columns=SENTIMENT_ORDER,
            fill_value=0
        )

        ax = pivot_data.plot(
            kind="bar",
            stacked=True,
            figsize=(12, 7)
        )

        ax.set_title(
            f"Sentiment Distribution by Room Type - {city}"
        )

        ax.set_xlabel("Room Type")
        ax.set_ylabel("Percentage of Reviews")

        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=45)

        ax.legend(title="Sentiment")

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR /
            f"{city.lower().replace(' ', '_')}_room_type_sentiment.png"
        )

        plt.savefig(output_file, dpi=300)
        plt.close()

        print(f"Saved chart: {output_file}")


    # ========================================================
    # 7. COMPARE POSITIVE SENTIMENT BETWEEN CITIES
    # ========================================================

    positive_data = room_data[
        room_data["sentiment"] == "Positive"
    ]

    comparison = positive_data.pivot(
        index="room_type",
        columns="city",
        values="percentage"
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_title(
        "Positive Sentiment by Room Type: New York vs London"
    )

    ax.set_xlabel("Room Type")
    ax.set_ylabel("Positive Reviews (%)")

    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)

    ax.legend(title="City")

    plt.tight_layout()

    comparison_path = (
        OUTPUT_DIR / "positive_sentiment_room_type_comparison.png"
    )

    plt.savefig(comparison_path, dpi=300)
    plt.close()

    print(f"\nSaved comparison chart: {comparison_path}")


    # ========================================================
    # 8. COMPLETION
    # ========================================================

    print("\n======================================")
    print("ROOM TYPE SENTIMENT ANALYSIS COMPLETED")
    print("======================================")

    print(f"Output folder: {OUTPUT_DIR}")


finally:

    spark.stop()
