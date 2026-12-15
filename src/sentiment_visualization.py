
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

SENTIMENT_DIR = PROJECT_DIR / "data" / "sentiment"

OUTPUT_DIR = PROJECT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = ["New York", "London"]

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]


# ============================================================
# 2. LOAD SENTIMENT DATA
# ============================================================

def load_city_data(city):

    input_path = SENTIMENT_DIR / city / "reviews_with_sentiment"

    print(f"\nLoading {city} sentiment data...")

    df = pd.read_parquet(input_path)

    print(f"{city} records loaded: {len(df):,}")

    return df


# ============================================================
# 3. CALCULATE SENTIMENT DISTRIBUTION
# ============================================================

def calculate_sentiment_distribution(df, city):

    distribution = (
        df["sentiment"]
        .value_counts()
        .reindex(SENTIMENT_ORDER, fill_value=0)
    )

    total = distribution.sum()

    percentages = (distribution / total) * 100

    print(f"\n{city} SENTIMENT DISTRIBUTION")

    for sentiment in SENTIMENT_ORDER:
        print(
            f"{sentiment}: "
            f"{distribution[sentiment]:,} "
            f"({percentages[sentiment]:.2f}%)"
        )

    return distribution, percentages


# ============================================================
# 4. SENTIMENT DISTRIBUTION CHART
# ============================================================

def create_sentiment_pie_chart(distribution, city):

    plt.figure(figsize=(8, 6))

    plt.pie(
        distribution,
        labels=distribution.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title(f"{city} Airbnb Review Sentiment Distribution")

    plt.tight_layout()

    output_file = OUTPUT_DIR / f"{city.lower().replace(' ', '_')}_sentiment.png"

    plt.savefig(output_file, dpi=300)

    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# 5. LOAD BOTH CITIES
# ============================================================

city_data = {}

for city in CITIES:

    df = load_city_data(city)

    distribution, percentages = calculate_sentiment_distribution(
        df, city
    )

    city_data[city] = {
        "data": df,
        "distribution": distribution,
        "percentages": percentages
    }

    create_sentiment_pie_chart(distribution, city)


# ============================================================
# 6. CITY COMPARISON CHART
# ============================================================

comparison = pd.DataFrame({
    city: city_data[city]["percentages"]
    for city in CITIES
})

comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Sentiment Comparison: New York vs London")
plt.xlabel("Sentiment")
plt.ylabel("Percentage of Reviews")
plt.xticks(rotation=0)
plt.legend(title="City")
plt.tight_layout()

comparison_file = OUTPUT_DIR / "city_sentiment_comparison.png"

plt.savefig(comparison_file, dpi=300)

plt.close()

print(f"\nSaved: {comparison_file}")


# ============================================================
# 7. SAVE COMPARISON DATA
# ============================================================

comparison.to_csv(
    OUTPUT_DIR / "city_sentiment_comparison.csv"
)

print("\nComparison data saved successfully.")


# ============================================================
# 8. COMPLETION
# ============================================================

print("\n======================================")
print("SENTIMENT VISUALIZATION COMPLETED")
print("======================================")

print(f"Charts saved in: {OUTPUT_DIR}")
