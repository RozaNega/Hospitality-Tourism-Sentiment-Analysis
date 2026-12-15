
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

OUTPUT_DIR = PROJECT_DIR / "reports" / "comparative_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = ["New York", "London"]

print("STARTING FINAL COMPARATIVE ANALYSIS")


# ============================================================
# 2. LOAD EXISTING ANALYSIS RESULTS
# ============================================================

def load_csv(filename):

    path = FIGURES_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print(f"Loading: {filename}")

    return pd.read_csv(path)


overall = load_csv("city_sentiment_comparison.csv")

yearly = load_csv("yearly_sentiment_results.csv")

room_type = load_csv("sentiment_by_room_type.csv")

neighbourhood = load_csv("sentiment_by_neighbourhood.csv")


# Remove unnecessary CSV index columns, if present
for df in [overall, yearly, room_type, neighbourhood]:

    df.drop(
        columns=[
            col for col in df.columns
            if col.startswith("Unnamed:")
        ],
        inplace=True,
        errors="ignore"
    )


# ============================================================
# 3. OVERALL CITY SENTIMENT COMPARISON
# ============================================================

print("\nOVERALL SENTIMENT COMPARISON")

overall_summary = (
    overall
    .set_index("sentiment")
    .reindex(["Positive", "Neutral", "Negative"])
    .reset_index()
)

print(overall_summary.to_string(index=False))

overall_summary.to_csv(
    OUTPUT_DIR / "overall_city_comparison.csv",
    index=False
)


# ============================================================
# 4. YEARLY SENTIMENT COMPARISON
# ============================================================

print("\nYEARLY POSITIVE SENTIMENT COMPARISON")

positive_yearly = yearly[
    yearly["sentiment"] == "Positive"
].copy()

# Compare 2019 and 2025, avoiding incomplete 2026 data
selected_years = positive_yearly[
    positive_yearly["review_year"].isin([2019, 2025])
]

yearly_comparison = selected_years.pivot(
    index="city",
    columns="review_year",
    values="percentage"
).reset_index()

print(yearly_comparison.to_string(index=False))

yearly_comparison.to_csv(
    OUTPUT_DIR / "yearly_positive_comparison.csv",
    index=False
)


# ============================================================
# 5. ROOM TYPE COMPARISON
# ============================================================

print("\nPOSITIVE SENTIMENT BY ROOM TYPE")

positive_rooms = room_type[
    room_type["sentiment"] == "Positive"
]

room_comparison = positive_rooms.pivot(
    index="room_type",
    columns="city",
    values="percentage"
).reset_index()

print(room_comparison.to_string(index=False))

room_comparison.to_csv(
    OUTPUT_DIR / "room_type_comparison.csv",
    index=False
)


# ============================================================
# 6. NEIGHBOURHOOD COMPARISON
# ============================================================

print("\nTOP 5 NEIGHBOURHOODS BY POSITIVE SENTIMENT")

positive_neighbourhoods = neighbourhood[
    neighbourhood["sentiment"] == "Positive"
].copy()

negative_neighbourhoods = neighbourhood[
    neighbourhood["sentiment"] == "Negative"
].copy()

for city in CITIES:

    city_positive = (
        positive_neighbourhoods[
            positive_neighbourhoods["city"] == city
        ]
        .sort_values(
            "percentage",
            ascending=False
        )
        .head(5)
    )

    print(f"\n{city} - TOP POSITIVE NEIGHBOURHOODS")

    print(
        city_positive[
            [
                "neighbourhood_cleansed",
                "review_count",
                "neighbourhood_total",
                "percentage"
            ]
        ].to_string(index=False)
    )


    city_negative = (
        negative_neighbourhoods[
            negative_neighbourhoods["city"] == city
        ]
        .sort_values(
            "percentage",
            ascending=False
        )
        .head(5)
    )

    print(f"\n{city} - TOP NEGATIVE NEIGHBOURHOODS")

    print(
        city_negative[
            [
                "neighbourhood_cleansed",
                "review_count",
                "neighbourhood_total",
                "percentage"
            ]
        ].to_string(index=False)
    )


# Save neighbourhood comparison tables

positive_neighbourhoods.to_csv(
    OUTPUT_DIR / "positive_neighbourhood_results.csv",
    index=False
)

negative_neighbourhoods.to_csv(
    OUTPUT_DIR / "negative_neighbourhood_results.csv",
    index=False
)


# ============================================================
# 7. GENERATE FINAL FINDINGS REPORT
# ============================================================

report_lines = []

report_lines.append(
    "HOSPITALITY AND TOURISM SENTIMENT ANALYSIS"
)

report_lines.append(
    "NEW YORK AND LONDON COMPARATIVE FINDINGS"
)

report_lines.append("=" * 60)

report_lines.append(
    "\n1. OVERALL SENTIMENT"
)

for _, row in overall_summary.iterrows():

    report_lines.append(
        f"{row['sentiment']}: "
        f"New York = {row['New York']}%, "
        f"London = {row['London']}%"
    )


report_lines.append(
    "\n2. POSITIVE SENTIMENT: 2019 VS 2025"
)

for _, row in yearly_comparison.iterrows():

    report_lines.append(
        f"{row['city']}: "
        f"2019 = {row[2019]}%, "
        f"2025 = {row[2025]}%"
    )


report_lines.append(
    "\n3. POSITIVE SENTIMENT BY ROOM TYPE"
)

for _, row in room_comparison.iterrows():

    report_lines.append(
        f"{row['room_type']}: "
        f"New York = {row['New York']}%, "
        f"London = {row['London']}%"
    )


report_lines.append(
    "\n4. NEIGHBOURHOOD ANALYSIS"
)

for city in CITIES:

    best = (
        positive_neighbourhoods[
            positive_neighbourhoods["city"] == city
        ]
        .sort_values("percentage", ascending=False)
        .head(1)
    )

    worst = (
        negative_neighbourhoods[
            negative_neighbourhoods["city"] == city
        ]
        .sort_values("percentage", ascending=False)
        .head(1)
    )

    if not best.empty and not worst.empty:

        report_lines.append(
            f"{city}: Highest positive sentiment = "
            f"{best.iloc[0]['neighbourhood_cleansed']} "
            f"({best.iloc[0]['percentage']}%)."
        )

        report_lines.append(
            f"{city}: Highest negative sentiment = "
            f"{worst.iloc[0]['neighbourhood_cleansed']} "
            f"({worst.iloc[0]['percentage']}%)."
        )


report_lines.append(
    "\n5. METHODOLOGICAL LIMITATIONS"
)

report_lines.append(
    "- VADER sentiment scores are estimates, not verified labels."
)

report_lines.append(
    "- VADER is primarily designed for English text."
)

report_lines.append(
    "- Review sentiment does not directly measure accommodation quality."
)

report_lines.append(
    "- The 2026 dataset represents an incomplete year."
)

report_lines.append(
    "- New York and London prices use different currencies."
)

report_lines.append(
    "- Neighbourhood results use a minimum review threshold."
)


report_path = OUTPUT_DIR / "final_comparative_findings.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 8. COMPLETION
# ============================================================

print("\n======================================")
print("COMPARATIVE ANALYSIS COMPLETED")
print("======================================")

print(f"\nResults saved in: {OUTPUT_DIR}")

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    print(f"- {file.name}")

print("\nFINAL COMPARATIVE FINDINGS")

print("\n".join(report_lines))
