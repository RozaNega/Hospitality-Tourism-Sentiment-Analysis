# Hospitality and Tourism Sentiment Analysis

Comparative Analysis of New York and London Airbnb Reviews

## 1. Project Overview

This project analyzes hospitality and tourism review data from New York and London using Big Data technologies and Natural Language Processing (NLP).

The main objective is to understand customer opinions and identify sentiment patterns in accommodation reviews. The project uses PySpark to process large datasets and VADER to classify review text into Positive, Neutral, and Negative sentiment.

The analysis compares the two cities based on overall sentiment, yearly sentiment trends, accommodation room types, and neighbourhood-level sentiment.

## 2. Project Objectives

- Collect and load accommodation datasets for New York and London.
- Inspect and clean raw datasets.
- Build an ETL pipeline for processing large datasets.
- Integrate customer reviews with accommodation listing information.
- Apply sentiment analysis to customer reviews.
- Analyze sentiment trends over time.
- Compare sentiment across different accommodation room types.
- Identify neighbourhoods with higher positive and negative sentiment.
- Generate visualizations and comparative findings.

### 3. Technologies Used

| Technology | Purpose |

| Python | Main programming language |
| PySpark | Large-scale data processing |
| Spark SQL | Data transformation and aggregation |
| Pandas | Working with aggregated results |
| VADER | Sentiment analysis |
| Matplotlib | Data visualization |
| Parquet | Processed data storage |
| GeoJSON | Neighbourhood geographic data |
| VS Code | Development environment |

### 4. Data Sources

The project uses Inside Airbnb datasets for:

- New York
- London

The datasets include:

- Listings: Accommodation information.
- Calendar: Availability information.
- Reviews: Customer feedback.
- Neighbourhoods: Geographic neighbourhood information.

The data is sourced from Inside Airbnb, an independent project, and is not an official Airbnb dataset.

### 5. Project Structure

```text
Hospitality and Tourism sentiment Analysis/
│
├── data/
│   ├── raw/
│   │   ├── New York/
│   │   └── London/
│   ├── cleaned/
│   ├── curated/
│   └── sentiment/
│
├── src/
│   ├── load_data.py
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── validate_cleaned_data.py
│   ├── build_curated_data.py
│   ├── analyze_data.py
│   ├── sentiment_analysis.py
│   ├── full_sentiment_analysis.py
│   ├── sentiment_visualization.py
│   ├── sentiment_trends.py
│   ├── sentiment_by_room_type.py
│   ├── sentiment_by_neighbourhood.py
│   └── comparative_analysis.py
│
├── reports/
│   ├── figures/
│   └── comparative_analysis/
│
├── notebooks/
├── logs/
├── requirements.txt
├── README.md
└── .gitignore
```

### 6. Data Processing Methodology

The project follows an ETL process:

Step 1: Extraction

Raw listings, calendar, and reviews datasets are loaded for both cities.

Step 2: Transformation

The datasets are inspected, cleaned, and standardized. Relevant fields are selected, and review data is joined with accommodation listing information.

Step 3: Loading

Cleaned and curated datasets are stored in Parquet format for efficient processing and analysis.

### 7. Sentiment Analysis

VADER is used to calculate positive, neutral, negative, and compound sentiment scores for each review.

Sentiment classification uses these thresholds:

- Positive: Compound score greater than or equal to 0.05.
- Neutral: Compound score between -0.05 and 0.05.
- Negative: Compound score less than or equal to -0.05.

The analysis includes:

- Overall city sentiment comparison.
- Yearly positive sentiment trends.
- Sentiment by accommodation room type.
- Positive and negative sentiment by neighbourhood.

### 8. Key Findings

The analysis processed:

| City | Number of Reviews |

| New York | 1,013,347 |
| London | 2,313,388 |

Overall sentiment results:

| Sentiment | New York | London |

| Positive | 87.91% | 83.31% |
| Neutral | 7.78% | 11.15% |
| Negative | 4.31% | 5.54% |

New York recorded a higher positive sentiment percentage than London in the analyzed review datasets.

Positive sentiment by room type was also higher in New York across all four room types included in the comparison.

The yearly analysis showed a decrease in positive sentiment percentages between 2019 and 2025 in both cities.

### 9. Methodological Limitations

- VADER sentiment scores are estimates, not manually verified sentiment labels.
- VADER is primarily designed for English text, so results for other languages may be less reliable.
- Customer review sentiment does not directly measure accommodation quality.
- The 2026 dataset represents an incomplete year.
- New York and London use different currencies: USD and GBP. Their prices should not be directly compared without currency conversion or normalization.
- Neighbourhood comparisons use a minimum review threshold.
- Review counts and sentiment percentages may be influenced by which customers choose to submit reviews.

### 10. How to Run the Project

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install -r requirements.txt
```

Run the scripts from the project root directory in the following order:

```powershell
python src/load_data.py
python src/inspect_data.py
python src/clean_data.py
python src/validate_cleaned_data.py
python src/build_curated_data.py
python src/analyze_data.py
python src/sentiment_analysis.py
python src/full_sentiment_analysis.py
python src/sentiment_visualization.py
python src/sentiment_trends.py
python src/sentiment_by_room_type.py
python src/sentiment_by_neighbourhood.py
python src/comparative_analysis.py
```

Note: The raw datasets must be downloaded separately and placed in the appropriate city folders. Java and PySpark must also be configured correctly.

### 11. Conclusion

This project demonstrates how Big Data processing and Natural Language Processing can be used to analyze large-scale hospitality review datasets.

By comparing New York and London, the project identifies differences in customer review sentiment across cities, years, room types, and neighbourhoods.

The findings provide an overview of customer opinions expressed in the available review data and demonstrate the value of data-driven analysis in the hospitality and tourism sector.

### 12. Acknowledgment

Data source: [Inside Airbnb](https://insideairbnb.com/)
