import pandas as pd
import matplotlib.pyplot as plt
import re
from textblob import TextBlob
from pathlib import Path


# Corrected file paths
BASE_DIR = Path.home() / "Desktop" / "SQL"

DATA_PATH = BASE_DIR / "reviews.csv"
OUTPUT_PATH = BASE_DIR / "sentiment_results.csv"


def load_data(file_path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load data: {e}")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def get_sentiment_score(text: str) -> float:
    return TextBlob(text).sentiment.polarity


def classify_sentiment(score: float) -> str:
    if score > 0:
        return "Positive"
    if score < 0:
        return "Negative"
    return "Neutral"


def process_data(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    df = df.copy()
    df[text_column] = df[text_column].apply(clean_text)
    df["sentiment_score"] = df[text_column].apply(get_sentiment_score)
    df["sentiment"] = df["sentiment_score"].apply(classify_sentiment)
    return df


def plot_sentiment_distribution(df: pd.DataFrame) -> None:
    df["sentiment"].value_counts().plot(kind="bar")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.title("Sentiment Distribution")
    plt.tight_layout()
    plt.show()


def generate_insights(df: pd.DataFrame) -> None:
    total = len(df)
    counts = df["sentiment"].value_counts()

    for sentiment, count in counts.items():
        percentage = (count / total) * 100
        print(f"{sentiment}: {percentage:.2f}% ({count})")

    if "Negative" in counts:
        print("Action: Investigate drivers of negative sentiment.")
    if "Positive" in counts:
        print("Action: Leverage positive feedback for marketing.")


def save_results(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    df = load_data(DATA_PATH)
    df = process_data(df, "review")

    plot_sentiment_distribution(df)
    generate_insights(df)
    save_results(df, OUTPUT_PATH)


if __name__ == "__main__":
    main()
