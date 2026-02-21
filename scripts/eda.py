#!/usr/bin/env python3
"""Generate datathon-ready EDA plots and tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from heart_risk.preprocessing import load_and_prepare


sns.set_theme(style="whitegrid")


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    fig_dir = outdir / "figures"
    table_dir = outdir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_and_prepare(args.data)
    df = X.copy()
    df["Heart_Disease"] = y

    # Summary table by outcome.
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    summary = df[numeric_cols].groupby(df["Heart_Disease"]).agg(["mean", "median"])
    summary.to_csv(table_dir / "summary_by_outcome.csv")

    # Class balance.
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x="Heart_Disease", ax=ax)
    ax.set_title("Class Balance")
    ax.set_xlabel("Heart_Disease (0=No, 1=Yes)")
    _save(fig, fig_dir / "class_balance.png")

    # Distribution comparison.
    for col in ["Age", "BMI", "Daily_Steps", "Hours_of_Sleep", "Heart_Rate", "Pulse_Pressure"]:
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.kdeplot(data=df, x=col, hue="Heart_Disease", common_norm=False, fill=True, alpha=0.3, ax=ax)
        ax.set_title(f"{col} distribution by Heart Disease")
        _save(fig, fig_dir / f"kde_{col}.png")

    # Judge-friendly bins (only when source columns exist).
    if "BMI" in df.columns:
        df["BMI_bin"] = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 100], labels=["Under", "Normal", "Over", "Obese"])
    if "Daily_Steps" in df.columns:
        df["Steps_bin"] = pd.cut(df["Daily_Steps"], bins=[0, 4000, 7000, 10000, 50000], labels=["<4k", "4k-7k", "7k-10k", ">10k"])
    if "Hours_of_Sleep" in df.columns:
        df["Sleep_bin"] = pd.cut(df["Hours_of_Sleep"], bins=[0, 6, 7, 9, 24], labels=["<6", "6-7", "7-9", ">9"])
    if "Age" in df.columns:
        df["Age_bin"] = pd.cut(df["Age"], bins=[0, 40, 50, 60, 120], labels=["<40", "40-49", "50-59", "60+"])
    if "age" in df.columns:
        df["Age_bin"] = pd.cut(df["age"], bins=[0, 40, 50, 60, 120], labels=["<40", "40-49", "50-59", "60+"])

    for feature in ["BMI_bin", "Steps_bin", "Sleep_bin", "Smoker", "Age_bin", "sex", "cp", "exang"]:
        if feature not in df.columns:
            continue
        rates = df.groupby(feature, dropna=False)["Heart_Disease"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=rates, x=feature, y="Heart_Disease", ax=ax)
        ax.set_title(f"Heart disease rate by {feature}")
        ax.set_ylabel("Heart disease rate")
        ax.set_ylim(0, min(1, rates["Heart_Disease"].max() * 1.25 + 0.02))
        _save(fig, fig_dir / f"risk_rate_{feature}.png")

    # Correlation heatmap on numeric features.
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr(method="spearman")
    corr.to_csv(table_dir / "spearman_correlation.csv")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman Correlation Heatmap")
    _save(fig, fig_dir / "correlation_heatmap.png")

    print(f"Saved EDA outputs to: {outdir}")


if __name__ == "__main__":
    main()
