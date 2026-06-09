from pathlib import Path
import sys


try:
    import matplotlib.pyplot as plt
    import pandas as pd
except ImportError as exc:
    print(f"Missing dependency: {exc.name}")
    print("Install dependencies with: pip install pandas matplotlib")
    sys.exit(1)


OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output"


def build_sample_data() -> pd.DataFrame:
    rows = [
        ("2026-01-05", "East", "Laptop", 8, 6200, 4200),
        ("2026-01-12", "North", "Phone", 20, 3200, 2100),
        ("2026-01-18", "South", "Tablet", 14, 2600, 1700),
        ("2026-02-03", "East", "Phone", 18, 3300, 2150),
        ("2026-02-09", "West", "Laptop", 6, 6500, 4300),
        ("2026-02-21", "North", "Headphones", 35, 580, 260),
        ("2026-03-04", "South", "Laptop", 7, 6400, 4250),
        ("2026-03-10", "West", "Tablet", 15, 2550, 1680),
        ("2026-03-19", "East", "Headphones", 42, 620, 280),
        ("2026-04-02", "North", "Laptop", 9, 6600, 4400),
        ("2026-04-14", "South", "Phone", 22, 3100, 2050),
        ("2026-04-24", "West", "Headphones", 38, 600, 270),
    ]
    columns = ["date", "region", "product", "units", "unit_price", "unit_cost"]
    df = pd.DataFrame(rows, columns=columns)

    df["date"] = pd.to_datetime(df["date"])
    df["revenue"] = df["units"] * df["unit_price"]
    df["cost"] = df["units"] * df["unit_cost"]
    df["profit"] = df["revenue"] - df["cost"]
    df["profit_margin"] = df["profit"] / df["revenue"]
    return df


def summarize_sales(df: pd.DataFrame) -> None:
    total_revenue = df["revenue"].sum()
    total_profit = df["profit"].sum()
    profit_margin = total_profit / total_revenue

    print("\n=== Sales overview ===")
    print(f"Total revenue: {total_revenue:,.0f}")
    print(f"Total profit:  {total_profit:,.0f}")
    print(f"Profit margin: {profit_margin:.2%}")

    print("\n=== Revenue by region ===")
    region_summary = (
        df.groupby("region", as_index=False)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("units", "sum"))
        .sort_values("revenue", ascending=False)
    )
    print(region_summary.to_string(index=False))

    print("\n=== Profit by product ===")
    product_summary = (
        df.groupby("product", as_index=False)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("units", "sum"))
        .assign(profit_margin=lambda data: data["profit"] / data["revenue"])
        .sort_values("profit", ascending=False)
    )
    print(product_summary.to_string(index=False, formatters={"profit_margin": "{:.2%}".format}))

    monthly_summary = (
        df.groupby(df["date"].dt.to_period("M"))
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("units", "sum"))
        .reset_index()
    )
    monthly_summary["date"] = monthly_summary["date"].astype(str)

    OUTPUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUTPUT_DIR / "sample_sales.csv", index=False)
    region_summary.to_csv(OUTPUT_DIR / "region_summary.csv", index=False)
    product_summary.to_csv(OUTPUT_DIR / "product_summary.csv", index=False)
    monthly_summary.to_csv(OUTPUT_DIR / "monthly_summary.csv", index=False)


def draw_charts(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    monthly = (
        df.groupby(df["date"].dt.to_period("M"))
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .reset_index()
    )
    monthly["date"] = monthly["date"].astype(str)

    plt.figure(figsize=(8, 4.5))
    plt.plot(monthly["date"], monthly["revenue"], marker="o", label="Revenue")
    plt.plot(monthly["date"], monthly["profit"], marker="o", label="Profit")
    plt.title("Monthly Revenue and Profit")
    plt.xlabel("Month")
    plt.ylabel("Amount")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_revenue_profit.png", dpi=160)
    plt.close()

    product_profit = df.groupby("product")["profit"].sum().sort_values(ascending=False)

    plt.figure(figsize=(8, 4.5))
    product_profit.plot(kind="bar", color="#2f80ed")
    plt.title("Profit by Product")
    plt.xlabel("Product")
    plt.ylabel("Profit")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "product_profit.png", dpi=160)
    plt.close()


def main() -> None:
    df = build_sample_data()

    print("=== Raw data preview ===")
    print(df.head().to_string(index=False))

    summarize_sales(df)
    draw_charts(df)

    print(f"\nDone. Output files were saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
