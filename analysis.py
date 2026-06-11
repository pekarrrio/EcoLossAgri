import sys
import time
import requests
import pandas as pd
import numpy as np
from scipy.stats import gamma as gamma_dist, norm
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

COUNTRIES = {
    'France':  (46.2,   2.2),
    'Germany': (51.2,  10.4),
    'Spain':   (40.4,  -3.7),
    'Italy':   (41.9,  12.5),
    'Poland':  (52.2,  21.0),
    'Romania': (44.4,  26.1),
}

WHEAT_MONTHS = [4, 5, 6, 7]
MAIZE_MONTHS = [6, 7, 8, 9]

YEAR_START  = 2000
YEAR_END    = 2022
PRECIP_FROM = 1990
SPI_SCALE   = 6

FAOSTAT_FILE = 'faostat_yield.csv'


def fetch_precipitation(lat, lon, year_start=1990, year_end=2022):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   lat,
        "longitude":  lon,
        "start_date": f"{year_start}-01-01",
        "end_date":   f"{year_end}-12-31",
        "daily":      "precipitation_sum",
        "timezone":   "UTC",
    }
    r = requests.get(url, params=params, timeout=90)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame({
        "date":   pd.to_datetime(data["daily"]["time"]),
        "precip": data["daily"]["precipitation_sum"],
    })
    df["precip"] = pd.to_numeric(df["precip"], errors="coerce").fillna(0)
    return df


def daily_to_monthly(df):
    df = df.copy()
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    monthly = (
        df.groupby(["year", "month"])["precip"]
        .sum()
        .reset_index()
        .rename(columns={"precip": "precip_mm"})
    )
    return monthly


def compute_spi(monthly_df, scale=6):
    df = monthly_df.sort_values(["year", "month"]).reset_index(drop=True)
    precip = df["precip_mm"].values.astype(float)

    rolling = np.full(len(precip), np.nan)
    for i in range(scale - 1, len(precip)):
        rolling[i] = precip[i - scale + 1 : i + 1].sum()
    df["rolling"] = rolling
    df["spi"]     = np.nan

    for month in range(1, 13):
        mask = df["month"] == month
        vals = df.loc[mask, "rolling"].dropna().values

        if len(vals) < 8:
            continue

        q0      = np.mean(vals == 0)
        nonzero = vals[vals > 0]

        if len(nonzero) < 5:
            continue

        alpha, _, beta = gamma_dist.fit(nonzero, floc=0)

        for idx in df[mask].index:
            v = df.at[idx, "rolling"]
            if np.isnan(v):
                continue
            prob = q0 + (1 - q0) * gamma_dist.cdf(v, alpha, scale=beta) if v > 0 else q0 / 2
            df.at[idx, "spi"] = norm.ppf(np.clip(prob, 0.001, 0.999))

    return df


def season_spi(spi_df, months, year_start, year_end):
    sub = spi_df[spi_df["month"].isin(months) & spi_df["year"].between(year_start, year_end)]
    return sub.groupby("year")["spi"].mean().reset_index().rename(columns={"year": "Year", "spi": "SPI"})


def load_faostat(filepath, countries, year_start, year_end):
    try:
        df = pd.read_csv(filepath, encoding="latin-1")
    except FileNotFoundError:
        sys.exit(f"\n[ОШИБКА] Файл '{filepath}' не найден.\n")

    df = df[df["Element"] == "Yield"][["Area", "Item", "Year", "Value"]].copy()
    df.columns = ["Country", "Crop", "Year", "Yield_hg_ha"]
    df["Yield_t_ha"] = df["Yield_hg_ha"] / 10000
    df = df[df["Country"].isin(countries) & df["Year"].between(year_start, year_end)]
    return df


def detrend(series):
    x = np.arange(len(series), dtype=float)
    slope, intercept, *_ = stats.linregress(x, series)
    trend = slope * x + intercept
    return series - trend, trend, slope


def run_analysis(yield_df, spi_data):
    results  = []
    detailed = {c: {} for c in COUNTRIES}

    crops = [
        ("Wheat", "Wheat",       "wheat"),
        ("Maize", "Maize (corn)", "maize"),
    ]

    for country in COUNTRIES:
        for crop_label, crop_pattern, spi_key in crops:
            yld = yield_df[
                (yield_df["Country"] == country) &
                (yield_df["Crop"].str.contains(crop_pattern, case=False))
            ].sort_values("Year")

            if len(yld) < 10:
                continue

            years = yld["Year"].values
            y_raw = yld["Yield_t_ha"].values
            y_det, trend, slope_t = detrend(y_raw)

            merged = (
                pd.DataFrame({"Year": years, "Yield_anom": y_det})
                .merge(spi_data[country][spi_key], on="Year", how="inner")
                .dropna()
            )

            if len(merged) < 8:
                continue

            x, y = merged["SPI"].values, merged["Yield_anom"].values
            r, p  = stats.pearsonr(x, y)
            sl, ic, *_ = stats.linregress(x, y)

            results.append({
                "Country":    country,
                "Crop":       crop_label,
                "r":          round(r, 3),
                "p_value":    round(p, 4),
                "slope":      round(sl, 3),
                "n":          len(merged),
                "sig":        p < 0.05,
            })

            detailed[country][spi_key] = dict(
                merged=merged, trend=trend,
                years=years, y_raw=y_raw, y_det=y_det,
                r=r, p=p, sl=sl, ic=ic,
            )

    return pd.DataFrame(results), detailed


plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
COUNTRY_LIST = list(COUNTRIES.keys())


def _scatter_grid(detailed, spi_key, xlabel, title, fname):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()

    for i, country in enumerate(COUNTRY_LIST):
        ax = axes[i]
        if spi_key not in detailed.get(country, {}):
            ax.set_visible(False)
            continue

        d = detailed[country][spi_key]
        x, y = d["merged"]["SPI"].values, d["merged"]["Yield_anom"].values
        colors = ["firebrick" if xi < -1 else "steelblue" for xi in x]

        ax.scatter(x, y, c=colors, alpha=0.8, s=50, edgecolors="none")
        xl = np.linspace(x.min(), x.max(), 50)
        ax.plot(xl, d["sl"] * xl + d["ic"], "k-", lw=1.5)

        sig = " *" if d["p"] < 0.05 else ""
        ax.set_title(f'{country}   r = {d["r"]:.2f}{sig}  (p = {d["p"]:.3f})', fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Аномалия урожайности (т/га)", fontsize=9)
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.axvline(0, color="gray", ls="--", lw=0.8)
        ax.grid(True, alpha=0.25)

    fig.suptitle(title + "\n● Синий: норма/влажно   ● Красный: засуха (SPI < −1)", fontsize=11)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(f"{fname}.{ext}", bbox_inches="tight")
    plt.close()


def make_plots(results_df, detailed):
    pivot_r = results_df.pivot(index="Country", columns="Crop", values="r")
    pivot_p = results_df.pivot(index="Country", columns="Crop", values="p_value")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        pivot_r, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    for ri, row in enumerate(pivot_r.index):
        for ci, col in enumerate(pivot_r.columns):
            if pd.notna(pivot_p.loc[row, col]) and pivot_p.loc[row, col] < 0.05:
                ax.text(ci + 0.87, ri + 0.22, "*", fontsize=14, color="black", fontweight="bold")

    ax.set_title(
        "Корреляция SPI-6 (вегетационный период) с аномалиями урожайности\n(* p < 0.05)",
        fontsize=11,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(f"fig1_heatmap.{ext}", bbox_inches="tight")
    plt.close()

    _scatter_grid(
        detailed, "wheat", "SPI-6  апр–июл",
        "Пшеница: SPI-6 vs аномалия урожайности (2000–2022)",
        "fig2_scatter_wheat",
    )
    _scatter_grid(
        detailed, "maize", "SPI-6  июн–сен",
        "Кукуруза: SPI-6 vs аномалия урожайности (2000–2022)",
        "fig3_scatter_maize",
    )

    country = "France"
    if "wheat" in detailed.get(country, {}):
        d      = detailed[country]["wheat"]
        merged = d["merged"]
        yrs    = merged["Year"].values
        spi_v  = merged["SPI"].values
        yld_v  = merged["Yield_anom"].values

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(11, 6), sharex=True,
            gridspec_kw={"hspace": 0.06},
        )

        c_spi = ["firebrick" if v < -1 else ("salmon" if v < 0 else "steelblue") for v in spi_v]
        ax1.bar(yrs, spi_v, color=c_spi, alpha=0.85, width=0.8)
        ax1.axhline(-1,   color="orange", ls="--", lw=1.2, label="Умеренная засуха (SPI = −1)")
        ax1.axhline(-1.5, color="red",    ls="--", lw=1.2, label="Сильная засуха (SPI = −1.5)")
        ax1.axhline(0, color="black", lw=0.5)
        ax1.set_ylabel("SPI-6  апр–июл", fontsize=10)
        ax1.set_ylim(-3.2, 3.2)
        ax1.legend(fontsize=9, loc="upper right")
        ax1.set_title("Франция: SPI-6 и аномалия урожайности пшеницы (2000–2022)", fontsize=12)
        ax1.grid(axis="y", alpha=0.3)

        c_yld = ["firebrick" if v < 0 else "steelblue" for v in yld_v]
        ax2.bar(yrs, yld_v, color=c_yld, alpha=0.85, width=0.8)
        ax2.axhline(0, color="black", lw=0.5)
        ax2.set_ylabel("Аномалия урожайности (т/га)", fontsize=10)
        ax2.set_xlabel("Год", fontsize=10)
        ax2.grid(axis="y", alpha=0.3)
        ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))

        plt.tight_layout()
        for ext in ("pdf", "png"):
            plt.savefig(f"fig4_timeseries_france.{ext}", bbox_inches="tight")
        plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sub = results_df.copy()
    sub["label"] = sub["Country"] + " / " + sub["Crop"]
    colors_bar = ["steelblue" if sig else "lightsteelblue" for sig in sub["sig"]]
    ax.barh(sub["label"], sub["slope"], color=colors_bar, edgecolor="white")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Наклон регрессии (т/га на единицу SPI-6)", fontsize=10)
    ax.set_title(
        "Чувствительность урожайности к SPI-6\n(синий = p < 0.05, серый = незначимо)",
        fontsize=11,
    )
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(f"fig5_slopes.{ext}", bbox_inches="tight")
    plt.close()


def main():
    print("=" * 55)
    print("  EcoLossAgri KT3")
    print("=" * 55)

    spi_data = {}
    for country, (lat, lon) in COUNTRIES.items():
        print(f"  {country}...", end=" ", flush=True)
        time.sleep(2)
        daily   = fetch_precipitation(lat, lon, PRECIP_FROM, YEAR_END)
        monthly = daily_to_monthly(daily)
        spi_df  = compute_spi(monthly, scale=SPI_SCALE)
        spi_data[country] = {
            "wheat": season_spi(spi_df, WHEAT_MONTHS, YEAR_START, YEAR_END),
            "maize": season_spi(spi_df, MAIZE_MONTHS, YEAR_START, YEAR_END),
        }
        print("OK")

    yield_df = load_faostat(FAOSTAT_FILE, list(COUNTRIES.keys()), YEAR_START, YEAR_END)
    print(f"  Записей: {len(yield_df)}")

    results_df, detailed = run_analysis(yield_df, spi_data)
    results_df.to_csv("results.csv", index=False)
    print(results_df.to_string(index=False))

    make_plots(results_df, detailed)
    print("\nГотово.")


if __name__ == "__main__":
    main()
