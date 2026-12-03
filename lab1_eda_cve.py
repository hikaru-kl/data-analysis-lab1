# -*- coding: utf-8 -*-
"""
Лабораторная работа №1. Разведочный анализ данных (EDA) набора CVE.

Запуск:
    python lab1_eda_cve.py
    python lab1_eda_cve.py --input cve_dataset.csv
    python lab1_eda_cve.py --no-show

По умолчанию ожидает файл cve_dataset.csv рядом со скриптом.
Графики и таблицы сохраняются в папку results/.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
except ImportError as exc:
    print(
        "\nНе найдена одна из необходимых библиотек.\n"
        "Откройте терминал в папке со скриптом и выполните:\n"
        "    python -m pip install -r requirements.txt\n"
        f"\nПодробности: {exc}\n"
    )
    sys.exit(1)


# Признаки, которые используются в основных графиках.
NUMERIC_CANDIDATES = [
    "n_affected_entries",
    "n_version_ranges",
    "n_cwe",
    "cvss_score",
    "n_references",
    "desc_length",
    "title_len",
    "year",
    "days_reserved_to_published",
]

CATEGORICAL_CANDIDATES = [
    "tech_stack",
    "attack_vector",
    "severity",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
]

TOP_STACKS_ORDER = [
    "WordPress/CMS plugin",
    "PHP",
    "Linux kernel",
    "Windows/Microsoft",
    "Network device/IoT",
    "Web browser",
    "JavaScript/Node.js",
    "Java ecosystem",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Разведочный анализ CVE: таблицы, статистика и 10 групп графиков."
    )
    parser.add_argument(
        "--input",
        default="cve_dataset.csv",
        help="Путь к CSV-файлу (по умолчанию: cve_dataset.csv рядом со скриптом).",
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Папка для результатов (по умолчанию: results).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Не открывать окна с графиками, только сохранить PNG-файлы.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=6000,
        help="Размер выборки точек для некоторых графиков (по умолчанию: 6000).",
    )
    return parser.parse_args()


def setup_plot_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
    })


def save_figure(fig, path: Path, show: bool):
    fig.tight_layout()
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    print(f"График сохранён: {path}")


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл данных: {path}\n\n"
            "Нужен файл cve_dataset.csv. В примере из GitHub он не включён в репозиторий:\n"
            "его создают из архива CVE List V5 и CSV-файла CISA KEV.\n"
            "Пошаговая инструкция находится в README_как_запустить.txt."
        )

    # utf-8-sig корректно читает CSV как с BOM, так и без него.
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")

    for col in ("date_published", "date_reserved"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")

    # Некоторые числовые поля могут быть прочитаны как object из-за пустых строк.
    for col in NUMERIC_CANDIDATES + [
        "n_affected_entries", "n_version_ranges", "n_cwe",
        "n_references", "desc_length", "title_len", "in_kev",
        "has_patch_ref", "has_exploit_ref", "has_vendor_advisory",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "year" not in df.columns and "date_published" in df.columns:
        df["year"] = df["date_published"].dt.year

    if (
        "days_reserved_to_published" not in df.columns
        and {"date_published", "date_reserved"}.issubset(df.columns)
    ):
        df["days_reserved_to_published"] = (
            df["date_published"] - df["date_reserved"]
        ).dt.days

    return df


def print_and_save_profile(df: pd.DataFrame, output_dir: Path):
    print("\n" + "=" * 76)
    print("1. ОБЩАЯ ХАРАКТЕРИСТИКА НАБОРА ДАННЫХ")
    print("=" * 76)
    print(f"Количество строк:   {df.shape[0]:,}".replace(",", " "))
    print(f"Количество столбцов: {df.shape[1]}")

    profile = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing_pct": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    profile.to_csv(output_dir / "01_dataset_profile.csv", index=False, encoding="utf-8-sig")

    row_duplicates = int(df.duplicated().sum())
    id_duplicates = int(df["cve_id"].duplicated().sum()) if "cve_id" in df.columns else None
    print(f"Полностью повторяющихся строк: {row_duplicates:,}".replace(",", " "))
    if id_duplicates is not None:
        print(f"Повторяющихся CVE ID:         {id_duplicates:,}".replace(",", " "))

    print("\nТипы данных:")
    print(profile[["column", "dtype", "unique_values"]].to_string(index=False))

    print("\nПропуски (сначала признаки с наибольшим количеством пропусков):")
    missing = profile[["column", "missing", "missing_pct"]].sort_values(
        "missing_pct", ascending=False
    )
    print(missing[missing["missing"] > 0].head(25).to_string(index=False))
    missing.to_csv(output_dir / "02_missing_values.csv", index=False, encoding="utf-8-sig")

    cat_cols = [
        c for c in df.select_dtypes(include=["object", "category"]).columns
        if c != "cve_id"
    ]
    cat_rows = []
    for c in cat_cols:
        vc = df[c].value_counts(dropna=False)
        cat_rows.append({
            "column": c,
            "unique_values": int(df[c].nunique(dropna=True)),
            "most_common_value": str(vc.index[0]) if len(vc) else "",
            "most_common_count": int(vc.iloc[0]) if len(vc) else 0,
            "missing_count": int(df[c].isna().sum()),
        })
    cat_summary = pd.DataFrame(cat_rows)
    cat_summary.to_csv(output_dir / "03_categorical_summary.csv", index=False, encoding="utf-8-sig")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        df[numeric_cols].describe().T.to_csv(
            output_dir / "04_numeric_summary.csv", encoding="utf-8-sig"
        )

    print(f"\nНайдено категориальных столбцов: {len(cat_cols)}")
    if len(cat_summary):
        print(cat_summary.to_string(index=False))
    print("\nТаблицы диагностики сохранены в папке results.")


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Коэффициент V Крамера для двух категориальных переменных."""
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(data) == 0:
        return np.nan

    table = pd.crosstab(data["x"], data["y"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n <= 1:
        return np.nan

    phi2 = chi2 / n
    r, k = table.shape
    # Поправка на смещение для более устойчивой оценки.
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return np.nan
    return float(np.sqrt(phi2_corr / denom))


def plot_missing(df, output_dir, show):
    print("\n2. ГРАФИК 01 — ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ")
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.32 * len(miss) + 1)))
    if miss.empty:
        ax.text(0.5, 0.5, "Пропусков в данных нет", ha="center", va="center")
        ax.set_axis_off()
    else:
        sns.barplot(x=miss.values, y=miss.index, color="#c0504d", ax=ax)
        for i, value in enumerate(miss.values):
            ax.text(value + 0.4, i, f"{value:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("% пропусков")
        ax.set_ylabel("")
        ax.set_title("Доля пропусков по признакам")
        ax.set_xlim(0, max(5, miss.max() * 1.15))
    save_figure(fig, output_dir / "01_missing.png", show)


def plot_correlations(df, output_dir, show):
    print("\n3. ГРАФИК 02 — КОРРЕЛЯЦИОННЫЕ МАТРИЦЫ")
    cols = [
        c for c in NUMERIC_CANDIDATES
        if c in df.columns and df[c].notna().sum() > 2 and df[c].nunique(dropna=True) > 1
    ]
    if len(cols) < 2:
        print("Недостаточно числовых признаков для корреляционной матрицы.")
        return

    pearson = df[cols].corr(method="pearson")
    spearman = df[cols].corr(method="spearman")
    pearson.to_csv(output_dir / "05_corr_pearson.csv", encoding="utf-8-sig")
    spearman.to_csv(output_dir / "06_corr_spearman.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, matrix, title in zip(
        axes, [pearson, spearman], ["Корреляционная матрица (Пирсон)", "Корреляционная матрица (Спирмен)"]
    ):
        mask = np.triu(np.ones_like(matrix, dtype=bool), 1)
        sns.heatmap(
            matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, square=True,
            cbar_kws={"shrink": 0.7}, annot_kws={"size": 8}, ax=ax
        )
        ax.set_title(title)
    save_figure(fig, output_dir / "02_corr_matrix.png", show)

    pairs = (
        spearman.where(np.triu(np.ones(spearman.shape), k=1).astype(bool))
        .stack()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    print("Самые сильные связи по модулю (Спирмен):")
    print(pairs.head(10).to_string() if len(pairs) else "Недостаточно пар.")


def plot_cramers_v(df, output_dir, show):
    print("\n4. ГРАФИК 03 — СВЯЗЬ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ (V КРАМЕРА)")
    cols = [
        c for c in CATEGORICAL_CANDIDATES
        if c in df.columns and df[c].nunique(dropna=True) >= 2
    ]
    if len(cols) < 2:
        print("Недостаточно категориальных признаков для V Крамера.")
        return

    matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        for c2 in cols:
            matrix.loc[c1, c2] = 1.0 if c1 == c2 else cramers_v(df[c1], df[c2])
    matrix.to_csv(output_dir / "07_cramers_v.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix.astype(float), annot=True, fmt=".2f", cmap="YlOrRd",
        vmin=0, vmax=1, square=True, ax=ax
    )
    ax.set_title("Связь категориальных признаков (V Крамера)")
    save_figure(fig, output_dir / "03_cramers_v.png", show)


def plot_histograms_and_outliers(df, output_dir, show):
    print("\n5. ГРАФИК 04 — ГИСТОГРАММЫ И 04b — ВЫБРОСЫ")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    skew_values = {}

    if "cvss_score" in df.columns:
        s = df["cvss_score"].dropna()
        if len(s):
            sns.histplot(s, binwidth=0.5, binrange=(0, 10), kde=True, color="#4f81bd", ax=axes[0])
            axes[0].set_title("Распределение CVSS")
            axes[0].set_xlabel("CVSS score")
            skew_values["cvss_score"] = s.skew()

    if "n_references" in df.columns:
        s = df["n_references"].dropna()
        if len(s):
            sns.histplot(s.clip(upper=20), bins=30, color="#9bbb59", ax=axes[1])
            axes[1].set_title("Число ссылок на CVE (значения >20 объединены)")
            axes[1].set_xlabel("n_references")
            skew_values["n_references"] = s.skew()

    if "days_reserved_to_published" in df.columns:
        s = df["days_reserved_to_published"].dropna()
        if len(s):
            sns.histplot(s.clip(upper=730), bins=60, color="#f79646", ax=axes[2])
            axes[2].set_title("Срок от резервирования до публикации (>730 объединены)")
            axes[2].set_xlabel("дней")
            skew_values["days_reserved_to_published"] = s.skew()

    for ax in axes:
        if not ax.has_data():
            ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
    save_figure(fig, output_dir / "04_histograms.png", show)

    if skew_values:
        print("Асимметрия распределений (skew):")
        for name, value in skew_values.items():
            print(f"  {name}: {value:.2f}")

    box_cols = [
        c for c in [
            "cvss_score", "n_references", "desc_length",
            "days_reserved_to_published", "n_version_ranges",
        ]
        if c in df.columns and df[c].notna().sum() > 0
    ]
    if box_cols:
        fig, axes = plt.subplots(len(box_cols), 1, figsize=(12, 2.4 * len(box_cols)))
        if len(box_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, box_cols):
            sns.boxplot(x=df[col], color="#5b9bd5", fliersize=1, ax=ax)
            ax.set_title(col)
            ax.set_xlabel("")
        fig.suptitle("Выбросы по числовым признакам", y=1.01, fontweight="bold")
        save_figure(fig, output_dir / "04b_outliers.png", show)

        # Таблица с границами IQR — помогает объяснить boxplot на защите.
        outlier_rows = []
        for col in box_cols:
            s = df[col].dropna()
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((s < low) | (s > high)).sum())
            outlier_rows.append({
                "feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                "lower_bound": low, "upper_bound": high,
                "potential_outliers": count,
                "potential_outliers_pct": round(count / len(s) * 100, 3) if len(s) else 0,
            })
        pd.DataFrame(outlier_rows).to_csv(
            output_dir / "08_iqr_outliers.csv", index=False, encoding="utf-8-sig"
        )


def plot_boxplots(df, output_dir, show):
    print("\n6. ГРАФИК 05 — BOXPLOT: CVSS ПО СТЕКАМ И ВЕКТОРАМ АТАКИ")
    if "cvss_score" not in df.columns:
        print("Нет столбца cvss_score.")
        return

    valid = df.dropna(subset=["cvss_score"]).copy()
    if valid.empty:
        print("Нет непустых оценок CVSS.")
        return

    if "tech_stack" in valid.columns:
        available_order = [x for x in TOP_STACKS_ORDER if x in valid["tech_stack"].dropna().unique()]
        if not available_order:
            available_order = valid["tech_stack"].value_counts().head(8).index.tolist()
    else:
        available_order = []

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    if available_order:
        stack_data = valid[valid["tech_stack"].isin(available_order)]
        sns.boxplot(
            data=stack_data, x="cvss_score", y="tech_stack",
            order=available_order, fliersize=1, ax=axes[0]
        )
        axes[0].set_title("CVSS Base Score по технологическим стекам")
        axes[0].set_xlabel("CVSS score")
        axes[0].set_ylabel("")
    else:
        axes[0].text(0.5, 0.5, "Нет tech_stack", ha="center", va="center")
        axes[0].set_axis_off()

    if "attack_vector" in valid.columns:
        av_order = ["NETWORK", "ADJACENT", "LOCAL", "PHYSICAL"]
        av_order = [x for x in av_order if x in valid["attack_vector"].dropna().unique()]
        sns.boxplot(
            data=valid.dropna(subset=["attack_vector"]),
            x="attack_vector", y="cvss_score",
            order=av_order or None, fliersize=1, ax=axes[1]
        )
        axes[1].set_title("CVSS по вектору атаки")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("CVSS score")
    else:
        axes[1].text(0.5, 0.5, "Нет attack_vector", ha="center", va="center")
        axes[1].set_axis_off()

    save_figure(fig, output_dir / "05_boxplots.png", show)

    if "tech_stack" in valid.columns:
        summary = (
            valid.groupby("tech_stack")["cvss_score"]
            .agg(["count", "mean", "median", "std"])
            .sort_values("median", ascending=False)
        )
        summary.to_csv(output_dir / "09_cvss_by_stack.csv", encoding="utf-8-sig")
        print("Медианный CVSS по технологическим стекам:")
        print(summary.head(15).round(2).to_string())


def plot_scatter(df, output_dir, show, sample_size):
    print("\n7. ГРАФИК 06 — ДИАГРАММЫ РАССЕЯНИЯ")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    # Числовой признак × числовой признак: длина описания и число ссылок.
    if {"desc_length", "n_references"}.issubset(df.columns):
        d = df[df["n_references"] > 0].dropna(subset=["desc_length", "n_references"])
        if len(d):
            hb = axes[0].hexbin(
                d["desc_length"].clip(upper=3000),
                d["n_references"].clip(upper=30),
                gridsize=45, bins="log", cmap="magma", mincnt=1
            )
            fig.colorbar(hb, ax=axes[0], label="log(количество записей)")
        axes[0].set_xlabel("Длина описания (до 3000)")
        axes[0].set_ylabel("Количество ссылок (до 30)")
        axes[0].set_title("Длина описания и число ссылок")
    else:
        axes[0].text(0.5, 0.5, "Нет нужных столбцов", ha="center", va="center")

    # Срок публикации × CVSS.
    if {"days_reserved_to_published", "cvss_score"}.issubset(df.columns):
        d = df.dropna(subset=["days_reserved_to_published", "cvss_score"])
        if len(d) > sample_size:
            d = d.sample(sample_size, random_state=2)
        axes[1].scatter(
            d["days_reserved_to_published"], d["cvss_score"],
            s=8, alpha=0.18
        )
        axes[1].set_xlabel("Дней от резервирования до публикации")
        axes[1].set_ylabel("CVSS score")
        axes[1].set_title(f"Срок публикации vs CVSS (выборка {len(d)})")
    else:
        axes[1].text(0.5, 0.5, "Нет нужных столбцов", ha="center", va="center")

    # Год публикации × CVSS с небольшим горизонтальным jitter.
    if {"year", "cvss_score"}.issubset(df.columns):
        d = df.dropna(subset=["year", "cvss_score"])
        if len(d) > sample_size:
            d = d.sample(sample_size, random_state=3)
        rng = np.random.default_rng(42)
        x = d["year"].to_numpy(dtype=float) + rng.uniform(-0.3, 0.3, len(d))
        axes[2].scatter(x, d["cvss_score"], s=8, alpha=0.18)
        axes[2].set_xlabel("Год публикации")
        axes[2].set_ylabel("CVSS score")
        axes[2].set_title(f"CVSS по годам (выборка {len(d)})")
    else:
        axes[2].text(0.5, 0.5, "Нет нужных столбцов", ha="center", va="center")

    save_figure(fig, output_dir / "06_scatter.png", show)


def plot_categorical_comparison(df, output_dir, show):
    print("\n8. ГРАФИК 07 — КАТЕГОРИАЛЬНЫЙ × КАТЕГОРИАЛЬНЫЙ")
    if "tech_stack" not in df.columns:
        print("Нет столбца tech_stack.")
        return

    work = df.copy()
    top_stacks = work["tech_stack"].value_counts().head(10).index.tolist()
    work = work[work["tech_stack"].isin(top_stacks)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    if "attack_vector" in work.columns:
        ct = pd.crosstab(
            work["tech_stack"],
            work["attack_vector"].fillna("NA"),
            normalize="index"
        ).mul(100)
        ct.to_csv(output_dir / "10_stack_attack_vector_pct.csv", encoding="utf-8-sig")
        if "NETWORK" in ct.columns:
            ct = ct.sort_values("NETWORK")
        sns.heatmap(
            ct, annot=True, fmt=".0f", cmap="Blues",
            cbar_kws={"label": "% внутри стека"}, ax=axes[0]
        )
        axes[0].set_title("Вектор атаки внутри стека, %")
        axes[0].set_ylabel("")
        axes[0].set_xlabel("")
    else:
        axes[0].text(0.5, 0.5, "Нет attack_vector", ha="center", va="center")
        axes[0].set_axis_off()

    if "severity" in work.columns:
        sev_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        ct2 = pd.crosstab(work["tech_stack"], work["severity"], normalize="index").mul(100)
        present = [c for c in sev_order if c in ct2.columns]
        if present:
            ct2 = ct2[present]
        ct2.to_csv(output_dir / "11_stack_severity_pct.csv", encoding="utf-8-sig")
        ct2.plot(
            kind="barh", stacked=True, ax=axes[1],
            width=0.8
        )
        axes[1].set_title("Распределение критичности внутри стека, %")
        axes[1].set_ylabel("")
        axes[1].set_xlabel("%")
        axes[1].legend(title="Severity", loc="lower right", fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "Нет severity", ha="center", va="center")
        axes[1].set_axis_off()

    save_figure(fig, output_dir / "07_cat_cat.png", show)

    if {"tech_stack", "attack_vector"}.issubset(df.columns):
        table = pd.crosstab(df["tech_stack"], df["attack_vector"]).dropna(how="all")
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p, dof, _ = stats.chi2_contingency(table)
            v = cramers_v(df["tech_stack"], df["attack_vector"])
            print(f"χ² Пирсона: {chi2:.1f}; p-value: {p:.3g}; V Крамера: {v:.3f}")


def plot_time_series(df, output_dir, show):
    print("\n9. ГРАФИК 08 — ВРЕМЕННАЯ ДИНАМИКА")
    if "year" not in df.columns:
        print("Нет столбца year.")
        return

    work = df.dropna(subset=["year"]).copy()
    work["year"] = work["year"].astype(int)
    work = work[work["year"] >= 2010]

    if work.empty:
        print("Нет записей с годом публикации начиная с 2010.")
        return

    top_stacks = work["tech_stack"].value_counts().head(8).index.tolist() if "tech_stack" in work.columns else []
    if top_stacks:
        stack_counts = (
            work[work["tech_stack"].isin(top_stacks)]
            .groupby(["year", "tech_stack"]).size()
            .unstack(fill_value=0)
        )
    else:
        stack_counts = pd.DataFrame(index=sorted(work["year"].unique()))

    yearly_total = work.groupby("year").size()
    yearly_mean = work.groupby("year")["cvss_score"].mean() if "cvss_score" in work.columns else None

    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    if not stack_counts.empty:
        stack_counts.plot(ax=axes[0], linewidth=1.5)
        axes[0].set_title("Количество CVE по технологическим стекам")
        axes[0].set_xlabel("Год")
        axes[0].set_ylabel("Количество CVE")
        axes[0].legend(fontsize=7, loc="upper left")
    else:
        axes[0].text(0.5, 0.5, "Нет tech_stack", ha="center", va="center")

    axes[1].bar(yearly_total.index, yearly_total.values, alpha=0.65, label="Количество CVE")
    axes[1].set_title("Общее число CVE и средний CVSS по годам")
    axes[1].set_xlabel("Год")
    axes[1].set_ylabel("Количество CVE")
    if yearly_mean is not None:
        ax2 = axes[1].twinx()
        ax2.plot(yearly_mean.index, yearly_mean.values, color="red", marker="o", linewidth=1.5)
        ax2.set_ylabel("Средний CVSS", color="red")
        ax2.set_ylim(0, 10)

    save_figure(fig, output_dir / "08_time.png", show)

    yearly = pd.DataFrame({"cve_count": yearly_total})
    if yearly_mean is not None:
        yearly["mean_cvss"] = yearly_mean
    yearly.to_csv(output_dir / "12_yearly_summary.csv", encoding="utf-8-sig")


def plot_aggregates(df, output_dir, show):
    print("\n10. ГРАФИК 09 — АГРЕГИРОВАНИЕ")
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    if "vendor" in df.columns:
        top_vendors = df["vendor"].fillna("Не указан").value_counts().head(15).sort_values()
        top_vendors.plot(kind="barh", ax=axes[0])
        axes[0].set_title("Топ-15 вендоров по числу CVE")
        axes[0].set_xlabel("Количество CVE")
        top_vendors.to_csv(output_dir / "13_top_vendors.csv", encoding="utf-8-sig")
    else:
        axes[0].text(0.5, 0.5, "Нет vendor", ha="center", va="center")
        axes[0].set_axis_off()

    if "cwe_id" in df.columns:
        top_cwe = df["cwe_id"].dropna().astype(str).value_counts().head(15).sort_values()
        top_cwe.plot(kind="barh", ax=axes[1])
        axes[1].set_title("Топ-15 типов ошибок CWE")
        axes[1].set_xlabel("Количество CVE")
        top_cwe.to_csv(output_dir / "14_top_cwe.csv", encoding="utf-8-sig")
    else:
        axes[1].text(0.5, 0.5, "Нет cwe_id", ha="center", va="center")
        axes[1].set_axis_off()

    if {"tech_stack", "in_kev"}.issubset(df.columns):
        kev = df.groupby("tech_stack")["in_kev"].agg(["sum", "count"])
        kev["kev_pct"] = kev["sum"] / kev["count"] * 100
        kev = kev.sort_values("kev_pct").tail(15)
        kev["kev_pct"].plot(kind="barh", ax=axes[2])
        axes[2].set_title("Доля уязвимостей в CISA KEV")
        axes[2].set_xlabel("% внутри стека")
        kev.to_csv(output_dir / "15_kev_by_stack.csv", encoding="utf-8-sig")
    else:
        axes[2].text(0.5, 0.5, "Нет tech_stack или in_kev", ha="center", va="center")
        axes[2].set_axis_off()

    save_figure(fig, output_dir / "09_aggregates.png", show)


def plot_cwe_profile(df, output_dir, show):
    print("\n11. ГРАФИК 10 — ПРОФИЛЬ CWE ПО ТЕХНОЛОГИЧЕСКИМ СТЕКАМ")
    if not {"tech_stack", "cwe_id"}.issubset(df.columns):
        print("Нет столбцов tech_stack и/или cwe_id.")
        return

    valid = df.dropna(subset=["tech_stack", "cwe_id"]).copy()
    if valid.empty:
        print("Нет записей с указанным CWE.")
        return

    stacks = valid["tech_stack"].value_counts().head(8).index
    valid = valid[valid["tech_stack"].isin(stacks)]
    top_cwe = valid["cwe_id"].astype(str).value_counts().head(8).index

    table = pd.crosstab(valid["tech_stack"], valid["cwe_id"].astype(str), normalize="index").mul(100)
    table = table.reindex(columns=top_cwe, fill_value=0)
    table.to_csv(output_dir / "16_cwe_profile.csv", encoding="utf-8-sig")

    # Для читаемости подписываем столбцы короткими названиями CWE-ID.
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        table, annot=True, fmt=".1f", cmap="Reds",
        cbar_kws={"label": "% среди CVE стека с указанным CWE"}, ax=ax
    )
    ax.set_title("Профиль типов уязвимостей по стекам (топ-8 CWE)")
    ax.set_ylabel("")
    ax.set_xlabel("CWE ID")
    save_figure(fig, output_dir / "10_cwe_profile.png", show)


def write_text_summary(df, output_dir):
    lines = [
        "ОТЧЁТ ПО РАЗВЕДОЧНОМУ АНАЛИЗУ CVE",
        "=" * 48,
        f"Строк: {len(df):,}".replace(",", " "),
        f"Столбцов: {df.shape[1]}",
        f"Полных дубликатов строк: {int(df.duplicated().sum()):,}".replace(",", " "),
    ]

    if "cve_id" in df.columns:
        lines.append(f"Дубликатов CVE ID: {int(df['cve_id'].duplicated().sum()):,}".replace(",", " "))

    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    nonzero = missing[missing > 0]
    lines.append("")
    lines.append("Признаки с наибольшей долей пропусков:")
    if len(nonzero):
        for name, pct in nonzero.head(10).items():
            lines.append(f"  - {name}: {pct:.1f}%")
    else:
        lines.append("  Пропусков нет.")

    if "tech_stack" in df.columns:
        lines.append("")
        lines.append("Наиболее частые технологические стеки:")
        for name, count in df["tech_stack"].value_counts().head(8).items():
            lines.append(f"  - {name}: {count:,}".replace(",", " "))

    if "cvss_score" in df.columns:
        cvss = pd.to_numeric(df["cvss_score"], errors="coerce").dropna()
        if len(cvss):
            lines.append("")
            lines.append(
                f"CVSS: среднее={cvss.mean():.2f}; медиана={cvss.median():.2f}; "
                f"стандартное отклонение={cvss.std():.2f}."
            )

    lines.extend([
        "",
        "ВАЖНЫЕ ОГРАНИЧЕНИЯ ИНТЕРПРЕТАЦИИ",
        "- tech_stack в исходном примере назначен эвристически по ключевым словам.",
        "- Корреляция и ассоциация не доказывают причинно-следственную связь.",
        "- Сравнения CVSS используют только записи, у которых оценка CVSS опубликована.",
        "- Попадание в CISA KEV означает подтверждённую эксплуатацию, но не измеряет все атаки.",
        "- Год выгрузки может быть неполным; последний год нельзя напрямую сравнивать с полными годами.",
    ])

    (output_dir / "Итоговая_сводка.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_plot_style()
    print("=" * 76)
    print("ЛАБОРАТОРНАЯ РАБОТА №1 — РАЗВЕДОЧНЫЙ АНАЛИЗ CVE")
    print("=" * 76)
    print(f"Входной файл: {input_path}")
    print(f"Папка результатов: {output_dir}")

    try:
        df = load_dataset(input_path)
    except Exception as exc:
        print(f"\nОШИБКА: {exc}\n")
        sys.exit(1)

    if df.empty:
        print("Файл прочитан, но в нём нет строк.")
        sys.exit(1)

    print_and_save_profile(df, output_dir)
    plot_missing(df, output_dir, not args.no_show)
    plot_correlations(df, output_dir, not args.no_show)
    plot_cramers_v(df, output_dir, not args.no_show)
    plot_histograms_and_outliers(df, output_dir, not args.no_show)
    plot_boxplots(df, output_dir, not args.no_show)
    plot_scatter(df, output_dir, not args.no_show, max(500, args.sample_size))
    plot_categorical_comparison(df, output_dir, not args.no_show)
    plot_time_series(df, output_dir, not args.no_show)
    plot_aggregates(df, output_dir, not args.no_show)
    plot_cwe_profile(df, output_dir, not args.no_show)
    write_text_summary(df, output_dir)

    print("\n" + "=" * 76)
    print("ГОТОВО!")
    print(f"Все результаты сохранены в: {output_dir}")
    print("Откройте PNG-файлы и Итоговая_сводка.txt.")
    print("=" * 76)


if __name__ == "__main__":
    main()
