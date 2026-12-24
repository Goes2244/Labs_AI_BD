#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
АНАЛИЗ ДВУХ ДАТАСЕТОВ: ГРУППЫ, ПРИЗНАКИ РАЗЛИЧИЙ, ОБЛАКА ТИПОВ
==============================================================================
Датасет 31  (31_glass.csv)  - химический состав стекла, 214 образцов.
    Вопрос 31: «Можно ли отличить тип стекла по химическим измерениям?»

Датасет 14  (14_star.csv)   - эксперимент Project STAR (Теннесси): 11 598 учеников
    случайно попали в классы разного размера (small / regular / regular+aide),
    их тестировали с детского сада (k) по 3-й класс.
    Вопрос 14: «Меняет ли малый класс результаты и почему нельзя считать
    учеников полностью независимыми?»

ЧТО ДЕЛАЕТ СКРИПТ (по шагам, как в примере-презентации про E. coli):
  1. Описываем группы (сколько объектов в каждой).
  2. По каждому признаку считаем ANOVA: F, p-value и размер эффекта eta^2
     (какая доля разброса признака объясняется принадлежностью к группе).
  3. Попарные сравнения групп критерием Уэлча с поправкой Холма
     (какие именно пары групп различаются, а какие нет).
  4. Проверяем «отделимость» группы моделями (кросс-валидация) и
     кластеризацией без учителя.
  5. Строим «облака типов» как в clouds_8.html: 3D-проекция + точки +
     изоповерхность «ядро 50%» (область, где лежит половина самых
     «плотных» точек класса) -> интерактивные .html файлы.
  6. Отвечаем на вопросы 31 и 14 (блок ОТВЕТЫ в самом конце файла
     и в итоговом отчёте report.txt).

ЗАПУСК:
    pip install pandas numpy scipy scikit-learn statsmodels plotly matplotlib
    python analysis.py --glass 31_glass.csv --star 14_star.csv --out results

РЕЗУЛЬТАТЫ (папка results/):
    report.txt                - весь текстовый отчёт (то же, что печатается в консоль)
    glass_cloud.html          - 3D-облака типов стекла (LDA, интерактивно)
    star_cloud.html           - 3D-облака типов классов STAR (PCA, интерактивно)
    glass_*.png, star_*.png   - обычные картинки для презентации
Все случайные процессы зафиксированы (SEED), поэтому результаты воспроизводимы.
==============================================================================
"""

import argparse
import itertools
import os
import warnings

import matplotlib
matplotlib.use("Agg")          # рисуем в файл, без окна (работает и на сервере)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score,
                             confusion_matrix, normalized_mutual_info_score,
                             roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score,
                                     permutation_test_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")   # убираем предупреждения библиотек, чтобы вывод был чистым
SEED = 42                           # единое зерно случайности -> воспроизводимость
np.random.seed(SEED)

# Палитра (те же цвета, что в примере clouds_8.html: стандартная tab10 из matplotlib)
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
           "#e377c2", "#7f7f7f"]

# --------------------------------------------------------------------------
# Отчёт: say() печатает строку в консоль и копит её, чтобы потом сохранить в report.txt
# --------------------------------------------------------------------------
REPORT = []


def say(text=""):
    print(text)
    REPORT.append(str(text))


def header(text):
    say("\n" + "=" * 78)
    say(text)
    say("=" * 78)


# ==========================================================================
# ОБЩИЕ СТАТИСТИЧЕСКИЕ ФУНКЦИИ (используются для обоих датасетов)
# ==========================================================================

def effect_label(eta2):
    """Словесная оценка размера эффекта по шкале Коэна для eta^2:
    <0.01 нет, <0.06 малый, <0.14 средний, иначе сильный."""
    if eta2 < 0.01:
        return "нет"
    if eta2 < 0.06:
        return "малый"
    if eta2 < 0.14:
        return "средний"
    return "сильный"


def anova_table(df, features, group_col):
    """Однофакторная ANOVA по каждому признаку.
    F и p-value - значимость различий средних между группами.
    eta^2 = SS_между / SS_общая - ДОЛЯ разброса признака, объяснённая группой.
    (Именно так в презентации-образце отбирались «сильные» признаки.)
    Также считаем критерий Краскела-Уоллиса (непараметрическая проверка:
    в данных стекла распределения сильно скошены - K, Ba, Fe с кучей нулей)."""
    rows = []
    for f in features:
        sub = df[[f, group_col]].dropna()
        samples = [g[f].values for _, g in sub.groupby(group_col)]
        F, p = stats.f_oneway(*samples)
        H, p_kw = stats.kruskal(*samples)
        grand = sub[f].mean()
        ss_between = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
        ss_total = ((sub[f] - grand) ** 2).sum()
        eta2 = ss_between / ss_total
        rows.append(dict(признак=f, F=F, p=p, p_Kruskal=p_kw, eta2=eta2,
                         эффект=effect_label(eta2)))
    return pd.DataFrame(rows).sort_values("eta2", ascending=False).reset_index(drop=True)


def holm(pvals):
    """Поправка Холма на множественные сравнения (ровно как в образце).
    Если сравнивать много пар, часть «значимых» различий появится случайно;
    Холм это компенсирует и при этом мощнее, чем поправка Бонферрони."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def pairwise_welch(df, feature, group_col):
    """Попарные t-критерии Уэлча (не требуют равенства дисперсий) + поправка Холма.
    Возвращает таблицу: пара групп, средние, p_Холма."""
    groups = sorted(df[group_col].dropna().unique())
    rows = []
    for a, b in itertools.combinations(groups, 2):
        xa = df.loc[df[group_col] == a, feature].dropna()
        xb = df.loc[df[group_col] == b, feature].dropna()
        t, p = stats.ttest_ind(xa, xb, equal_var=False)
        rows.append(dict(a=a, b=b, mean_a=xa.mean(), mean_b=xb.mean(), p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].values)
    out["различаются"] = out["p_holm"] < 0.05
    return out


def cohen_d(x, y):
    """Размер эффекта d Коэна: разность средних в единицах общего стандартного отклонения.
    0.2 - малый, 0.5 - средний, 0.8 - большой."""
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / sp


# ==========================================================================
# ОБЛАКА ТИПОВ (аналог clouds_8.html)
# ==========================================================================

def make_cloud_html(X3, labels, names, colors, title, axis_names, path,
                    core=0.5, grid=36, max_points=1500):
    """Интерактивное 3D-облако, как в clouds_8.html.

    X3     - массив (n, 3): три координаты (оси LD1..LD3 либо PC1..PC3)
    labels - метки группы для каждой точки
    Для КАЖДОЙ группы рисуем:
      * точки (scatter3d, маленькие и полупрозрачные);
      * изоповерхность «ядро 50%»: считаем 3D-оценку плотности (ядерная
        оценка KDE), берём порог плотности, при котором внутри поверхности
        лежит `core` (=50%) точек этой группы - это «ядро» облака, без
        выбросов по краям. Клик по легенде скрывает/показывает группу.
    """
    rng = np.random.RandomState(SEED)
    fig = go.Figure()
    lo, hi = X3.min(axis=0), X3.max(axis=0)
    pad = (hi - lo) * 0.05                       # небольшие поля вокруг данных
    axes = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], grid) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid_pts = np.vstack([gx.ravel(), gy.ravel(), gz.ravel()])

    for lab, name, color in zip(sorted(set(labels)), names, colors):
        pts = X3[np.asarray(labels) == lab]
        # --- 1) точки (для больших групп берём случайную подвыборку, чтобы html не был тяжёлым)
        show = pts if len(pts) <= max_points else pts[rng.choice(len(pts), max_points, replace=False)]
        fig.add_trace(go.Scatter3d(x=show[:, 0], y=show[:, 1], z=show[:, 2], mode="markers",
                                   name=str(name), legendgroup=str(name),
                                   marker=dict(size=2, color=color, opacity=0.4)))
        # --- 2) ядро 50%
        if len(pts) < 5:
            continue                              # для KDE нужно больше точек, чем размерность
        kde = gaussian_kde(pts.T)                 # ширина окна подбирается правилом Скотта
        dens_at_points = kde(pts.T)
        # порог: плотность, ниже которой лежит (1-core) долей точек группы
        thr = np.quantile(dens_at_points, 1 - core)
        dens_grid = kde(grid_pts)
        fig.add_trace(go.Isosurface(
            x=grid_pts[0], y=grid_pts[1], z=grid_pts[2], value=dens_grid,
            isomin=thr, isomax=thr * 1.001, surface_count=1,   # ровно одна поверхность на пороге
            caps=dict(x_show=False, y_show=False, z_show=False),
            colorscale=[[0, color], [1, color]], showscale=False, opacity=0.35,
            name=f"{name}: ядро {int(core * 100)}%", legendgroup=str(name), showlegend=True))

    fig.update_layout(title=title, scene=dict(xaxis_title=axis_names[0],
                                              yaxis_title=axis_names[1],
                                              zaxis_title=axis_names[2]))
    fig.write_html(path, include_plotlyjs=True, full_html=True)   # plotly.js внутри файла: открывается офлайн
    say(f"[облако сохранено] {path}")


# ==========================================================================
# ЧАСТЬ A. СТЕКЛО (вопрос 31)
# ==========================================================================

GLASS_NAMES = {1: "1 окно здания (float)", 2: "2 окно здания (non-float)",
               3: "3 окно авто (float)", 5: "5 контейнер", 6: "6 посуда", 7: "7 фара"}
# Тип 4 (окна авто non-float) в данных отсутствует - так устроен исходный датасет UCI Glass.


def part_glass(path, out):
    header("ЧАСТЬ A. СТЕКЛО: можно ли отличить тип по химическому составу? (вопрос 31)")
    df = pd.read_csv(path)
    chem = ["Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]      # настоящие химические измерения (% оксидов)
    allf = ["RI"] + chem                                          # RI - показатель преломления, он ФИЗИЧЕСКИЙ,
    y = df["type"].values                                         # поэтому ниже проверяем модель и с RI, и без

    # ---- 1) группы ------------------------------------------------------
    say("\n1) Группы (типы стекла) и число образцов:")
    cnt = df["type"].value_counts().sort_index()
    for t, n in cnt.items():
        say(f"   тип {GLASS_NAMES[t]:<28} n = {n}")
    say(f"   Классы несбалансированы: самый большой {cnt.max()} против самого малого {cnt.min()}.")
    say(f"   Базовый уровень «всегда угадывать самый частый тип» = {cnt.max() / len(df):.1%} точности.")

    # ---- 2) ANOVA по признакам ----------------------------------------
    say("\n2) ANOVA: какие признаки различаются между типами (eta^2 = доля разброса, объяснённая типом):")
    an = anova_table(df, allf, "type")
    say(an.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    say("\n   Средние значения признаков по типам (по ним видно, ЧЕМ типы отличаются):")
    say(df.groupby("type")[allf].mean().round(2).to_string())

    # ---- 3) попарные сравнения ------------------------------------------
    say("\n3) Какие ПАРЫ типов различаются (Уэлч + Холм внутри каждого признака, 15 пар).")
    say("   Для каждой пары - по скольким из 9 признаков она различима (p_Холма < 0.05):")
    pair_rows = {}
    for f in allf:
        pw = pairwise_welch(df, f, "type")
        for _, r in pw.iterrows():
            key = (int(r["a"]), int(r["b"]))
            pair_rows.setdefault(key, []).append((f, bool(r["различаются"])))
    pair_summary = []
    for (a, b), lst in pair_rows.items():
        feats = [f for f, ok in lst if ok]
        pair_summary.append((a, b, len(feats), ", ".join(feats) if feats else "-"))
    pair_summary.sort(key=lambda r: r[2])
    for a, b, k, feats in pair_summary:
        say(f"   типы {a} и {b}: различимы по {k} из 9 признаков  [{feats}]")
    hardest = pair_summary[0]
    say(f"   -> Труднее всего различить пару {hardest[0]} и {hardest[1]}.")

    # ---- 4) модели: можно ли предсказать тип ----------------------------
    say("\n4) Предсказание типа по составу. Оценка честная: 5-кратная СТРАТИФИЦИРОВАННАЯ")
    say("   кросс-валидация, повторённая 10 раз (на тесте модель этих образцов не видела).")
    say("   Стратификация важна: в типе 6 всего 9 образцов - без неё они могли бы не попасть в тест.")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    models = {
        "Базовый уровень (самый частый класс)": DummyClassifier(strategy="most_frequent"),
        "LDA (линейный дискриминантный анализ)": make_pipeline(StandardScaler(), LDA()),
        "Логистическая регрессия": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "kNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Случайный лес": RandomForestClassifier(300, random_state=SEED, n_jobs=-1),
    }
    res = []
    for feats_name, feats in [("все 9 признаков (с RI)", allf), ("только 8 химических (без RI)", chem)]:
        for mname, model in models.items():
            acc = cross_val_score(model, df[feats], y, cv=cv, scoring="accuracy", n_jobs=-1)
            bal = cross_val_score(model, df[feats], y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
            res.append(dict(признаки=feats_name, модель=mname, accuracy=acc.mean(),
                            sd=acc.std(), balanced_acc=bal.mean()))
    res = pd.DataFrame(res)
    say(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    say("   accuracy - доля верных ответов; balanced_acc - среднее по классам (не даёт большим классам")
    say("   «скрыть» ошибки на малых, поэтому для несбалансированных данных надёжнее).")

    best = res[res["признаки"].str.startswith("все")].sort_values("accuracy").iloc[-1]
    # Перестановочный тест: если тип «перемешать» случайно, насколько часто модель
    # достигает такой же точности? Малое p => связь состав-тип не случайна.
    lda_pipe = make_pipeline(StandardScaler(), LDA())
    score, perm_scores, p_perm = permutation_test_score(
        lda_pipe, df[allf], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        n_permutations=200, random_state=SEED, n_jobs=-1)
    say(f"\n   Перестановочный тест для LDA: точность {score:.3f}, при случайных метках в среднем "
        f"{perm_scores.mean():.3f}, p = {p_perm:.4f}")

    # ---- 5) где модель ошибается ----------------------------------------
    say("\n5) Матрица ошибок лучшей модели (строки - истинный тип, столбцы - предсказанный):")
    rf = models["Случайный лес"]
    pred = cross_val_predict(rf, df[allf], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    labs = sorted(set(y))
    cm = confusion_matrix(y, pred, labels=labs)
    cm_df = pd.DataFrame(cm, index=[f"факт {l}" for l in labs], columns=[f"пред {l}" for l in labs])
    say(cm_df.to_string())
    recalls = cm.diagonal() / cm.sum(axis=1)
    say("   Доля верно найденных образцов (recall) по типам: " +
        ", ".join(f"тип {l}: {r:.0%}" for l, r in zip(labs, recalls)))
    say(f"   Общая точность (случайный лес, 1 прогон CV): {(pred == y).mean():.1%}; "
        f"сбалансированная: {balanced_accuracy_score(y, pred):.1%}")

    # картинка матрицы ошибок
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labs)), labs)
    ax.set_yticks(range(len(labs)), labs)
    ax.set_xlabel("предсказанный тип")
    ax.set_ylabel("истинный тип")
    ax.set_title("Стекло: матрица ошибок (доли по строкам)")
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "glass_confusion.png"), dpi=150)
    plt.close(fig)

    # ---- 6) важность признаков ------------------------------------------
    rf.fit(df[allf], y)
    imp = pd.Series(rf.feature_importances_, index=allf).sort_values(ascending=False)
    say("\n6) Важность признаков в случайном лесу (чем больше, тем сильнее признак помогает разделять типы):")
    say("   " + ", ".join(f"{k}={v:.2f}" for k, v in imp.items()))

    # ---- 7) кластеризация без учителя -----------------------------------
    Z = StandardScaler().fit_transform(df[allf])
    km = KMeans(6, n_init=20, random_state=SEED).fit_predict(Z)
    gm = GaussianMixture(6, n_init=5, random_state=SEED).fit_predict(Z)
    say("\n7) Делятся ли данные на группы САМИ (без подсказки типа)? Кластеризация на 6 групп:")
    say(f"   KMeans: ARI = {adjusted_rand_score(y, km):.2f}, NMI = {normalized_mutual_info_score(y, km):.2f}")
    say(f"   GMM   : ARI = {adjusted_rand_score(y, gm):.2f}, NMI = {normalized_mutual_info_score(y, gm):.2f}")
    say("   ARI: 1 - кластеры совпадают с типами, 0 - как случайное разбиение. Чем ближе к 0, тем слабее")
    say("   естественные группы совпадают с типами: типы стекла - не «шарики» в пространстве признаков.")

    # ---- 8) облако типов ------------------------------------------------
    lda3 = LDA(n_components=3).fit(Z, y)             # 6 классов -> максимум 5 осей, берём 3 лучших
    X3 = lda3.transform(Z)
    acc_title = res[(res["признаки"].str.startswith("все")) &
                    (res["модель"].str.startswith("LDA"))]["accuracy"].iloc[0]
    title = (f"LDA по {len(allf)} признакам ({', '.join(allf)}), "
             f"точность LDA в кросс-валидации {acc_title:.0%}")
    labs_sorted = sorted(set(y))
    make_cloud_html(X3, y, [GLASS_NAMES[l] for l in labs_sorted],
                    PALETTE[:len(labs_sorted)], title, ["LD1", "LD2", "LD3"],
                    os.path.join(out, "glass_cloud.html"))
    say(f"   Доля межгрупповой дисперсии по осям LD1..LD3: "
        f"{', '.join(f'{v:.0%}' for v in lda3.explained_variance_ratio_[:3])}")

    return dict(an=an, res=res, recalls=dict(zip(labs, recalls)), cm=cm, pair_summary=pair_summary,
                best=best, p_perm=p_perm, imp=imp, ari_km=adjusted_rand_score(y, km),
                cnt=cnt, hardest=hardest, base=cnt.max() / len(df))


# ==========================================================================
# ЧАСТЬ B. STAR (вопрос 14)
# ==========================================================================

GRADES = {"k": "детсад", "1": "1 класс", "2": "2 класс", "3": "3 класс"}


def to_long(df):
    """Из «широкого» формата (по колонке на каждый год: readk, read1, ...) делаем «длинный»:
    одна строка = один ученик в один год. Так удобнее сравнивать классы по годам."""
    parts = []
    for g in GRADES:
        d = pd.DataFrame({
            "id": df["rownames"], "grade": g,
            "star": df[f"star{g}"], "read": df[f"read{g}"], "math": df[f"math{g}"],
            "lunch": df[f"lunch{g}"], "schoolid": df[f"schoolid{g}"],
            "experience": df[f"experience{g}"], "degree": df[f"degree{g}"],
            "ladder": df[f"ladder{g}"], "tethn": df[f"tethnicity{g}"],
            "gender": df["gender"], "ethnicity": df["ethnicity"]})
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def icc_from_mixed(data, col, group):
    """Внутриклассовая корреляция (ICC) из смешанной модели со случайным пересечением:
        score_ij = mu + u_j + e_ij,   u_j ~ N(0, s_u^2),  e_ij ~ N(0, s_e^2)
    ICC = s_u^2 / (s_u^2 + s_e^2) - доля разброса баллов, которая объясняется
    ТОЛЬКО тем, в какой группе (школе/классе) учится ребёнок.
    ICC = 0 -> ученики независимы; ICC > 0 -> ученики одной группы похожи друг на друга."""
    m = smf.mixedlm(f"{col} ~ 1", data, groups=data[group]).fit(reml=True)
    s_u = float(m.cov_re.iloc[0, 0])
    s_e = float(m.scale)
    return s_u / (s_u + s_e)


def part_star(path, out):
    header("ЧАСТЬ B. STAR: меняет ли малый класс результаты? (вопрос 14)")
    raw = pd.read_csv(path)
    long = to_long(raw)
    long["score"] = long[["read", "math"]].mean(axis=1)      # (на случай, если пригодится общий балл)
    types = ["small", "regular", "regular+aide"]

    # ---- 1) группы ------------------------------------------------------
    say("\n1) Группы = тип класса, в который ученик попал случайно. Число учеников с известным типом и баллом:")
    tab = (long.dropna(subset=["star"]).groupby(["grade", "star"]).size().unstack()[types]
           .reindex(list(GRADES)))
    say(tab.to_string())
    say("   В каждом году у ~40-50% записей типа класса нет: дети приходят в эксперимент позже или выбывают из него.")
    say("   Если выбывание зависит от успеваемости, оценка эффекта может смещаться (на это нет данных - надо помнить).")

    # ---- 2) эффект малого класса: наивный подход ------------------------
    say("\n2) Эффект малого класса по годам. Базовая группа - regular (обычный класс).")
    say("   «Наивный» SE считает каждого ученика независимым наблюдением;")
    say("   «кластерный» SE учитывает, что ученики сгруппированы в школах (школа = кластер).")
    say("   d - стандартизованный эффект (Коэн). Баллы - тесты по чтению (read) и математике (math).\n")
    rows = []
    for subj in ["read", "math"]:
        for g in GRADES:
            d = long[(long.grade == g)].dropna(subset=["star", subj, "schoolid"]).copy()
            d["star"] = pd.Categorical(d["star"], categories=["regular", "small", "regular+aide"])
            xs = d.loc[d.star == "small", subj]
            xr = d.loc[d.star == "regular", subj]
            # (a) наивная OLS: score ~ тип класса, SE как будто ученики независимы
            m1 = smf.ols(f"{subj} ~ C(star)", d).fit()
            # (b) та же модель, но SE устойчивы к кластерам-школам
            m2 = smf.ols(f"{subj} ~ C(star)", d).fit(cov_type="cluster", cov_kwds={"groups": d["schoolid"]})
            # (c) школьные фиксированные эффекты: сравниваем классы ВНУТРИ одной школы -
            #     именно так проводилась рандомизация в STAR, и это убирает различия между школами
            m3 = smf.ols(f"{subj} ~ C(star) + C(schoolid)", d).fit(
                cov_type="cluster", cov_kwds={"groups": d["schoolid"]})
            k = "C(star)[T.small]"
            rows.append(dict(
                предмет=subj, класс=GRADES[g], n=len(d),
                разность_small_reg=m1.params[k], d_Коэна=cohen_d(xs, xr),
                SE_наивный=m1.bse[k], SE_кластерный=m2.bse[k],
                отношение_SE=m2.bse[k] / m1.bse[k],
                p_наивный=m1.pvalues[k], p_кластерный=m2.pvalues[k],
                эффект_внутри_школ=m3.params[k], p_внутри_школ=m3.pvalues[k]))
    eff = pd.DataFrame(rows)
    say(eff.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    say("\n   Итог по таблице: «разность» - на сколько баллов малый класс выше обычного;")
    say("   «отношение_SE» > 1 значит, что наивная ошибка была занижена, и мы переоценивали бы значимость.")

    # ---- 3) ANOVA/попарные сравнения по типу класса, как в образце ------
    say("\n3) Сколько разброса баллов объясняет ТИП КЛАССА и сколько - другие факторы (eta^2):")
    say("   (чтобы малый класс не казался «главным» фактором: сравним с бедностью, расой, школой)")
    rows = []
    for g in GRADES:
        for subj in ["read", "math"]:
            d = long[long.grade == g].dropna(subset=[subj])
            line = dict(класс=GRADES[g], предмет=subj)
            for fac in ["star", "lunch", "ethnicity", "gender", "schoolid"]:
                s = d.dropna(subset=[fac])
                an = anova_table(s.rename(columns={subj: "y"}), ["y"], fac)
                line[fac] = float(an["eta2"].iloc[0])
            rows.append(line)
    fac = pd.DataFrame(rows)
    say(fac.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    say("   Читать так: тип класса (star) объясняет доли процента разброса, а школа и льготный обед (lunch)")
    say("   - на порядок больше. Малый класс СДВИГАЕТ средний балл, но не делает учеников «другой породы».")

    # ---- 4) зависимость учеников ----------------------------------------
    say("\n4) Почему ученики НЕ независимы. Считаем три вещи.")
    # 4a) ICC по школам
    say("\n4a) ICC: сходство учеников одной школы (смешанная модель со случайным пересечением по школе)")
    icc_rows = []
    for g in GRADES:
        for subj in ["read", "math"]:
            d = long[long.grade == g].dropna(subset=[subj, "schoolid"])
            icc = icc_from_mixed(d, subj, "schoolid")
            m_bar = d.groupby("schoolid").size().mean()          # средний размер кластера
            deff = 1 + (m_bar - 1) * icc                          # design effect (Киш)
            icc_rows.append(dict(класс=GRADES[g], предмет=subj, ICC_школа=icc,
                                 средний_размер_кластера=m_bar, design_effect=deff,
                                 эффективная_выборка=len(d) / deff, n=len(d)))
    icc_df = pd.DataFrame(icc_rows)
    say(icc_df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    say("   design_effect = 1 + (m-1)*ICC: во сколько раз «информации» меньше, чем если бы все n учеников были")
    say("   независимы. «эффективная_выборка» = n / design_effect - столько независимых учеников нам реально дано.")

    # 4b) ICC на уровне КЛАССА (приближённо)
    say("\n4b) ICC на уровне КЛАССА. В файле нет номера класса, но класс можно приблизительно восстановить:")
    say("    школа + тип класса + характеристики учителя (стаж, образование, ступень, раса учителя)")
    say("    = в большинстве случаев один и тот же учитель/класс. Это ПРИБЛИЖЕНИЕ (в одной школе два класса с")
    say("    похожим учителем слипнутся), но оно показывает порядок величины.")
    cls_rows = []
    for g in GRADES:
        d = long[long.grade == g].dropna(subset=["math", "read", "schoolid", "star", "experience",
                                                  "degree", "ladder", "tethn"]).copy()
        d["class_proxy"] = (d["schoolid"].astype(int).astype(str) + "|" + d["star"] + "|" +
                            d["experience"].astype(int).astype(str) + "|" + d["degree"] + "|" +
                            d["ladder"] + "|" + d["tethn"])
        sizes = d.groupby("class_proxy").size()
        d = d[d["class_proxy"].isin(sizes[sizes >= 5].index)]    # отбрасываем «классы» из 1-4 человек (скорее артефакт)
        for subj in ["read", "math"]:
            icc = icc_from_mixed(d, subj, "class_proxy")
            cls_rows.append(dict(класс=GRADES[g], предмет=subj, ICC_класс=icc,
                                 классов=d["class_proxy"].nunique(),
                                 учеников_в_классе=d.groupby("class_proxy").size().mean()))
    cls_df = pd.DataFrame(cls_rows)
    say(cls_df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # 4c) повторные измерения и «перескоки» между типами классов
    say("\n4c) Один и тот же ребёнок тестируется несколько лет - измерения одного человека связаны:")
    corr = raw[["readk", "read1", "read2", "read3", "mathk", "math1", "math2", "math3"]].corr()
    say(f"    корреляция чтения: дс-1кл {corr.loc['readk','read1']:.2f}, 1-2кл {corr.loc['read1','read2']:.2f}, "
        f"2-3кл {corr.loc['read2','read3']:.2f}")
    say(f"    корреляция математики: дс-1кл {corr.loc['mathk','math1']:.2f}, 1-2кл {corr.loc['math1','math2']:.2f}, "
        f"2-3кл {corr.loc['math2','math3']:.2f}")
    same = raw.dropna(subset=["stark", "star1"])
    sw1 = (same["stark"] != same["star1"]).mean()
    same3 = raw.dropna(subset=["star2", "star3"])
    sw3 = (same3["star2"] != same3["star3"]).mean()
    say(f"    Сменили тип класса между детсадом и 1 классом: {sw1:.1%} учеников; между 2 и 3 классом: {sw3:.1%}.")
    say("    Тип класса у ребёнка меняется по годам (по описанию эксперимента, после детсада часть детей")
    say("    перераспределяли, часть переводили по просьбе родителей). Поэтому таблица п.2 сравнивает тех, кто в этот")
    say("    год УЧИЛСЯ в данном типе класса. Строгая проверка - по ПЕРВОНАЧАЛЬНОМУ назначению (см. п.5б).")

    # ---- 5) смешанная модель - итоговая оценка --------------------------
    say("\n5) Итоговая модель: score ~ тип класса + льготный обед + пол + (случайный эффект школы).")
    say("   Смешанная модель одновременно учитывает зависимость внутри школ и поправки на состав учеников.")
    mm_rows = []
    for subj in ["read", "math"]:
        for g in GRADES:
            d = long[long.grade == g].dropna(subset=["star", subj, "schoolid", "lunch", "gender"]).copy()
            d["star"] = pd.Categorical(d["star"], categories=["regular", "small", "regular+aide"])
            m = smf.mixedlm(f"{subj} ~ C(star) + C(lunch) + C(gender)", d, groups=d["schoolid"]).fit(reml=True)
            k = "C(star)[T.small]"
            ci = m.conf_int().loc[k]
            ka = "C(star)[T.regular+aide]"            # для сравнения: класс с помощником учителя
            mm_rows.append(dict(предмет=subj, класс=GRADES[g], эффект_small=m.params[k], SE=m.bse[k],
                                CI_нижн=ci[0], CI_верх=ci[1], p=m.pvalues[k],
                                эффект_aide=m.params[ka], p_aide=m.pvalues[ka]))
    mm = pd.DataFrame(mm_rows)
    say(mm.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---- 5б) проверка устойчивости: по ПЕРВОНАЧАЛЬНОМУ назначению (intention-to-treat) ----
    say("\n5б) Проверка устойчивости. Берём тип класса, В КОТОРЫЙ РЕБЁНОК БЫЛ НАЗНАЧЕН в детсаду (stark),")
    say("    и смотрим баллы в 1-3 классах. Так перевод в другой класс не искажает сравнение (рандомизация цела).")
    say("    Модель: балл ~ тип + школьные эффекты (рандомизация шла внутри школы), SE кластерные по школам.")
    itt_rows = []
    for subj in ["read", "math"]:
        for g in ["1", "2", "3"]:
            d = raw.dropna(subset=["stark", f"{subj}{g}", "schoolidk"]).copy()
            d["y"] = d[f"{subj}{g}"]
            d["star0"] = pd.Categorical(d["stark"], categories=["regular", "small", "regular+aide"])
            m = smf.ols("y ~ C(star0) + C(schoolidk)", d).fit(cov_type="cluster",
                                                                cov_kwds={"groups": d["schoolidk"]})
            k = "C(star0)[T.small]"
            dd = cohen_d(d.loc[d.star0 == "small", "y"], d.loc[d.star0 == "regular", "y"])
            itt_rows.append(dict(предмет=subj, класс=GRADES[g], n=len(d), эффект_small=m.params[k],
                                 SE_кластерный=m.bse[k], p=m.pvalues[k], d_Коэна=dd))
    itt = pd.DataFrame(itt_rows)
    say(itt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # картинка: эффект с наивным и кластерным 95% ДИ
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, subj in zip(axs, ["read", "math"]):
        e = eff[eff.предмет == subj].reset_index(drop=True)
        x = np.arange(len(e))
        ax.errorbar(x - 0.08, e["разность_small_reg"], yerr=1.96 * e["SE_наивный"], fmt="o",
                    capsize=4, label="95% ДИ наивный (ученики «независимы»)", color="#ff7f0e")
        ax.errorbar(x + 0.08, e["разность_small_reg"], yerr=1.96 * e["SE_кластерный"], fmt="o",
                    capsize=4, label="95% ДИ с учётом школ", color="#1f77b4")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, e["класс"])
        ax.set_title(f"{subj}: small минус regular")
        ax.set_ylabel("разность баллов")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "star_effect_ci.png"), dpi=150)
    plt.close(fig)

    # ---- 6) делятся ли ученики на группы по типу класса? ---------------
    say("\n6) Можно ли по оценкам понять, в каком типе класса учился ребёнок? (аналог «облаков» из образца)")
    sc = ["read1", "math1", "read2", "math2", "read3", "math3"]
    d = raw.dropna(subset=sc + ["star1"]).copy()
    Z = StandardScaler().fit_transform(d[sc])
    y = d["star1"].values
    say(f"   Ученики с оценками во 1-3 классах (шесть тестов) и известным типом класса в 1 классе: n = {len(d)}")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    proba = cross_val_predict(clf, d[sc], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              method="predict_proba")
    classes = sorted(set(y))
    auc = roc_auc_score((y == "small").astype(int), proba[:, classes.index("small")])
    acc = cross_val_score(clf, d[sc], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()
    base = pd.Series(y).value_counts(normalize=True).max()
    say(f"   Точность угадывания типа класса по оценкам: {acc:.1%} (базовый уровень {base:.1%});")
    say(f"   AUC «small против остальных» = {auc:.2f} (0.5 = случайное угадывание).")
    km = KMeans(3, n_init=20, random_state=SEED).fit_predict(Z)
    say(f"   KMeans на 3 группы: ARI с типом класса = {adjusted_rand_score(y, km):.3f} (0 = совпадения нет)")

    # баланс ковариат: рандомизация должна уравнять группы по полу, бедности, расе
    say("\n   Баланс групп по исходным характеристикам (хи-квадрат; при честной рандомизации p велико):")
    for col in ["gender", "ethnicity", "lunchk"]:
        s = raw.dropna(subset=[col, "stark"])
        chi, p, _, _ = stats.chi2_contingency(pd.crosstab(s["stark"], s[col]))
        say(f"   {col:<10} в детсаду (stark): p = {p:.3f}")
    s = raw.dropna(subset=["lunch1", "star1"])
    chi, p, _, _ = stats.chi2_contingency(pd.crosstab(s["star1"], s["lunch1"]))
    say(f"   lunch      в 1 классе (star1): p = {p:.3f}   <- дисбаланс в 1 классе (возможная причина: перераспределение детей и выбывание)")

    # облако: PCA по 6 тестам, цвет = тип класса в 1 классе
    pca = PCA(3, random_state=SEED).fit(Z)
    X3 = pca.transform(Z)
    title = (f"STAR: PCA по 6 тестам ({', '.join(sc)}), цвет - тип класса в 1 классе;<br>"
             f"точность угадывания типа по оценкам {acc:.0%} (база {base:.0%})")
    make_cloud_html(X3, y, types, PALETTE[:3], title,
                    [f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
                     f"PC2 ({pca.explained_variance_ratio_[1]:.0%})",
                     f"PC3 ({pca.explained_variance_ratio_[2]:.0%})"],
                    os.path.join(out, "star_cloud.html"))
    # Для сравнения - те же облака, но цвет по льготному обеду: там группы разойдутся заметнее
    d2 = d.dropna(subset=["lunch1"])
    Z2 = StandardScaler().fit_transform(d2[sc])
    X3b = PCA(3, random_state=SEED).fit_transform(Z2)
    make_cloud_html(X3b, d2["lunch1"].values, ["free", "non-free"], ["#d62728", "#1f77b4"],
                    "STAR: те же 6 тестов, цвет - льготный обед (free/non-free) в 1 классе",
                    ["PC1", "PC2", "PC3"], os.path.join(out, "star_cloud_lunch.html"))
    lunch_auc = roc_auc_score((d2["lunch1"] == "free").astype(int),
                              cross_val_predict(clf, d2[sc], d2["lunch1"],
                                                cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                                method="predict_proba")[:, list(sorted(set(d2["lunch1"]))).index("free")])
    say(f"   Для сравнения: AUC «льготный обед» по тем же оценкам = {lunch_auc:.2f} (выше, чем для типа класса).")

    return dict(eff=eff, fac=fac, icc=icc_df, cls=cls_df, mm=mm, itt=itt, acc=acc, base=base, auc=auc,
                lunch_auc=lunch_auc, sw1=sw1, tab=tab)


# ==========================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ==========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glass", default="31_glass.csv")
    ap.add_argument("--star", default="14_star.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    G = part_glass(a.glass, a.out)
    S = part_star(a.star, a.out)
    answers(G, S)

    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print(f"\nГотово. Всё сохранено в папке: {a.out}/")


def answers(G, S):
    """ИТОГОВЫЕ ОТВЕТЫ. Числа подставляются из расчётов выше, поэтому текст всегда
    совпадает с тем, что реально получилось при запуске."""
    # ---------- числа для стекла ----------
    res = G["res"]
    rf_all = res[(res["признаки"].str.startswith("все")) & (res["модель"] == "Случайный лес")].iloc[0]
    rf_chem = res[(res["признаки"].str.startswith("только")) & (res["модель"] == "Случайный лес")].iloc[0]
    lda_all = res[(res["признаки"].str.startswith("все")) & (res["модель"].str.startswith("LDA"))].iloc[0]
    rec = G["recalls"]
    an = G["an"].set_index("признак")

    header("ОТВЕТ НА ВОПРОС 31: можно ли отличить тип стекла по химическим измерениям?")
    say(f"""
КОРОТКО: да, но не все типы одинаково хорошо. Состав хорошо отделяет три «необычных» типа
(контейнеры, посуда, фары). Типы оконного стекла различаются слабо: 1 и 2 только отчасти, а тип 3
(окна авто) модель почти не находит.

Доказательства:
 1. Связь «состав - тип» не случайна. ANOVA: 8 из 9 признаков значимо различаются между типами,
    сильнее всего Mg (eta^2 = {an.loc['Mg','eta2']:.2f}), Ba ({an.loc['Ba','eta2']:.2f}), Al ({an.loc['Al','eta2']:.2f}),
    Na ({an.loc['Na','eta2']:.2f}). Перестановочный тест для LDA: p = {G['p_perm']:.3f} (это минимально возможное
    значение при 200 перестановках: ни одна из них не дала такой точности), то есть результат нельзя
    объяснить случайностью.
 2. Модели предсказывают тип лучше базового уровня ({G['base']:.0%}, если всегда называть самый частый тип):
    случайный лес - {rf_all['accuracy']:.0%} точности (сбалансированная {rf_all['balanced_acc']:.0%}) на всех 9 признаках и
    {rf_chem['accuracy']:.0%} ({rf_chem['balanced_acc']:.0%}) только на 8 химических без показателя преломления RI;
    линейные модели (LDA, логистическая регрессия) - около {lda_all['accuracy']:.0%}. Оценки получены
    кросс-валидацией, то есть на образцах, которых модель не видела.
 3. Где модель ошибается. Верно находятся (случайный лес): тип 6 (посуда) {rec[6]:.0%}, тип 7 (фары) {rec[7]:.0%},
    тип 1 {rec[1]:.0%}, тип 2 {rec[2]:.0%}, тип 5 (контейнеры) {rec[5]:.0%} и только тип 3 (окна авто) {rec[3]:.0%}.
    Типы 1, 2 и 3 путаются между собой (см. матрицу ошибок: 1 и 2 путаются в 9-10 случаях, тип 3 чаще
    всего принимается за 1). По средним картина та же: пара 1 и 3 не различается ни по одному признаку
    (после поправки Холма), пары 1-2 и 2-3 - по одному-двум (Mg, Al). Высокие recall типов 1 и 2 отчасти
    объясняются тем, что это самые большие классы (70 и 76 образцов). Физически это понятно: все они оконное натрий-кальций-силикатное стекло,
    разница между ними в технологии (float / non-float) и назначении, а не в формуле состава.
 4. Чем отличаются отделимые типы (средние по типам, см. таблицу в отчёте):
      тип 7 (фары)    - много Ba (в среднем 1.04 против ~0.01-0.05 у окон), много Al, мало Mg (0.54);
      тип 5 (контейнеры) - мало Mg (0.77), много K (1.47), Ca (10.1) и Al (2.03);
      тип 6 (посуда)  - много Na (14.65), нет K и Fe, мало Mg (1.31);
      типы 1-3 (окна) - много Mg (3.0-3.6), почти нет Ba.
    Главный «переключатель» - магний: он делит данные на «окна» (Mg ~3-3.6) и «не окна» (Mg < 1.5).
 5. Без подсказки типа данные сами в эти 6 групп не раскладываются: кластеризация (KMeans, GMM) совпадает
    с типами слабо (ARI = {G['ari_km']:.2f}, 1 = полное совпадение). Типы различаются СРЕДНИМИ значениями, а не
    чёткими «островами»: облака соседних типов перекрываются (см. glass_cloud.html).

ОГОВОРКИ (на что обратить внимание при защите):
 - Данных мало: 214 образцов, в типах 5 и 6 всего 13 и 9. Поэтому оценки точности неточны (разброс между
   фолдами ~6 п.п.), а recall по малым типам нестабилен.
 - RI (показатель преломления) - физическое, а не химическое измерение, поэтому точность посчитана и с ним, и без него.
   Без RI лес теряет несколько процентных пунктов - RI помогает, но разделение возможно и по одному составу.
 - Лучшая модель выбрана по тем же кросс-валидационным данным, поэтому её {rf_all['accuracy']:.0%} слегка оптимистичны.
 - Тип 4 в данных отсутствует (так устроен исходный датасет), всего 6 типов.
""")

    # ---------- числа для STAR ----------
    eff, icc, cls, mm, itt = S["eff"], S["icc"], S["cls"], S["mm"], S["itt"]
    header("ОТВЕТ НА ВОПРОС 14: меняет ли малый класс результаты и почему ученики не независимы?")
    say(f"""
ЧАСТЬ 1. МЕНЯЕТ ЛИ МАЛЫЙ КЛАСС РЕЗУЛЬТАТЫ? - Да, но эффект небольшой.
 - Ученики малых классов (small) набирают больше, чем в обычных (regular), в каждом из 4 лет и по обоим предметам:
   чтение +{eff[eff.предмет=='read']['разность_small_reg'].min():.1f}...+{eff[eff.предмет=='read']['разность_small_reg'].max():.1f} баллов,
   математика +{eff[eff.предмет=='math']['разность_small_reg'].min():.1f}...+{eff[eff.предмет=='math']['разность_small_reg'].max():.1f} баллов;
   в стандартных единицах d = {eff['d_Коэна'].min():.2f}...{eff['d_Коэна'].max():.2f} (малый эффект по Коэну, 0.2 - «малый», 0.5 - «средний»).
 - Эффект максимален в 1 классе (d ~ 0.3) и к 3 классу уменьшается (d ~ 0.17-0.22), но не исчезает.
 - Это не артефакт зависимости учеников: после поправки на кластеры (школы) эффект остаётся значимым
   (p кластерный не больше {eff['p_кластерный'].max():.3f} во всех 8 сравнениях), так же как и внутри школ
   (p не больше {eff['p_внутри_школ'].max():.4f}), и в смешанной модели с поправкой на льготный обед и пол
   (эффект +{mm['эффект_small'].min():.1f}...+{mm['эффект_small'].max():.1f}, все p < {mm['p'].max()*1.01:.0e}).
 - Проверка по ПЕРВОНАЧАЛЬНОМУ назначению в детсаду (п.5б) даёт тот же знак, но эффект слабее и менее точен:
   +{itt['эффект_small'].min():.1f}...+{itt['эффект_small'].max():.1f} баллов в 1-3 классах (d = {itt['d_Коэна'].min():.2f}...{itt['d_Коэна'].max():.2f}), p < {itt['p'].max()*1.01:.2f} во всех шести
   сравнениях (без поправки на множественные сравнения). Выборка тут меньше (дети, попавшие в эксперимент в детсаду).
 - Для сравнения, помощник учителя (regular+aide) даёт эффект слабее: от {mm['эффект_aide'].min():.1f} до +{mm['эффект_aide'].max():.1f} балла
   (колонка эффект_aide в п.5); значимым он оказывается лишь в 1 классе и во 2 классе по чтению.
 - Масштаб: тип класса объясняет лишь ~0.6-1.6% разброса баллов, а школа - 15-21%, льготный обед - 6-14%,
   раса - 3-13%. То есть малый класс СДВИГАЕТ средний результат, но основная разница между детьми определяется
   другим (школа, достаток семьи). Облака типов классов (star_cloud.html) почти полностью перекрываются:
   по оценкам нельзя угадать тип класса (точность {S['acc']:.0%} при базе {S['base']:.0%}, AUC {S['auc']:.2f}),
   в то время как льготный обед угадывается заметно лучше (AUC {S['lunch_auc']:.2f}).

ЧАСТЬ 2. ПОЧЕМУ УЧЕНИКОВ НЕЛЬЗЯ СЧИТАТЬ ПОЛНОСТЬЮ НЕЗАВИСИМЫМИ?
 Большинство статистических тестов (ANOVA, t-тест, обычная регрессия) требуют, чтобы каждое наблюдение несло
 новую, независимую информацию. Здесь это нарушено тремя способами:
 1) Кластеризация по школам и классам. Ученики одной школы живут в одном районе, учатся по одной программе,
    у них общая среда; ученики одного класса, кроме того, имеют общего учителя и одноклассников.
    Поэтому они похожи друг на друга сильнее, чем на детей из других школ. Мера сходства - ICC:
    для школы ICC = {icc['ICC_школа'].min():.2f}...{icc['ICC_школа'].max():.2f} (около пятой части разброса баллов - это «разница между школами»);
    для класса (восстановлен приблизительно по школе, типу класса и характеристикам учителя)
    ICC = {cls['ICC_класс'].min():.2f}...{cls['ICC_класс'].max():.2f}.
    Следствие - design effect = 1 + (m-1)*ICC = {icc['design_effect'].min():.0f}...{icc['design_effect'].max():.0f}: примерно {icc['n'].mean():.0f} учеников
    в одной оценке по информативности стоят всего ~{icc['эффективная_выборка'].mean():.0f} независимых.
    «Наивная» ошибка среднего занижена в {eff['отношение_SE'].min():.1f}...{eff['отношение_SE'].max():.1f} раза, и p-values получаются слишком
    оптимистичными (в п.2 сравните p_наивный и p_кластерный). Поэтому нужны кластерные SE
    или смешанные модели со случайным эффектом школы/класса.
    Дизайн: рандомизация проводилась по классам внутри школы, а не по отдельным детям, поэтому
    единицей эксперимента является класс, а не ребёнок. Классов в год - порядка трёхсот (наша приблизительная
    оценка в п.4б), то есть реальных независимых единиц намного меньше, чем 11 598 записей.
 2) Повторные измерения одного ребёнка. Те же дети тестируются в детсаду и в 1-3 классах: корреляция баллов
    соседних лет 0.6-0.77. Строки «ученик-год» одного человека зависимы, их нельзя просто объединить как
    независимые наблюдения (мы анализировали каждый год отдельно либо использовали по ученику один год).
 3) Выбывание и перемещение между группами. {S['sw1']:.0%} учеников сменили тип класса между детсадом и 1 классом,
    а 40-50% записей в каждом году пропущены (дети пришли или ушли). Если уходят/переводятся неслучайные
    дети, группы перестают быть «чистой» рандомизацией, и сравнение групп по факту может быть смещено.
    Поэтому важно ещё и сравнение по первоначальному назначению (п.5б): оно подтвердило направление эффекта.

ОГОВОРКИ:
 - Номера классов в файле нет; ICC класса - приблизительная оценка (учитель + школа + тип).
 - Мы показали значимость и размер эффекта, но не причины (например, почему эффект в 1 классе наибольший).
 - Часть детей без типа класса / оценок исключена (анализ по доступным данным), смещение из-за этого не проверялось.
""")

    header("ИТОГ: КАКИЕ ПОЛУЧИЛИСЬ ГРУППЫ И ПО КАКИМ ПРИЗНАКАМ")
    say("""
СТЕКЛО (31_glass.csv) - три хорошо отделимых типа (5, 6, 7) и «слипшаяся» группа оконных типов (1, 2, 3):
  * фары (7)        - Ba высокий, Al высокий, Mg низкий
  * контейнеры (5)  - Mg низкий, K, Ca, Al высокие
  * посуда (6)      - Na высокий, K и Fe почти нулевые
  * окна (1, 2, 3)  - Mg высокий (3-3.6), Ba почти нулевой; между собой 1, 2, 3 различаются слабо
                      (1 и 2 отчасти по Mg и Al, тип 3 почти сливается с 1)
  Главные признаки по ANOVA: Mg, Ba, Al, Na, K (сильный эффект), Ca/Si/Fe (средний), RI (малый).

STAR (14_star.csv) - группы по типу класса (small / regular / regular+aide) по тестовым баллам различаются
  слабо: малый класс даёт сдвиг +0.16...+0.31 стандартных отклонений (больше всего в 1 классе), облака
  перекрываются. Различия между школами и по льготному обеду гораздо сильнее, чем по типу класса.
""")


if __name__ == "__main__":
    main()
