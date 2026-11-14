from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import adjusted_rand_score, root_mean_squared_error
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


FOLDER = Path(__file__).resolve().parent
DATA = FOLDER / "data"
RANDOM_STATE = 5


def solve_b():
    data = pd.read_csv(DATA / "data_B.csv")
    feature = data["feature_1"]
    ordered = np.sort(feature)
    gap = np.diff(ordered).argmax()
    threshold = (ordered[gap] + ordered[gap + 1]) / 2
    groups = (feature > threshold).astype(int)
    clusters = 2 * groups + 1

    for group in (0, 1):
        rows = groups == group
        model = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
        clusters.loc[rows] += model.fit_predict(data.loc[rows, ["feature_6"]])

    return pd.DataFrame({"id": data["ID"], "cluster": clusters})


def clean_apartments(table):
    table = table.drop(columns=["json"]).copy()
    table["Metro_station"] = (
        table["Metro_station"].str.lower()
        .str.replace(r"\b(?:дом на|москва:|метро|станция)\s*", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.replace("ё", "е")
    )
    table["Apartment_type"] = table["Apartment_type"].replace({
        "Первичка": "Новостройка",
        "От застройщика": "Новостройка",
        "Вторичное жилье": "Вторичка",
        "Вторичный рынок": "Вторичка",
        "Старый фонд": "Вторичка",
        "Старая квартира": "Вторичка",
    })
    table["Renovation"] = table["Renovation"].replace({
        "Космтичский ремонт": "Косметика",
        "Евро": "Евроремонт",
        "Нет Ремонта": "Без ремонта",
        "Дизайн": "Дизайнерский",
    })
    table["Number_of_floors"] = pd.to_numeric(
        table["Number_of_floors"].astype(str).str.replace(",", "."), errors="coerce"
    )
    area_columns = ["Area", "Living_area", "Kitchen_area", "NotLiving_Area"]
    for column in area_columns:
        others = [name for name in area_columns[1:] if name != column]
        area_sum = table[others].sum(axis=1, min_count=len(others))
        estimate = area_sum if column == "Area" else table["Area"] - area_sum
        table[column] = table[column].fillna(estimate)

    table["Top_floor"] = table["Floor"] == table["Number_of_floors"]
    table["Floor_ratio"] = table["Floor"] / table["Number_of_floors"]
    return table


def metro_prices(stations, prices):
    stats = prices.groupby(stations).agg(["sum", "count"])
    return (stats["sum"] + 10 * prices.mean()) / (stats["count"] + 10)


def solve_c():
    train = pd.read_csv(DATA / "train_C.csv")
    test = pd.read_csv(DATA / "test_C.csv")
    prices = train.pop("Price")
    ids = test.pop("ID")
    train = clean_apartments(train)
    test = clean_apartments(test)
    predictions = []
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for fit, _ in folds.split(train):
        fit_rows = train.iloc[fit].copy()
        other_rows = test.copy()
        fit_prices = prices.iloc[fit]
        fit_rows["Metro_price"] = np.nan
        for known, held_out in folds.split(fit_rows):
            stations = fit_rows["Metro_station"]
            stats = metro_prices(stations.iloc[known], fit_prices.iloc[known])
            rows = fit_rows.index[held_out]
            fit_rows.loc[rows, "Metro_price"] = stations.loc[rows].map(stats)
        stats = metro_prices(fit_rows["Metro_station"], fit_prices)
        other_rows["Metro_price"] = other_rows["Metro_station"].map(stats)

        fit_rows = pd.get_dummies(fit_rows.drop(columns="Metro_station"))
        other_rows = pd.get_dummies(other_rows.drop(columns="Metro_station"))
        other_rows = other_rows.reindex(columns=fit_rows.columns, fill_value=False)
        model = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.06, max_leaf_nodes=23,
            min_samples_leaf=14, l2_regularization=2, random_state=RANDOM_STATE,
        )
        model.fit(fit_rows, fit_prices)
        predictions.append(model.predict(other_rows))

    return pd.DataFrame({"id": ids, "price": np.mean(predictions, axis=0)})


def class_scores(features, weights):
    counts = weights.sum(axis=0)
    centers = (weights.T @ features) / counts[:, None]
    covariance = features.T @ features - (centers.T * counts) @ centers
    covariance /= len(features)
    covariance += 1e-6 * np.eye(features.shape[1])
    coefficients = np.linalg.solve(covariance, centers.T)
    intercepts = np.log(counts) - 0.5 * (centers * coefficients.T).sum(axis=1)
    return coefficients, intercepts


def solve_d():
    train = pd.read_csv(DATA / "train_D.csv")
    test = pd.read_csv(DATA / "test_D.csv")
    features = train.drop(columns=["id", "labels"]).to_numpy()
    test_features = test.drop(columns="id").to_numpy()
    candidates = np.zeros((len(train), 25), dtype=bool)
    for row, labels in enumerate(train["labels"].str.split()):
        candidates[row, list(map(int, labels))] = True

    lengths = candidates.sum(axis=1)
    clean = lengths == 1
    model = LinearDiscriminantAnalysis()
    model.fit(features[clean], candidates[clean].argmax(axis=1))
    probabilities = model.predict_proba(features)
    likely = np.where(lengths[:, None] <= 3, candidates, ~candidates)

    for _ in range(12):
        weights = probabilities * np.where(likely, 1, 0.1)
        weights /= weights.sum(axis=1, keepdims=True)
        weights[clean] = candidates[clean]
        coefficients, intercepts = class_scores(features, weights)
        probabilities = softmax(features @ coefficients + intercepts, axis=1)

    classes = (test_features @ coefficients + intercepts).argmax(axis=1)
    return pd.DataFrame({"id": test["id"], "class": classes})


def evaluate(letter, predictions):
    expected = pd.read_csv(DATA / f"ytest_{letter}.csv")
    expected.columns = predictions.columns
    joined = expected.merge(predictions, on="id", suffixes=("_true", "_pred"), validate="1:1")
    if len(joined) != len(expected) or len(joined) != len(predictions):
        raise ValueError("Prediction IDs do not match test IDs")
    column = predictions.columns[1]
    actual = joined[f"{column}_true"]
    predicted = joined[f"{column}_pred"]
    if letter == "B":
        return "ARI", adjusted_rand_score(actual, predicted)
    if letter == "C":
        return "RMSE", root_mean_squared_error(actual, predicted)
    return "Accuracy", (actual == predicted).mean()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for letter, solve in [("B", solve_b), ("C", solve_c), ("D", solve_d)]:
            predictions = solve()
            predictions.to_csv(FOLDER / f"submission_{letter}.csv", index=False)
            metric, score = evaluate(letter, predictions)
            print(f"{letter}: {metric} = {score:.4f}")
