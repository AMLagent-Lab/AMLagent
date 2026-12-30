"""Compare candidate models on the same stratified account splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from model_tool import get_supported_models


def load_accounts(features, transactions):
    table = pd.read_csv(features, dtype={"Account": str})
    ids = pd.Index(table.pop("Account"))
    y = table.pop("is_laundering").to_numpy()
    if not ids.is_unique or ids.hasnans or set(y) != {0, 1} or min(np.bincount(y)) < 10:
        raise ValueError("需要唯一的账户 ID，且两类账户各至少 10 个")
    x = table.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)
    if transactions:
        links = pd.read_csv(transactions, usecols=[2, 4], dtype=str).drop_duplicates()
        edges = np.stack([ids.get_indexer(links.iloc[:, i]) for i in (0, 1)])
        if (edges < 0).any():
            raise ValueError("流水与账户特征不匹配")
    else:
        edges = np.empty((2, 0), dtype=int)
    return ids, x, y, edges


def evaluate(args, registry):
    needs_graph = any(registry[name]["is_gnn"] for name in args.models)
    ids, x, y, edges = load_accounts(args.features, args.transactions if needs_graph else None)
    train, rest = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)
    scaler = StandardScaler().fit(x[train])

    def graph(rows):
        mapping = np.full(len(y), -1, dtype=int)
        mapping[rows] = np.arange(len(rows))
        pairs = mapping[edges]
        return Data(x=torch.tensor(scaler.transform(x[rows]), dtype=torch.float32),
                    edge_index=torch.tensor(pairs[:, (pairs >= 0).all(axis=0)], dtype=torch.long),
                    y=torch.tensor(y[rows], dtype=torch.long))

    training, validation = graph(train), graph(val)
    scores = {}
    best = None
    for name in args.models:
        torch.manual_seed(42)
        np.random.seed(42)
        config = registry[name]
        params = dict(config["params"])
        if config["is_gnn"]:
            params["in_channels"] = x.shape[1]
        model = config["class"](**params)
        model.train(training.clone())
        prob = model.predict_proba(validation.clone())[:, 1]
        ap = float(average_precision_score(y[val], prob))
        scores[name] = ap
        print(f"{name} 验证集 AP {ap:.6f}", flush=True)
        if best is None or ap > scores[best]:
            best, winner = name, model
            precision, recall, cuts = precision_recall_curve(y[val], prob)
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
            threshold = float(cuts[np.argmax(f1[:-1])])

    prob = winner.predict_proba(graph(test))[:, 1]
    pred = (prob >= threshold).astype(int)
    summary = dict(selected=best, validation_ap=scores, threshold=threshold,
                   sizes=[len(train), len(val), len(test)],
                   test=dict(ap=float(average_precision_score(y[test], prob)),
                             precision=float(precision_score(y[test], pred, zero_division=0)),
                             recall=float(recall_score(y[test], pred)), f1=float(f1_score(y[test], pred))))
    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / "selection.json").write_text(text + "\n", encoding="utf-8")
    pd.DataFrame({"Account": ids[test], "score": prob, "flag": pred}).to_csv(
        args.output / "predictions.csv", index=False)
    print(text)


if __name__ == "__main__":
    registry = get_supported_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--models", nargs="+", choices=registry, default=["xgboost", "random_forest"])
    parser.add_argument("--features", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--transactions", type=Path, default=Path("1Kvertices-100Kedges/HI-Small_Trans.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.list:
        print("\n".join(registry))
    elif len(set(args.models)) != len(args.models):
        parser.error("请勿重复选择同一模型")
    else:
        evaluate(args, registry)
