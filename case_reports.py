"""Compile transaction evidence and draft a report for each flagged account."""
import argparse
import json
from pathlib import Path

import pandas as pd
import networkx as nx

from draw_graph_with_report import draw_network, generate_html_report


def amounts(frame, direction):
    currency, value = (("Receiving Currency", "Amount Received") if direction == "in"
                       else ("Payment Currency", "Amount Paid"))
    return {str(c): round(float(v), 2) for c, v in frame.groupby(currency)[value].sum().items()}


def describe(values):
    return "、".join(f"{v:,.2f} {c}" for c, v in values.items()) or "无"


def build_case(account, score, rows, model, threshold):
    incoming = rows[rows["Account 1"] == account]
    outgoing = rows[rows["Account"] == account]
    senders, receivers = incoming.Account.nunique(), outgoing["Account 1"].nunique()
    received, paid = amounts(incoming, "in"), amounts(outgoing, "out")
    start, end = (rows.Timestamp.iloc[i].isoformat(sep=" ") for i in (0, -1))
    partners = rows.Account.where(rows.Account != account, rows["Account 1"])
    top = partners.value_counts().head(10)
    visible = rows[partners.isin(top.index)]
    graph = nx.from_pandas_edgelist(visible, "Account", "Account 1", create_using=nx.DiGraph)
    for node in graph:
        graph.nodes[node].update(Account=node, is_laundering=int(node == account))
    lines = [
        "# 可疑交易报文草稿", "## 复核对象与依据",
        f"账户 {account} ｜ {model} 评分 {score:.5f} ｜ 筛选阈值 {threshold:.5f}",
        f"观察期 {start} 至 {end}，涉及 {len(rows)} 笔非自转交易。",
        "## 资金流向",
        f"从 {senders} 个账户收款 {len(incoming)} 笔，合计 {describe(received)}。",
        f"向 {receivers} 个账户付款 {len(outgoing)} 笔，合计 {describe(paid)}。",
        f"往来最频繁的账户为 {top.index[0]}，共 {top.iloc[0]} 笔。图中红色为复核对象，展示往来笔数前十的交易对手。",
        "## 交易依据（按时间列出前五笔）",
    ]
    for index, row in rows.head(5).iterrows():
        lines.append(f"流水第 {index+1} 条 ｜ {row.Timestamp} ｜ {row.Account} → {row['Account 1']} "
                     f"｜ {row['Amount Paid']:,.2f} {row['Payment Currency']}")
    lines += ["## 人工复核", "请核实交易双方关系、资金来源、实际用途及相关业务凭证。"]
    record = dict(account=account, model=model, score=float(score), threshold=threshold,
                  start=start, end=end, received=received, paid=paid,
                  sender_count=senders, receiver_count=receivers, status="待人工复核",
                  transaction_numbers=(rows.index + 1).tolist())
    return record, ("\n".join(lines), draw_network(graph))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--transactions", type=Path, default=Path("1Kvertices-100Kedges/HI-Small_Trans.csv"))
    args = parser.parse_args()
    meta = json.loads((args.results / "selection.json").read_text(encoding="utf-8"))
    scored = pd.read_csv(args.results / "predictions.csv", dtype={"Account": str})
    alerts = scored[scored.flag == 1].sort_values("score", ascending=False)
    df = pd.read_csv(args.transactions, dtype=str).rename(columns={"Account.1": "Account 1"})
    targets = set(alerts.Account)
    related = df[(df.Account != df["Account 1"]) &
                 (df.Account.isin(targets) | df["Account 1"].isin(targets))].copy()
    del df
    related["Timestamp"] = pd.to_datetime(related.Timestamp)
    related = related.sort_values("Timestamp", kind="stable")
    for col in ("Amount Received", "Amount Paid"):
        related[col] = pd.to_numeric(related[col], errors="raise")
    records, reports, unmatched = [], [], []
    for row in alerts.itertuples():
        rows = related[(related.Account == row.Account) | (related["Account 1"] == row.Account)]
        if rows.empty:
            unmatched.append(row.Account)
            continue
        record, report = build_case(row.Account, row.score, rows, meta["selected"], meta["threshold"])
        records.append(record)
        reports.append(report)
    output = args.results / "cases.json"
    output.write_text(json.dumps(dict(cases=records, no_external_transfers=unmatched),
                                 ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"待复核 {len(alerts)} 个账户，生成 {len(records)} 份草稿，无匹配的对外交易 {len(unmatched)} 个")
    print(output)
    if reports:
        print(generate_html_report(reports))


if __name__ == "__main__":
    main()
