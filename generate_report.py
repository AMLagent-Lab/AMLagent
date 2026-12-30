import argparse
from pathlib import Path
import pickle
import networkx as nx
from draw_graph_with_report import draw_graph_with_report

from transaction_analyzer import TransactionAnalyzer

ROOT = Path(__file__).resolve().parent


def demo_graph(analyzer):
    graph = nx.DiGraph()
    for _, row in analyzer.df.iterrows():
        src, dst = row["Account"], row["Account 1"]
        graph.add_edge(src, dst)
        for account in (src, dst):
            node = graph.nodes[account]
            node["Account"] = account
            node["is_laundering"] = max(node.get("is_laundering", 0), row["Is Laundering"])
    return graph


def main():
    parser = argparse.ArgumentParser(description="Generate a transaction network risk report")
    parser.add_argument("--demo", action="store_true", help="使用仓库自带的虚构交易")
    args = parser.parse_args()
    if args.demo:
        analyzer = TransactionAnalyzer(ROOT / "examples" / "demo.csv")
        G = demo_graph(analyzer)
    else:
        analyzer = None
        with (ROOT / "data" / "nx_graph.pkl").open("rb") as f:
            G = pickle.load(f)

    # 移除自环边
    G = nx.DiGraph(G)
    self_loops = list(nx.selfloop_edges(G))
    G.remove_edges_from(self_loops)
    print(f"已移除 {len(self_loops)} 条自环边")

    # 查找子图
    print("正在查找子图...")
    # 可以选择使用以下任一方法查找子图
    # 1. 使用连通分量
    components = list(nx.connected_components(G.to_undirected()))
    filtered_components = [comp for comp in components
                          if len(comp) >= 5 and len(comp) <= 20
                          and any(G.nodes[node].get('is_laundering', 0) == 1 for node in comp)]
    print(f"找到 {len(filtered_components)} 个符合条件的连通分量")

    # 2. 使用环
    # cycles = nx.recursive_simple_cycles(G)
    # filtered_cycles = [cycle for cycle in cycles if len(cycle) >= 5 and len(cycle) <= 20]
    # print(f"找到 {len(filtered_cycles)} 个符合条件的环")

    # 生成报告
    print("正在生成报告...")
    html_path = draw_graph_with_report(G, filtered_components, analyzer)
    print(f"报告已生成: {html_path}")
    print("请在浏览器中打开上述HTML文件查看完整报告")

if __name__ == "__main__":
    main()
