import base64
import io
import json
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
from datetime import datetime

def draw_graph_with_report(G, filtered_graph, analyzer=None):
    """
    Draw subgraphs and generate an HTML report.

    参数：
    - G: 原始图
    - filtered_graph: 过滤后的子图列表

    返回：
    - html_path: 生成的HTML报告路径
    """
    # 初始化交易分析器
    from transaction_analyzer import TransactionAnalyzer
    if analyzer is None:
        analyzer = TransactionAnalyzer()

    reports_and_images = []

    for i, cycle in enumerate(filtered_graph):
        # 提取子图
        subDG = G.subgraph(cycle)

        # 获取子图中所有节点的Account信息
        node_accounts = [subDG.nodes[node].get('Account', '') for node in subDG.nodes()]

        # 生成风险分析报告
        risk_report = analyzer.generate_risk_report(node_accounts)

        reports_and_images.append((risk_report, draw_network(subDG)))

    return generate_html_report(reports_and_images)


def draw_network(subDG):
    # 绘制图形
    plt.figure(figsize=(9, 7))
    pos = nx.spring_layout(subDG, seed=42)

    # 根据is_laundering属性设置颜色
    node_colors = [
        'red' if subDG.nodes[node].get('is_laundering', 0) == 1 else 'blue'
        for node in subDG.nodes()
    ]

    # 绘制节点和边
    nx.draw_networkx_nodes(subDG, pos, node_color=node_colors, node_size=340, edgecolors='white', linewidths=1.5)
    nx.draw_networkx_edges(
        subDG, pos,
        edge_color='#52667c', arrows=True, arrowstyle='-|>', arrowsize=22, width=1.7, node_size=400
    )

    # 添加标签
    labels = {node: subDG.nodes[node].get('Account', '') for node in subDG.nodes()}
    label_pos = {node: (x, y + 0.045) for node, (x, y) in pos.items()}
    nx.draw_networkx_labels(subDG, label_pos, font_size=12, labels=labels,
                            verticalalignment="bottom", font_weight="bold",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))

    plt.axis('off')
    image = io.BytesIO()
    plt.savefig(image, format="png", bbox_inches="tight")
    plt.close()
    return image.getvalue()


def generate_html_report(reports_and_images):
    """内嵌图表，生成可离线打开的单文件报告。"""
    base = Path(__file__).resolve().parent
    template = (base / "pic" / "index_backup.html").read_text(encoding="utf-8")
    reports = [
        {"text": report, "image": base64.b64encode(image).decode("ascii")}
        for report, image in reports_and_images
    ]
    data = json.dumps(reports, ensure_ascii=False).replace("<", r"\u003c")
    script = r"""
    <script>
    const reports = REPORT_DATA;
    const links = document.getElementById("reportLinks");
    function showReport(i) {
        const report = reports[i];
        document.getElementById("reportTitle").textContent = "可疑交易报文 " + (i + 1);
        document.getElementById("reportSubtitle").textContent = "交易网络风险分析 · 待复核";
        const body = document.getElementById("reportText");
        body.replaceChildren();
        for (const line of report.text.split("\n").slice(1)) {
            if (!line.trim()) continue;
            const tag = line.startsWith("### ") ? "h4" : line.startsWith("## ") ? "h3" : "p";
            const item = document.createElement(tag);
            item.textContent = line.replace(/^#+ /, "");
            body.append(item);
        }
        const img = document.getElementById("reportImage");
        img.src = "data:image/png;base64," + report.image;
        img.alt = "账户交易关系图 " + (i + 1);
        links.querySelectorAll("a").forEach((a, j) => a.classList.toggle("active", i === j));
    }
    reports.forEach((_, i) => {
        const link = document.createElement("a");
        link.href = "#reportContent";
        link.textContent = "可疑交易报文 " + (i + 1);
        link.onclick = () => showReport(i);
        links.appendChild(document.createElement("li")).append(link);
    });
    if (reports.length) showReport(0);
    else document.getElementById("reportTitle").textContent = "未找到符合条件的交易网络";
    </script>
    """.replace("REPORT_DATA", data)
    html = template[:template.index("<script>")] + script + template[template.index("</script>") + len("</script>"):]
    output = base / f"report_{datetime.now():%Y%m%d_%H%M%S}.html"
    output.write_text(html, encoding="utf-8")
    return str(output)
