import pickle
import pandas as pd
with open('data/nx_graph.pkl', "rb") as f:
            G = pickle.load(f)


import matplotlib.pyplot as plt
#Draw subgraphs by connected component.
def find_components(G, min_nodes=5):
    """
    将图 G 按连通分量拆分，过滤掉节点数量少于 min_nodes 的子图
    """
    # 获取所有连通分量，每个连通分量是一个节点集合
    #components = list(nx.strongly_connected_components(G))
    components = list(nx.connected_components(G.to_undirected()))
    print(f"总共找到 {len(components)} 个连通分量")

    # 过滤掉节点数少于 min_nodes 的子图
    filtered_components = [comp for comp in components
                           if len(comp) >= min_nodes and len(comp) <= 20
                           and any(G.nodes[node].get('is_laundering', 0) == 1 for node in comp) ]
    print(f"保留节点数不少于 {min_nodes} 的连通分量，共 {len(filtered_components)} 个")
    return filtered_components



#根据环绘制子图
def find_cycles(G, min_nodes=5):
    """
    找出图 G 中的环，并对节点数量不小于 min_nodes 的环进行可视化。
    这里使用 nx.cycle_basis 获取无向图的简单环基。
    """
    # 获取所有简单环（环基），每个环是一个节点列表
    cycles = nx.recursive_simple_cycles(G)
    # 过滤掉节点数少于 min_nodes 的环
    # filtered_cycles = [cycle for cycle in cycles
    # if len(cycle) >= min_nodes #and  len(cycle) <= 100
    # and any(G.nodes[node].get('is_laundering', 0) == 1 for node in cycle)
    # ]

    cycles = sorted(cycles, key=len, reverse=True)
    #print(cycles)
    filtered_cycles = []
    for i, cycle in enumerate(cycles):
        # 将环转换为集合，以便快速判断包含关系
        cycle_set = set(cycle)
        # 检查是否已经存在一个更大或相同的环包含了当前环
        if len(cycle) < min_nodes: break
        if not any(cycle_set.issubset(set(larger_cycle)) for larger_cycle in filtered_cycles):
            filtered_cycles.append(cycle)

    #获取filtered_cycles各个长度的环的数量，例如长度为3的环有5个，长度为4的有2个
    cycle_length_counts = {}
    for cycle in filtered_cycles:
        length = len(cycle)
        if length in cycle_length_counts:
            cycle_length_counts[length] += 1
        else:
            cycle_length_counts[length] = 1

    print(f"总共找到 {len(cycles)} 个环，其中满足节点数不少于 {min_nodes} 的有 {len(filtered_cycles)} 个")
    print("各个长度的环的数量：")
    for length, count in cycle_length_counts.items():
        print(f"长度为 {length} 的环有 {count} 个")

    print(f"总共找到 {len(cycles)} 个环，其中满足节点数不少于 {min_nodes} 的有 {len(filtered_cycles)} 个")
    return filtered_cycles
    #


def find_trees(G, min_nodes=5):
    """
    找出图 G 中的树，并对节点数量不小于 min_nodes 的树进行可视化。
    这里使用 nx.minimum_spanning_tree 找到图的最小生成树。
    """
    # 获取无向图的最小生成树
    G_tree = nx.maximum_spanning_tree(G.to_undirected())

    # 获取树的所有连通分量
    components = list(nx.connected_components(G_tree))

    # 过滤掉节点数少于 min_nodes 的树
    filtered_trees = [component for component in components if len(component) >= min_nodes and len(component) <= 100]

    print(f"总共找到 {len(components)} 个树，其中满足节点数不少于 {min_nodes} 的有 {len(filtered_trees)} 个")

    return filtered_trees

def draw_graph(G, filtered_graph):
    # 读取交易数据
    df = pd.read_csv("1Kvertices-100Kedges/HI-Small_Trans.csv")

    # 初始化交易分析器
    from transaction_analyzer import TransactionAnalyzer
    analyzer = TransactionAnalyzer()

    for i, cycle in enumerate(filtered_graph):
        # 提取该环构成的有向子图
        subDG = G.subgraph(cycle)

        # 获取子图中所有节点的Account信息
        node_accounts = [subDG.nodes[node].get('Account', '') for node in subDG.nodes()]

        # 生成风险分析报告
        risk_report = analyzer.generate_risk_report(node_accounts)
        print(risk_report)

        # 筛选子图内部的交易记录
        # subgraph_transactions = df[
        #     df['Account'].isin(node_accounts) &
        #     df['Account 1'].isin(node_accounts)
        # ]

        # # 打印交易统计信息
        # print(f"\n子图 {i+1} 交易分析:")
        # print(f"节点数量: {len(cycle)}")
        # print(f"内部交易数量: {len(subgraph_transactions)}")
        # print(f"总交易金额: ${subgraph_transactions['Amount Paid'].sum():,.2f}")

        plt.figure(figsize=(10, 10))

        # 使用spring_layout布局
        pos = nx.spring_layout(subDG)

        # 根据is_laundering属性设置颜色：红色表示可疑，蓝色表示普通
        node_colors = [
            'red' if subDG.nodes[node].get('is_laundering', 0) == 1 else 'blue'
            for node in subDG.nodes()
        ]

        # 绘制节点、边与标签
        nx.draw_networkx_nodes(subDG, pos, node_color=node_colors, node_size=100)
        nx.draw_networkx_edges(
            subDG, pos,
            edge_color='gray', arrows=True, arrowstyle='->', arrowsize=15
        )

        labels = {node: subDG.nodes[node].get('Account', '') for node in subDG.nodes()}

        nx.draw_networkx_labels(subDG, pos, font_size=16, labels=labels, font_color='black')

        plt.title(f"graph {i+1} has {len(cycle)} nodes")
        plt.axis('off')
        plt.show()


def remove_self_loops(G):

    G = nx.DiGraph(G)

    self_loops = list(nx.selfloop_edges(G))
    G.remove_edges_from(self_loops)
    # print(f"已移除 {len(self_loops)} 条自环边")
    return G


import networkx as nx
import community  # 需要安装 python-louvain: pip install python-louvain
import matplotlib.pyplot as plt

def get_most_suspicious_community_ego(community_info):
    """
    从 community_info 中选取可疑节点最多的社区

    参数：
    - community_info: dict, 每个社区的节点列表和可疑节点数

    返回：
    - comm_id: 选定社区的 ID
    - comm_nodes: 该社区所有节点列表
    - suspicious_nodes: 该社区内可疑节点列表
    """
    # 按可疑节点数量降序排序，选取第一个
    sorted_communities = sorted(community_info.items(), key=lambda x: -x[1]['laundering_count'])
    most_suspicious_comm_id, info = sorted_communities[1]
    comm_nodes = info['nodes']
    suspicious_nodes = [node for node in comm_nodes if G.nodes[node].get('is_laundering', 0) == 1]
    print(f"⚡ 选取社区 {most_suspicious_comm_id}：共有 {len(comm_nodes)} 个节点，其中 {info['laundering_count']} 个可疑节点")
    return most_suspicious_comm_id, comm_nodes, suspicious_nodes

def get_suspicious_nodes_from_graph(G):
    comm_nodes = list(G.nodes())
    suspicious_nodes = [node for node in comm_nodes if G.nodes[node].get('is_laundering', 0) == 1]

    print(f"整张图：共有 {len(comm_nodes)} 个节点，其中 {len(suspicious_nodes)} 个为可疑节点")
    return 0, comm_nodes, suspicious_nodes

def extract_subgraph_for_suspicious_nodes(G, comm_nodes, suspicious_nodes):
    """
    在给定社区内，提取出所有可疑节点及其一阶邻居构成的子图（只考虑社区内的邻居）

    参数：
    - G: 原始图
    - comm_nodes: 社区内所有节点列表
    - suspicious_nodes: 社区内可疑节点列表

    返回：
    - subG: 提取出的子图
    """
    # 先将社区节点构成集合，便于判断
    comm_nodes_set = set(comm_nodes)
    # 选取的节点集合：可疑节点 + 在社区内、与可疑节点相邻的节点
    selected_nodes = set(suspicious_nodes)
    for node in suspicious_nodes:
        # 遍历该节点的一阶邻居
        for neighbor in G.neighbors(node):
            if neighbor in comm_nodes_set:  # 只考虑在该社区内的邻居
                selected_nodes.add(neighbor)
    return G.subgraph(selected_nodes)

# 2. 选择可疑节点最多的社区
comm_id, comm_nodes, suspicious_nodes = get_suspicious_nodes_from_graph(G)#get_most_suspicious_community_ego(community_info)

# 3. 从该社区中提取“可疑节点及其一阶邻居”构成的子图
# subG_1 = extract_subgraph_for_suspicious_nodes(G, comm_nodes, suspicious_nodes)
# get_suspicious_nodes_from_graph(subG_1)
# subG_1 = remove_self_loops(subG_1)
subG_2 = G.subgraph(suspicious_nodes)
subG_2 = remove_self_loops(subG_2)
# 4. 可视化提取的子图
# draw_graph(subG_2,find_cycles(subG_2, min_nodes=4))
components = find_components(subG_2, min_nodes=4)
#获取由components构成的子图,


draw_graph(subG_2,components[:1])
