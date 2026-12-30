import numpy as np
from datetime import datetime
import os

class ReportAnalyzer:
    def __init__(self):
        self.risk_levels = {
            'high': '高风险',
            'medium': '中风险',
            'low': '低风险'
        }

    def analyze_network_structure(self, nodes, edges):
        """分析网络结构特征"""
        # 节点数和边数
        node_count = len(nodes)
        edge_count = len(edges)

        # 识别关键节点角色
        pure_out_nodes = []
        pure_in_nodes = []
        mixed_nodes = []

        for node_id, node_data in nodes:
            if node_data['outgoing_count'] > 0 and node_data['incoming_count'] == 0:
                pure_out_nodes.append(node_data['Account'])
            elif node_data['incoming_count'] > 0 and node_data['outgoing_count'] == 0:
                pure_in_nodes.append(node_data['Account'])
            else:
                mixed_nodes.append(node_data['Account'])

        return {
            'node_count': node_count,
            'edge_count': edge_count,
            'pure_out_nodes': pure_out_nodes,
            'pure_in_nodes': pure_in_nodes,
            'mixed_nodes': mixed_nodes
        }

    def analyze_transaction_patterns(self, nodes, edges):
        """分析交易行为模式"""
        # 计算子网内的交易情况
        subgraph_transactions = len(edges)
        subgraph_amount = sum(edge[2].get('amount', 0) for edge in edges)
        night_edges = [edge for edge in edges if edge[2].get('is_night', False)]
        subgraph_night_transactions = len(night_edges)
        subgraph_night_amount = sum(edge[2].get('amount', 0) for edge in night_edges)

        # 分析交易时间分布
        time_distribution = {
            'morning': len([edge for edge in edges if edge[2].get('time_period') == 'morning']),
            'afternoon': len([edge for edge in edges if edge[2].get('time_period') == 'afternoon']),
            'evening': len([edge for edge in edges if edge[2].get('time_period') == 'evening']),
            'night': len([edge for edge in edges if edge[2].get('time_period') == 'night'])
        }

        # 找出最活跃账户和最大资金账户（基于子网内交易）
        node_in_subgraph_stats = {}
        for edge in edges:
            source, target = edge[0], edge[1]
            amount = edge[2].get('amount', 0)

            if source not in node_in_subgraph_stats:
                node_in_subgraph_stats[source] = {'transactions': 0, 'amount': 0, 'Account': None}
            if target not in node_in_subgraph_stats:
                node_in_subgraph_stats[target] = {'transactions': 0, 'amount': 0, 'Account': None}

            node_in_subgraph_stats[source]['transactions'] += 1
            node_in_subgraph_stats[source]['amount'] += amount
            node_in_subgraph_stats[target]['transactions'] += 1
            node_in_subgraph_stats[target]['amount'] += amount

        # 更新账户信息
        for node_id, node_data in nodes:
            if node_id in node_in_subgraph_stats:
                node_in_subgraph_stats[node_id]['Account'] = node_data['Account']

        # 找出最活跃和最大资金账户
        most_active_node = max(node_in_subgraph_stats.items(), key=lambda x: x[1]['transactions'])
        largest_amount_node = max(node_in_subgraph_stats.items(), key=lambda x: x[1]['amount'])

        # 分析交易金额分布
        amounts = [edge[2].get('amount', 0) for edge in edges]
        max_single_transaction = max(amounts) if amounts else 0
        min_single_transaction = min(amounts) if amounts else 0
        avg_transaction = sum(amounts) / len(amounts) if amounts else 0

        # 分析交易频率
        dates = [edge[2].get('Date') for edge in edges if edge[2].get('Date')]
        dates.sort()
        if len(dates) >= 2:
            date_diff = (dates[-1] - dates[0]).days + 1
            daily_avg_transactions = len(edges) / date_diff if date_diff > 0 else len(edges)
        else:
            daily_avg_transactions = len(edges)

        return {
            'total_amount': subgraph_amount,
            'total_transactions': subgraph_transactions,
            'night_transactions': subgraph_night_transactions,
            'night_amount': subgraph_night_amount,
            'time_distribution': time_distribution,
            'most_active_account': {
                'account': node_in_subgraph_stats[most_active_node[0]]['Account'],
                'transaction_count': most_active_node[1]['transactions'],
                'amount': most_active_node[1]['amount']
            },
            'largest_amount_account': {
                'account': node_in_subgraph_stats[largest_amount_node[0]]['Account'],
                'amount': largest_amount_node[1]['amount'],
                'transaction_count': largest_amount_node[1]['transactions']
            },
            'max_single_transaction': max_single_transaction,
            'min_single_transaction': min_single_transaction,
            'avg_transaction': avg_transaction,
            'daily_avg_transactions': daily_avg_transactions
        }

    def analyze_account_features(self, nodes):
        """分析账户特征"""
        features = []
        for node_id, node_data in nodes:
            risk_indicators = []

            # 分析出入金比例
            if node_data['in_out_ratio'] > 5 or node_data['in_out_ratio'] < 0.2:
                risk_indicators.append('出入金比例异常')

            # 分析跨行交易
            cross_bank_ratio = node_data['cross_bank_amount'] / node_data['total_amount'] if node_data['total_amount'] > 0 else 0
            if cross_bank_ratio > 0.5:
                risk_indicators.append('高比例跨行交易')

            # 分析夜间交易
            night_ratio = node_data['night_amount'] / node_data['total_amount'] if node_data['total_amount'] > 0 else 0
            if night_ratio > 0.3:
                risk_indicators.append('高比例夜间交易')

            # 分析交易频率
            if node_data['max_daily_count'] > 5:
                risk_indicators.append('单日交易频繁')

            # 分析交易金额分布
            amount_distribution = {
                'max_amount': node_data.get('max_amount', 0),
                'min_amount': node_data.get('min_amount', 0),
                'avg_amount': node_data.get('avg_amount', 0)
            }

            # 分析交易时间模式
            time_pattern = {
                'morning_ratio': node_data.get('morning_count', 0) / node_data.get('total_count', 1) if node_data.get('total_count', 1) > 0 else 0,
                'afternoon_ratio': node_data.get('afternoon_count', 0) / node_data.get('total_count', 1) if node_data.get('total_count', 1) > 0 else 0,
                'evening_ratio': node_data.get('evening_count', 0) / node_data.get('total_count', 1) if node_data.get('total_count', 1) > 0 else 0,
                'night_ratio': node_data.get('night_count', 0) / node_data.get('total_count', 1) if node_data.get('total_count', 1) > 0 else 0
            }

            # 分析交易对手特征
            counterparty_features = {
                'unique_counterparties': node_data.get('unique_counterparties', 0),
                'avg_counterparty_frequency': node_data.get('avg_counterparty_frequency', 0) if node_data.get('total_count', 1) > 0 else 0
            }

            features.append({
                'account': node_data['Account'],
                'risk_indicators': risk_indicators,
                'in_out_ratio': node_data['in_out_ratio'],
                'cross_bank_ratio': cross_bank_ratio,
                'night_ratio': night_ratio,
                'currencies': node_data['unique_currencies'],
                'transaction_formats': node_data['unique_formats'],
                'amount_distribution': amount_distribution,
                'time_pattern': time_pattern,
                'counterparty_features': counterparty_features,
                'max_daily_transactions': node_data['max_daily_count'],
                'total_transactions': node_data.get('total_count', 0),
                'total_amount': node_data['total_amount']
            })

        return features

    def generate_risk_report(self, detail):
        """Generate a risk analysis report"""
        nodes = detail['nodes']
        edges = detail['edges']

        # 1. 网络结构分析
        network_structure = self.analyze_network_structure(nodes, edges)

        # 2. 交易行为分析
        transaction_patterns = self.analyze_transaction_patterns(nodes, edges)

        # 3. 账户特征分析
        account_features = self.analyze_account_features(nodes)

        # 4. 生成报告内容
        report = [
            f"# 子图{detail['component_id']}洗钱风险分析报告",

            "## 1. 网络结构特征",
            f"该交易网络包含 {network_structure['node_count']} 个账户节点，共发生 {network_structure['edge_count']} 笔交易。",

            "### 账户角色分析：",
            f"- 纯出账户（可能为资金来源）：{', '.join(network_structure['pure_out_nodes'])}" if network_structure['pure_out_nodes'] else "- 无纯出账户",
            f"- 纯入账户（可能为资金归集）：{', '.join(network_structure['pure_in_nodes'])}" if network_structure['pure_in_nodes'] else "- 无纯入账户",
            f"- 中间账户：{', '.join(network_structure['mixed_nodes'])}" if network_structure['mixed_nodes'] else "- 无中间账户",

            "## 2. 交易行为特征",
            f"### 总体交易情况",
            f"- 总交易金额：${transaction_patterns['total_amount']:,.2f}",
            f"- 总交易次数：{transaction_patterns['total_transactions']}笔",
            f"- 夜间交易：{transaction_patterns['night_transactions']}笔，金额${transaction_patterns['night_amount']:,.2f}（占比{(transaction_patterns['night_amount']/transaction_patterns['total_amount']*100 if transaction_patterns['total_amount'] > 0 else 0):.1f}%）",

            "### 关键账户分析",
            f"最活跃账户 {transaction_patterns['most_active_account']['account']}：",
            f"- 交易次数：{transaction_patterns['most_active_account']['transaction_count']}笔",
            f"- 交易金额：${transaction_patterns['most_active_account']['amount']:,.2f}",

            f"最大资金账户 {transaction_patterns['largest_amount_account']['account']}：",
            f"- 交易金额：${transaction_patterns['largest_amount_account']['amount']:,.2f}",
            f"- 交易次数：{transaction_patterns['largest_amount_account']['transaction_count']}笔",

            "### 交易金额特征",
            f"- 单笔最大交易：${transaction_patterns['max_single_transaction']:,.2f}",
            f"- 单笔最小交易：${transaction_patterns['min_single_transaction']:,.2f}",

            "## 3. 账户风险特征"
        ]

        # 添加每个账户的具体风险分析
        for feature in account_features:
            if feature['risk_indicators']:
                account_report = [
                    f"\n### 账户 {feature['account']} 风险特征：",
                    f"- 出入金比例：{feature['in_out_ratio']:.2f}",
                    f"- 跨行交易占比：{feature['cross_bank_ratio']*100:.1f}%",
                    f"- 夜间交易占比：{feature['night_ratio']*100:.1f}%",
                    f"- 使用货币类型数：{feature['currencies']}",
                    f"- 交易格式类型数：{feature['transaction_formats']}",
                    "- 风险指标：" + "、".join(feature['risk_indicators'])
                ]
                report.extend(account_report)

        # 4. 风险评估结论
        risk_conclusion = self.generate_risk_conclusion(network_structure, transaction_patterns, account_features)
        report.extend(["\n## 4. 风险评估结论", risk_conclusion])

        return '\n'.join(report)

    def generate_risk_conclusion(self, network_structure, transaction_patterns, account_features):
        """生成风险评估结论"""
        risk_factors = []

        # 1. 网络结构风险因素
        if network_structure['pure_in_nodes'] and network_structure['pure_out_nodes']:
            risk_factors.append("交易网络呈现明显的资金归集特征，存在资金分散转入、集中转出的结构")

        # 2. 交易行为风险因素
        night_ratio = transaction_patterns['night_amount'] / transaction_patterns['total_amount'] if transaction_patterns['total_amount'] > 0 else 0
        if night_ratio > 0.3:
            risk_factors.append(f"夜间交易占比高达{night_ratio*100:.1f}%，显示出异常的交易时间特征")

        # 3. 账户特征风险因素
        high_risk_accounts = []
        for feature in account_features:
            if len(feature['risk_indicators']) >= 2:
                high_risk_accounts.append(feature['account'])

        if high_risk_accounts:
            risk_factors.append(f"发现{len(high_risk_accounts)}个高风险账户：{', '.join(high_risk_accounts)}，这些账户同时具有多个风险指标")

        # 生成结论
        if risk_factors:
            conclusion = "该交易网络具有较高的洗钱风险，主要风险因素包括：\n- " + "\n- ".join(risk_factors)
            conclusion += "\n\n建议：\n- 对高风险账户进行重点监控和核查\n- 对可疑资金流向进行追踪分析\n- 核实相关账户的实际控制人信息"
        else:
            conclusion = "该交易网络的风险等级相对较低，但建议持续监控交易行为的变化。"

        return conclusion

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

def remove_self_loops(G):

    G = nx.DiGraph(G)

    self_loops = list(nx.selfloop_edges(G))
    G.remove_edges_from(self_loops)
    # print(f"已移除 {len(self_loops)} 条自环边")
    return G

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
                           if len(comp) >= min_nodes
                           and any(G.nodes[node].get('is_laundering', 0) == 1 for node in comp) ]
    print(f"保留节点数不少于 {min_nodes} 的连通分量，共 {len(filtered_components)} 个")
    return filtered_components

# 使用示例
if __name__ == '__main__':
    analyzer = ReportAnalyzer()
    import pickle
    with open('data/nx_graph.pkl', "rb") as f:
                G = pickle.load(f)
    # 1. 提取所有社区的信息
    # community_info = get_community_info(G)
    # 2. 从所有社区中选择可疑节点最多的社区
    comm_id, comm_nodes, suspicious_nodes = get_suspicious_nodes_from_graph(G)#get_most_suspicious_community_ego(community_info)

    # 3. 从该社区中提取“可疑节点及其一阶邻居”构成的子图
    # subG_1 = extract_subgraph_for_suspicious_nodes(G, comm_nodes, suspicious_nodes)
    # get_suspicious_nodes_from_graph(subG_1)
    # subG_1 = remove_self_loops(subG_1)
    subG_2 = G.subgraph(suspicious_nodes)
    subG_2 = remove_self_loops(subG_2)
    # 4. 可视化提取的子图
    # draw_graph(subG_2,find_cycles(subG_2, min_nodes=4))
    # draw_graph(subG_2,find_components(subG_2, min_nodes=4))

    components = find_components(subG_2, min_nodes=4)
    subgraph_details = []
    for i, cycle in enumerate(components):
            # 提取该环构成的有向子图
            subgraph = remove_self_loops(G.subgraph(cycle))
            detail = {
                "component_id": i + 1,
                "nodes": list(subgraph.nodes(data=True)),  # 包含节点属性
                "edges": list(subgraph.edges(data=True))    # 包含边属性
            }
            subgraph_details.append(detail)
    # print(detail)
    # detail为传入的子图数据
            report = analyzer.generate_risk_report(detail)
            print(report)
