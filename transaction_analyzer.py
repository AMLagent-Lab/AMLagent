from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

class TransactionAnalyzer:
    def __init__(self, csv_path=None):
        self.df = pd.read_csv(csv_path or Path(__file__).resolve().parent / '1Kvertices-100Kedges' / 'HI-Small_Trans.csv')
        self.df['Timestamp'] = pd.to_datetime(self.df['Timestamp'])

    def analyze_subgraph_transactions(self, node_accounts):
        """Analyze transactions within the subgraph."""
        # 筛选子图内的交易
        mask = (self.df['Account'].isin(node_accounts)) & (self.df['Account 1'].isin(node_accounts))
        subgraph_df = self.df[mask].copy()

        # 1. 基础交易统计
        basic_stats = {
            'total_transactions': len(subgraph_df),
            'total_amount_received': subgraph_df['Amount Received'].sum(),
            'total_amount_paid': subgraph_df['Amount Paid'].sum(),
            'unique_currencies_received': subgraph_df['Receiving Currency'].nunique(),
            'unique_currencies_paid': subgraph_df['Payment Currency'].nunique(),
            'unique_payment_formats': subgraph_df['Payment Format'].nunique()
        }

        # 2. 时间特征分析
        time_stats = self._analyze_time_patterns(subgraph_df)

        # 3. 账户角色分析
        account_roles = self._analyze_account_roles(subgraph_df, node_accounts)

        # 4. 交易行为分析
        behavior_stats = self._analyze_transaction_behavior(subgraph_df)

        # 5. 货币和支付方式分析
        currency_stats = self._analyze_currency_patterns(subgraph_df)

        # 6. 可疑账户分析
        suspicious_accounts = self._analyze_suspicious_accounts(account_roles, behavior_stats, time_stats)

        return {
            'basic_stats': basic_stats,
            'time_stats': time_stats,
            'account_roles': account_roles,
            'behavior_stats': behavior_stats,
            'currency_stats': currency_stats,
            'suspicious_accounts': suspicious_accounts
        }

    def _analyze_suspicious_accounts(self, account_roles, behavior_stats, time_stats):
        """分析可疑账户"""
        account_scores = {}
        account_stats = account_roles['account_stats']

        for account, stats in account_stats.items():
            risk_score = 0
            risk_factors = []

            # 1. 出入金比例异常
            in_out_ratio = stats['in_out_ratio']
            if in_out_ratio == float('inf'):
                risk_score += 5
                risk_factors.append('仅有入账无出账')
            elif in_out_ratio > 5:
                risk_score += 3
                risk_factors.append('入账显著大于出账')
            elif in_out_ratio < 0.2:
                risk_score += 3
                risk_factors.append('出账显著大于入账')

            # 2. 交易对手数量
            counterparties = behavior_stats['counterparties_by_account'].get(account, 0)
            if counterparties > behavior_stats['avg_counterparties'] * 2:
                risk_score += 2
                risk_factors.append('交易对手数量异常多')

            # 3. 交易金额异常
            total_amount = stats['incoming_amount'] + stats['outgoing_amount']
            total_count = stats['incoming_count'] + stats['outgoing_count']
            if total_count > 0:
                avg_amount = total_amount / total_count
                if avg_amount > 1000000:  # 根据实际情况调整阈值
                    risk_score += 2
                    risk_factors.append('平均交易金额过大')

            # 4. 夜间交易比例
            night_transactions = time_stats['time_distribution'].get('night', 0)
            total_transactions = sum(time_stats['time_distribution'].values())
            if total_transactions > 0:
                night_ratio = night_transactions / total_transactions
                if night_ratio > 0.3:
                    risk_score += 2
                    risk_factors.append('夜间交易比例过高')

            account_scores[account] = {
                'risk_score': risk_score,
                'risk_factors': risk_factors,
                'stats': {
                    'in_out_ratio': in_out_ratio,
                    'total_amount': total_amount,
                    'total_transactions': total_count,
                    'avg_transaction_amount': total_amount/total_count if total_count > 0 else 0,
                    'counterparties': counterparties
                }
            }

        # 按风险分数排序，选择top 3可疑账户
        suspicious_accounts = sorted(
            [(acc, data) for acc, data in account_scores.items()],
            key=lambda x: x[1]['risk_score'],
            reverse=True
        )[:3]

        return {
            'account_scores': account_scores,
            'top_suspicious': suspicious_accounts
        }

    def _analyze_time_patterns(self, df):
        """分析交易时间模式"""
        df = df.copy()
        # 提取小时信息
        df['hour'] = df['Timestamp'].dt.hour

        # 定义时间段
        df['time_period'] = pd.cut(df['hour'],
                                 bins=[-1, 5, 11, 17, 23],
                                 labels=['night', 'morning', 'afternoon', 'evening'])

        # 计算时间间隔
        df = df.sort_values('Timestamp')
        time_diffs = df['Timestamp'].diff()

        time_stats = {
            'time_distribution': df['time_period'].value_counts().to_dict(),
            'avg_interval_hours': time_diffs.mean().total_seconds() / 3600,
            'min_interval_hours': time_diffs.min().total_seconds() / 3600 if not pd.isna(time_diffs.min()) else 0,
            'max_interval_hours': time_diffs.max().total_seconds() / 3600 if not pd.isna(time_diffs.max()) else 0,
            'transactions_by_hour': df['hour'].value_counts().to_dict()
        }

        return time_stats

    def _analyze_account_roles(self, df, node_accounts):
        """分析账户角色"""
        # 统计每个账户的转入转出情况
        account_stats = {}
        for account in node_accounts:
            outgoing = df[df['Account'] == account]['Amount Paid'].sum()
            incoming = df[df['Account 1'] == account]['Amount Received'].sum()
            outgoing_count = len(df[df['Account'] == account])
            incoming_count = len(df[df['Account 1'] == account])

            account_stats[account] = {
                'outgoing_amount': outgoing,
                'incoming_amount': incoming,
                'outgoing_count': outgoing_count,
                'incoming_count': incoming_count,
                'in_out_ratio': incoming / outgoing if outgoing > 0 else float('inf')
            }

        # 识别账户角色
        pure_out_accounts = [acc for acc, stats in account_stats.items()
                           if stats['outgoing_count'] > 0 and stats['incoming_count'] == 0]
        pure_in_accounts = [acc for acc, stats in account_stats.items()
                          if stats['incoming_count'] > 0 and stats['outgoing_count'] == 0]
        mixed_accounts = [acc for acc in node_accounts
                        if acc not in pure_out_accounts and acc not in pure_in_accounts]

        # 找出最活跃账户和资金量最大的账户
        most_active = max(account_stats.items(),
                         key=lambda x: x[1]['incoming_count'] + x[1]['outgoing_count'])
        largest_amount = max(account_stats.items(),
                           key=lambda x: x[1]['incoming_amount'] + x[1]['outgoing_amount'])

        return {
            'pure_out_accounts': pure_out_accounts,
            'pure_in_accounts': pure_in_accounts,
            'mixed_accounts': mixed_accounts,
            'most_active_account': {
                'account': most_active[0],
                'total_transactions': most_active[1]['incoming_count'] + most_active[1]['outgoing_count'],
                'total_amount': most_active[1]['incoming_amount'] + most_active[1]['outgoing_amount']
            },
            'largest_amount_account': {
                'account': largest_amount[0],
                'total_amount': largest_amount[1]['incoming_amount'] + largest_amount[1]['outgoing_amount'],
                'total_transactions': largest_amount[1]['incoming_count'] + largest_amount[1]['outgoing_count']
            },
            'account_stats': account_stats
        }

    def _analyze_transaction_behavior(self, df):
        """分析交易行为特征"""
        # 计算跨行交易
        cross_bank = df['From Bank'] != df['To Bank']

        # 分析每个账户的交易对手
        counterparties = {}
        for account in df['Account'].unique():
            partners = df[df['Account'] == account]['Account 1'].nunique()
            counterparties[account] = partners

        behavior_stats = {
            'cross_bank_ratio': cross_bank.mean(),
            'cross_bank_amount': df[cross_bank]['Amount Paid'].sum(),
            'avg_counterparties': np.mean(list(counterparties.values())),
            'max_counterparties': max(counterparties.values()),
            'counterparties_by_account': counterparties
        }

        return behavior_stats

    def _analyze_currency_patterns(self, df):
        """分析货币和支付方式模式"""
        # 按货币统计金额
        receiving_currency_stats = df.groupby('Receiving Currency')['Amount Received'].agg([
            'count', 'sum', 'mean', 'min', 'max'
        ]).to_dict('index')

        payment_currency_stats = df.groupby('Payment Currency')['Amount Paid'].agg([
            'count', 'sum', 'mean', 'min', 'max'
        ]).to_dict('index')

        # 按支付方式统计
        payment_format_stats = df.groupby('Payment Format').agg({
            'Amount Paid': ['count', 'sum', 'mean'],
            'Account': 'nunique',
            'Account 1': 'nunique'
        }).to_dict('index')

        return {
            'receiving_currency_stats': receiving_currency_stats,
            'payment_currency_stats': payment_currency_stats,
            'payment_format_stats': payment_format_stats
        }

    def generate_risk_report(self, node_accounts):
        """生成风险分析报告"""
        analysis = self.analyze_subgraph_transactions(node_accounts)

        # 生成报告文本
        report = [
            "# 交易网络风险分析报告",

            "## 一、网络整体分析",

            "### 1. 基础交易信息",
            f"该交易网络包含 {len(node_accounts)} 个账户节点，共发生 {analysis['basic_stats']['total_transactions']} 笔交易。",
            f"总收款金额：{analysis['basic_stats']['total_amount_received']:,.2f}",
            f"总支付金额：{analysis['basic_stats']['total_amount_paid']:,.2f}",
            f"涉及收款货币种类：{analysis['basic_stats']['unique_currencies_received']} 种",
            f"涉及支付货币种类：{analysis['basic_stats']['unique_currencies_paid']} 种",
            f"使用支付方式种类：{analysis['basic_stats']['unique_payment_formats']} 种",

            "### 2. 时间特征分析",
            f"平均交易间隔：{analysis['time_stats']['avg_interval_hours']:.2f} 小时",
            f"最短交易间隔：{analysis['time_stats']['min_interval_hours']:.2f} 小时",
            f"最长交易间隔：{analysis['time_stats']['max_interval_hours']:.2f} 小时",

            "交易时间段分布：",
            *[f"- {period}: {count} 笔" for period, count in analysis['time_stats']['time_distribution'].items()],

            "### 3. 账户角色分布",
            "账户分类：",
            f"- 纯出账户（可能为资金来源）：{', '.join(analysis['account_roles']['pure_out_accounts'])}" if analysis['account_roles']['pure_out_accounts'] else "- 无纯出账户",
            f"- 纯入账户（可能为资金归集）：{', '.join(analysis['account_roles']['pure_in_accounts'])}" if analysis['account_roles']['pure_in_accounts'] else "- 无纯入账户",
            f"- 中间账户：{', '.join(analysis['account_roles']['mixed_accounts'])}" if analysis['account_roles']['mixed_accounts'] else "- 无中间账户",

            "### 4. 交易行为特征",
            f"跨行交易比例：{analysis['behavior_stats']['cross_bank_ratio']*100:.1f}%",
            f"跨行交易总金额：{analysis['behavior_stats']['cross_bank_amount']:,.2f}",
            f"平均交易对手数：{analysis['behavior_stats']['avg_counterparties']:.1f}",
            f"最大交易对手数：{analysis['behavior_stats']['max_counterparties']}",

            "### 5. 货币和支付方式分析"
        ]

        # 添加货币统计信息
        report.append("\n收款货币统计：")
        for currency, stats in analysis['currency_stats']['receiving_currency_stats'].items():
            report.extend([
                f"\n{currency}：",
                f"- 交易次数：{stats['count']} 笔",
                f"- 总金额：{stats['sum']:,.2f} {currency}",
                f"- 平均金额：{stats['mean']:,.2f} {currency}",
                f"- 最小金额：{stats['min']:,.2f} {currency}",
                f"- 最大金额：{stats['max']:,.2f} {currency}"
            ])

        # 添加支付方式统计信息
        report.append("\n支付方式统计：")
        for format, stats in analysis['currency_stats']['payment_format_stats'].items():
            report.extend([
                f"\n{format}：",
                f"- 交易次数：{stats[('Amount Paid', 'count')]} 笔",
                f"- 总金额：{stats[('Amount Paid', 'sum')]:,.2f}",
                f"- 平均金额：{stats[('Amount Paid', 'mean')]:,.2f}",
                f"- 涉及付款账户数：{stats[('Account', 'nunique')]}",
                f"- 涉及收款账户数：{stats[('Account 1', 'nunique')]}"
            ])

        # 添加可疑账户分析部分
        report.extend([
            "\n## 二、可疑账户分析",
            "\n### 1. 高风险账户识别"
        ])

        for account, data in analysis['suspicious_accounts']['top_suspicious']:
            stats = data['stats']
            report.extend([
                f"\n账户 {account}（风险分数：{data['risk_score']}）：",
                "风险因素：",
                *[f"- {factor}" for factor in data['risk_factors']],
                "账户特征：",
                f"- 出入金比例：{stats['in_out_ratio']:.2f}",
                f"- 总交易金额：{stats['total_amount']:,.2f}",
                f"- 总交易次数：{stats['total_transactions']} 笔",
                f"- 平均交易金额：{stats['avg_transaction_amount']:,.2f}",
                f"- 交易对手数量：{stats['counterparties']}"
            ])

        # 添加风险总结
        report.extend([
            "\n### 2. 风险行为总结",
            "根据分析发现的主要风险行为：",
            "- " + "\n- ".join(set(
                factor
                for _, data in analysis['suspicious_accounts']['top_suspicious']
                for factor in data['risk_factors']
            ))
        ])

        return '\n'.join(report)
