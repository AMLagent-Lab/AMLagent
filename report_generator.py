import os

class ReportGenerator:
    def __init__(self, report_count=20):
        self.report_count = report_count
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.pic_dir = os.path.join(self.base_dir, 'pic')

    def get_report_data(self, report_id):
        """Retrieve report data
        Args:
            report_id (int): 报告ID
        Returns:
            dict: 包含报告标题、副标题、内容和图片路径的字典
        """
        # 示例数据，实际应用中可以从数据库或其他数据源获取
        report_types = ['分散转出结构', '分散聚合结构']
        report_type = report_types[report_id % 2]

        content = [
            # '在2022-09-01至2022-09-10时间段，发现当前子图中涉及 14 个可疑账户，子图中总交易次数为 13 次，总交易金额达到 $191,171.44',
            # f'最活跃账户为账号 8095AF170，其参与全部交易，该账户总涉及金额为$14,624,524.63，其中 $191171.44 为跨行交易，资金特征表现为1.0的出入比，做到不留余额。',
            # '在异常资金流动方面，纯出账账户（可能资金归集点）为账号 8095AF170；'
            "在本次反洗钱分析中，在2022-09-01至2022-09-10时间段，发现此子图涉及 8 个账户，总交易次数为 12 次，总交易金额达到 $556,587.38。",
               '其中最活跃账户为账号 80CCC1960，其参与交易次数达到 6 次，占总交易次数的一半，显示出该账户在交易网络中的核心地位。其资金转入转出比例表现为极高的 24.0',
                '最大资金账户为账号 8111CA220，总交易金额为 $376,936.06，占总交易金额的较大比例。该账户的单笔最大交易金额为 $57652.63，夜间交易占比为',
                   ' 33.4%。非正常交易时段进行频繁操作是洗钱行为的典型特征之一。',
               ' 在异常资金流动方面，纯出账账户（可能资金归集点）为账号 8111CA220，而纯入账账户（可能最终受益人）为账号 80CCC1960。这种资金单向流动的模式表明，资金可能通过账号 8111CA220',
                   ' 进行集中归集，随后利用其他账户转入账号 80CCC1960。这种模式符合洗钱行为中常见的分散聚合模型，即通过多个账户进行资金的拆分和归集，以掩盖资金的真实来源和去向。</p> -->'
        ]
        # 根据报告ID选择不同的图片
        image_path = os.path.join('pic', 'Fan_out.png' if report_id % 2 == 1 else 'out-in.png')

        return {
            'title': f'风险报告{report_id}：{report_type}',
            'subtitle': '洗钱风险分析',
            'content': content,
            'image_path': image_path
        }

    def get_report_count(self):
        """获取报告总数
        Returns:
            int: 报告总数
        """
        return self.report_count
