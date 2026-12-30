from smolagents import tool, LiteLLMModel
import pandas as pd
import numpy as np
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
# 读取特征数据
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import networkx as nx
import torch
from torch_geometric.data import Data

@tool
def calculate_features(filepath:str,features_filepath:str) -> str:
    """
    build features from the transaction data
    Args:
        filepath: The path to the csv file
        features_filepath: The path of built features file
    Output:
        features filepath and features colomns

    """
    df = pd.read_csv(filepath)
    #如果路径下有features.csv文件，直接返回结果
    # features_filepath = 'data/Li_features.csv'
    try:
        features = pd.read_csv(features_filepath)
        return "处理后的特征存储在"+ features_filepath,"包含以下特征：" + str(features.columns)
    except:
        # 分组基础对象
        from_group = df.groupby('Account')
        to_group = df.groupby('Account 1')
        #第一列为账号，第二列为所属银行

        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df['date'] = df['Timestamp'].dt.date
        df['hour'] = df['Timestamp'].dt.hour

        #特征2 账号所属银行统计


        # 特征3-8：交易次数和金额统计
        features = pd.DataFrame({
            'total_transactions': from_group.size() + to_group.size(),
            'total_amount': from_group['Amount Paid'].sum().add(
                            to_group['Amount Received'].sum(), fill_value=0),
            'outgoing_count': from_group.size(),
            'outgoing_amount': from_group['Amount Paid'].sum(),
            'incoming_count': to_group.size(),
            'incoming_amount': to_group['Amount Received'].sum()
        }).fillna(0)

        # print(features.shape[0])

        # 特征8：夜间交易（假设夜间为0-6点）
        night_mask = df['hour'].between(0, 6, inclusive='left')
        night_stats = df[night_mask].groupby('Account').agg(
            night_count=('Amount Paid', 'size'),
            night_amount=('Amount Paid', 'sum')
        )
        features = features.join(night_stats).fillna(0)
        #return features
        # 时间间隔特征（特征10-12）
        def time_intervals(group):
            sorted_times = group.sort_values()
            diffs = sorted_times.diff().dt.total_seconds()
            return pd.Series({
                'min_interval': diffs.min() if not diffs.empty else 0,
                'avg_interval': diffs.mean() if not diffs.empty else 0,
                'max_interval': diffs.max() if not diffs.empty else 0
            })

        time_features = df.groupby('Account')['Timestamp'].apply(time_intervals).unstack()
        features = features.join(time_features)

        # # 日级统计（特征13-16）
        daily_stats = df.groupby(['Account', 'date']).agg(
            daily_count=('Amount Paid', 'size'),
            daily_amount=('Amount Paid', 'sum')
        ).groupby('Account').agg(
            max_daily_count=('daily_count', 'max'),
            min_daily_count=('daily_count', 'min'),
            max_daily_amount=('daily_amount', 'max'),
            min_daily_amount=('daily_amount', 'min')
        )
        features = features.join(daily_stats)

        # 单笔交易特征（特征17-18）
        amount_features = pd.concat([
            df.groupby('Account')['Amount Paid'].agg(['max', 'min']),
            df.groupby('Account 1')['Amount Received'].agg(['max', 'min'])
        ]).groupby(level=0).max()
        features = features.join(amount_features.rename(columns={
            'max': 'max_transaction',
            'min': 'min_transaction'
        }))

        # 特征19：流入流出比
        features['in_out_ratio'] = features['incoming_amount'] / \
                                (features['outgoing_amount'] + 1e-6)

        # 特征21-24：银行和货币多样性
        bank_features = pd.DataFrame({
            'unique_banks': df.melt(id_vars='Account',
                                value_vars=['From Bank', 'To Bank'])
                            .groupby('Account')['value'].nunique(),
            'cross_bank_amount': df[df['From Bank'] != df['To Bank']]
                            .groupby('Account')['Amount Paid'].sum()
        }).fillna(0)

        currency_features = pd.concat([
            df.groupby('Account')['Payment Currency'].nunique(),
            df.groupby('Account 1')['Receiving Currency'].nunique()
        ]).groupby(level=0).max().rename('unique_currencies')

        format_features = pd.concat([
            df.groupby('Account')['Payment Format'].nunique(),
            df.groupby('Account 1')['Payment Format'].nunique()
        ]).groupby(level=0).max().rename('unique_formats')

        laundering_accounts = pd.concat([
            df[df['Is Laundering'] == 1]['Account'],
            df[df['Is Laundering'] == 1]['Account 1']
        ]).unique()

        features = features.join(bank_features).join(currency_features).join(format_features)
    # 创建洗钱标记列
        features['is_laundering'] = features.index.to_series().apply(
            lambda x: 1 if x in laundering_accounts else 0
        )

        #将索引['From Account']作为列名
        features.index.name = 'Account'

        count_cols = ['total_transactions', 'outgoing_count', 'incoming_count',
                'night_count', 'max_daily_count', 'min_daily_count',
                'unique_banks', 'unique_currencies', 'unique_formats']
        for col in count_cols:
            # 转换为数值型，如果无法转换的值将变为 NaN
            features[col] = pd.to_numeric(features[col], errors='coerce')
            # 将 Inf 或 -Inf 替换为 NaN，并填充缺失值为 0，然后转换为整数
            features[col] = features[col].replace([np.inf, -np.inf], np.nan).fillna(0).astype(int)

        # 2. 金额型数据进行对数转换（使用 np.log1p 以避免 log(0) 的问题）
        # monetary_cols = ['total_amount', 'outgoing_amount', 'incoming_amount', 'night_amount',
        #                 'max_daily_amount', 'min_daily_amount', 'max_transaction', 'min_transaction',
        #                 'cross_bank_amount']
        # for col in monetary_cols:
        #     features[col] = np.log1p(features[col])

        # # 3. 时间间隔数据进行对数转换
        # interval_cols = ['min_interval', 'avg_interval', 'max_interval']
        # for col in interval_cols:
        #     features[col] = np.log1p(features[col].fillna(0))
        # # 4. 保存特征数据
        features.reset_index()
        features.to_csv(features_filepath)
        print(features_filepath, features.columns.tolist())
    return "处理后的特征存储在" + features_filepath,"包含以下特征：" + str(features.columns)


@tool
def get_columns(file_path: str) -> str:
    """
    Get the column names of a csv file
    Args:
        file_path: The path to the csv file
    """
    import pandas as pd
    data = pd.read_csv(file_path, nrows=0)

    # Get the column names
    columns = data.columns.tolist()

    return "Columns — " + str(columns )


@tool
def evaluate_features(file_path: str) -> str:
    """
    Evaluate the importance of features
    Args:
        file_path: The path to the csv file
    Output:
        fature_importance: The importance of features
    """

    # 1. 读取数据并处理缺失值
    features = pd.read_csv(file_path)
    # 将缺失值替换为 0
    features = features.fillna(0)

    # 2. 分离特征和标签
    X = features.drop(columns=['is_laundering','Account'] )

    y = features['is_laundering']
    # 3. 数据分割（添加分层抽样）
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        stratify=y,  # 保持正负样本比例
        random_state=42
    )

    # 4. 处理类别不平衡（自动计算权重）
    scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])

    # 5. 初始化XGBoost分类器
    model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,  # 处理类别不平衡
        missing=0,  # 明确声明缺失值已填充为0
        eval_metric='aucpr',  # 使用适合不平衡数据的评估指标
        use_label_encoder=False,
        n_estimators=200,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    # 6. 训练模型
    model.fit(X_train, y_train)

    # 7. 预测与评估
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # 获取正类的预测概率

    print("=== 分类报告 ===")
    print(classification_report(y_test, y_pred))

    print("\n=== ROC AUC ===")
    print(f"{roc_auc_score(y_test, y_proba):.4f}")

    # 8. 特征重要性分析（可选）
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    return  "\nTop 10重要特征："+str(importance.head(10))


@tool
def build_graph(transcation_path: str, features_path:str) -> str:
    """
    Build a graph from the transaction data and features data
    Args:
        transcation_path: The path to the transcation csv file
        features_path: The path to the features csv file
    Output:
        图属性和文件位置
        graph path and attributes
    """
    nx_graph_path = "data/nx_graph.pkl"
    th_graph_path = 'data/th_graph.pkl'
    try:
        with open(nx_graph_path, "rb") as f:
            G = pickle.load(f)

        with open(th_graph_path, "rb") as f:
            th_G = pickle.load(f)
        return "图构建完毕，当前图节点数："+ str(G.number_of_nodes())+ "边数："+ str(G.number_of_edges()) +" networkx图存储于路径：" + nx_graph_path +'pyg图存储于路径：'+ th_graph_path





    except:
        features_df = pd.read_csv(features_path)
        df = pd.read_csv(transcation_path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df['date'] = df['Timestamp'].dt.date
        df['hour'] = df['Timestamp'].dt.hour

        accounts = features_df['Account'].unique().tolist()
        node_mapping = {acc: idx for idx, acc in enumerate(accounts)}

        # ----------------------------
        # 2. 构造边数据
        # 有向图版本：根据 (From Account, To Account) 分组（无论交易次数多少，只生成一条边）
        directed_groups = df.groupby(['Account', 'Account 1'])
        edge_data_directed = []

        for (src_acc, dst_acc), group in directed_groups:
            count = len(group)
            # 交易金额：这里以发出金额累加为例，若金额字段有不同逻辑请自行调整
            amount = group['Amount Paid'].sum()
            # 交易间隔：如果只有一笔交易，则设置为 0，否则计算相邻交易时间差的平均值（单位：秒）
            if count > 1:
                timestamps = group['Timestamp'].sort_values()
                intervals = timestamps.diff().dropna().dt.total_seconds()
                avg_interval = intervals.mean()
            else:
                avg_interval = 0.0

            # 如果参与的账户未出现在节点映射中，则跳过（也可以考虑添加）
            if src_acc not in node_mapping or dst_acc not in node_mapping:
                continue

            edge_data_directed.append({
                'src': node_mapping[src_acc],
                'dst': node_mapping[dst_acc],
                'count': count,
                'amount': amount,
                'interval': avg_interval
            })


        G_directed = nx.DiGraph()
        #features = features_df.drop(columns=['is_laundering'])
        # 添加节点：使用 node_mapping 中的映射，并把对应 df_features 中的属性加入节点属性
        # 注意：这里假设 df_features 的 'From Account' 列作为唯一标识
        for idx, row in features_df.iterrows():
            account = row['Account']
            if account in node_mapping:  # 只有存在于映射中的账户才添加
                node_id = node_mapping[account]
                # 转换行数据为字典作为节点属性
                G_directed.add_node(node_id, **row.to_dict())

        # 添加边（有向）
        for edge in edge_data_directed:
            G_directed.add_edge(edge['src'], edge['dst'],
                                count=edge['count'], amount=edge['amount'], interval=edge['interval'])


        import pickle
        with open(nx_graph_path, "wb") as f:
            pickle.dump(G_directed, f)



#将features_df是nan替换为0
        features_df = features_df.fillna(0)

        x = torch.tensor(features_df.iloc[:,1:-1].values, dtype=torch.float)

        y = torch.tensor(features_df['is_laundering'].values, dtype=torch.long)

        #检查y是否有nan
        if torch.isnan(x).any():
            raise ValueError("x contains nan")


        # 获取图G邻接矩阵的稀疏表示
        adj = nx.to_scipy_sparse_array(G_directed).tocoo()

        # 获取非零元素行索引
        row = torch.from_numpy(adj.row.astype(np.int64)).to(torch.long)
        # 获取非零元素列索引
        col = torch.from_numpy(adj.col.astype(np.int64)).to(torch.long)

        # 将行和列进行拼接，shape变为[2, num_edges], 包含两个列表，第一个是row, 第二个是col
        edge_index = torch.stack([row, col], dim=0)

        th_G = Data(x=x, edge_index=edge_index, y=y)

        #保存data
        with open(th_graph_path, "wb") as f:
            pickle.dump(th_G, f)

        return "图构建完毕，当前图节点数："+ str(G_directed.number_of_nodes())+ "边数："+ str(G_directed.number_of_edges()) +"存储于路径：" + nx_graph_path +'pyg图存储于路径：'+ th_graph_path


if __name__ == '__main__':
    print(calculate_features("1Kvertices-100Kedges/LI-Small_Trans.csv",'data/Li_features.csv'))
