import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from abc import ABC, abstractmethod
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

import lightgbm as lgb
import pickle
from torch_geometric.transforms import RandomLinkSplit,RandomNodeSplit
# ------------------------------
# Base model interface. All models accept a prebuilt Data object.
# ------------------------------
import os

def save_model_file(model, name):
    os.makedirs("saved_models", exist_ok=True)

    # 1）GCN / GAT / GraphSAGE 这类 wrapper，有 model 属性
    if isinstance(model, (GCNModel, GATModel, SAGEModel)):
        torch.save(model.model.state_dict(), f"saved_models/{name}.pth")

    # 2）DOMINANT：没有 model，用三个子模块的 state_dict 单独保存
    elif isinstance(model, DOMINANTModel):
        torch.save(
            {
                "encoder1": model.encoder1.state_dict(),
                "encoder2": model.encoder2.state_dict(),
                "decoder": model.decoder.state_dict(),
            },
            f"saved_models/{name}.pth"
        )

    # 3）普通机器学习模型：保存底层的 sklearn / xgboost / lightgbm 模型
    else:
        with open(f"saved_models/{name}.pkl", "wb") as f:
            pickle.dump(model.model, f)

    print(f"[模型已保存] saved_models/{name}")


class BaseModel(ABC):
    @abstractmethod
    def train(self, data: Data) -> None:
        """训练模型，data包含 x, edge_index, y"""
        pass

    @abstractmethod
    def predict(self, data: Data) -> np.ndarray:
        """预测类别"""
        pass

    @abstractmethod
    def predict_proba(self, data: Data) -> np.ndarray:
        """预测概率"""
        pass

# ------------------------------
# 模型训练器：所有模型均接收预处理后的Data对象
# ------------------------------
class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.predictions = {}
        self.stacking_model = None

    def register_model(self, name: str, model: BaseModel) -> None:
        if not isinstance(model, BaseModel):
            raise TypeError(f"模型必须继承BaseModel类，当前类型: {type(model)}")
        self.models[name] = model

    def train_all(self, train_data: Data, test_data: Data):
        # 确保测试标签为numpy数组
        y_test = test_data.y.cpu().numpy() if torch.is_tensor(test_data.y) else test_data.y

        for name, model in self.models.items():
            print(f"[开始训练模型] {name}")
            model.train(train_data)

            # ⭐⭐⭐ 在这里保存模型
            save_model_file(model, name)

            # 推理
            y_pred = model.predict(test_data)
            y_proba = model.predict_proba(test_data)

            self.predictions[name] = {
                'predictions': y_pred,
                'probabilities': y_proba
            }

            self.results[name] = {
                'classification_report': classification_report(y_test, y_pred, output_dict=True),
                'roc_auc': roc_auc_score(y_test, y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba),
                'acc' : np.mean(y_pred == y_test)
            }
            #添加acc

        return self.results

    def get_predictions(self, name: str):
        if name not in self.predictions:
            raise KeyError(f"找不到模型 {name} 的预测结果")
        return self.predictions[name]

    def get_results(self, name: str):
        if name not in self.results:
            raise KeyError(f"找不到模型 {name} 的评估结果")
        return self.results[name]

    def _soft_voting(self, y_test, proba_list):
        avg_proba = np.mean(proba_list, axis=0)
        y_pred = (avg_proba >= 0.5).astype(int)

        self.results['soft_voting'] = {
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, avg_proba)
        }

    def _stacking(self, train_data, test_data, y_test, proba_list):
        X_train = train_data.x.cpu().numpy() if torch.is_tensor(train_data.x) else train_data.x
        y_train = train_data.y.cpu().numpy() if torch.is_tensor(train_data.y) else train_data.y
        X_test = np.column_stack(proba_list)

        self.stacking_model = LogisticRegression()
        self.stacking_model.fit(X_train, y_train)

        stack_proba = self.stacking_model.predict_proba(X_test)[:, 1]
        stack_pred = (stack_proba >= 0.5).astype(int)

        self.results['stacking'] = {
            'classification_report': classification_report(y_test, stack_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, stack_proba)
        }


    def ensemble_soft_voting(self, test_data: Data):
        """
        基于软投票的集成方法：对所有模型的预测概率取平均，
        然后根据 0.5 阈值得到最终预测，计算 classification_report 和 ROC AUC。
        """
        y_test = test_data.y.cpu().numpy() if torch.is_tensor(test_data.y) else test_data.y
        all_probas = []
        for name, preds in self.predictions.items():
            proba = preds['probabilities']  # shape: (n_samples, n_classes)
            # 对于二分类任务，取正类概率（第二列），否则取第一列
            if proba.shape[1] > 1:
                all_probas.append(proba[:, 1])
            else:
                all_probas.append(proba[:, 0])
        # 将各模型概率取均值
        avg_proba = np.mean(np.column_stack(all_probas), axis=1)
        ensemble_pred = (avg_proba >= 0.5).astype(int)

        report = classification_report(y_test, ensemble_pred, output_dict=True)
        try:
            auc_score = roc_auc_score(y_test, avg_proba)
        except Exception as e:
            auc_score = None

        result = {
            'classification_report': report,
            'roc_auc': auc_score
        }
        self.results['ensemble_soft_voting'] = result
        self.predictions['ensemble_soft_voting'] = {
            'predictions': ensemble_pred,
            'probabilities': avg_proba.reshape(-1, 1)
        }
        return result

    def ensemble_stacking(self, train_data: Data, test_data: Data, meta_classifier=None, thresholds=None):
        """
        基于 stacking 的集成方法：利用各模型在训练集上的预测概率作为特征，
        训练一个元分类器（默认使用 LogisticRegression），再在测试集上进行预测，
        最后在不同阈值下计算 classification_report 和 ROC AUC。

        参数:
            train_data (Data): 训练集数据
            test_data (Data): 测试集数据
            meta_classifier: 元分类器，默认为 LogisticRegression
            thresholds: 评估的阈值列表，默认为 [0.5]

        返回:
            results: 包含不同阈值下性能指标的字典
        """
        from sklearn.linear_model import LogisticRegression
        if meta_classifier is None:
            meta_classifier = LogisticRegression()

        # 收集各模型在训练集和测试集上的预测概率
        X_train_list = []
        X_test_list = []
        for name, model in self.models.items():
            proba_train = model.predict_proba(train_data)
            proba_test = model.predict_proba(test_data)
            if proba_train.shape[1] > 1:
                X_train_list.append(proba_train[:, 1])  # 取正类概率
                X_test_list.append(proba_test[:, 1])
            else:
                X_train_list.append(proba_train[:, 0])
                X_test_list.append(proba_test[:, 0])
        X_meta_train = np.column_stack(X_train_list)
        X_meta_test = np.column_stack(X_test_list)
        y_train = train_data.y.cpu().numpy() if torch.is_tensor(train_data.y) else train_data.y
        y_test = test_data.y.cpu().numpy() if torch.is_tensor(test_data.y) else test_data.y

        # 训练元分类器
        meta_classifier.fit(X_meta_train, y_train)
        meta_proba = meta_classifier.predict_proba(X_meta_test)
        positive_proba = meta_proba[:, 1] if meta_proba.shape[1] > 1 else meta_proba[:, 0]

        # 如果未提供阈值列表，默认使用 [0.5]
        if thresholds is None:
            thresholds = [0.5]

        # 在不同阈值下评估性能
        results = {}
        for threshold in thresholds:
            meta_pred = (positive_proba >= threshold).astype(int)
            report = classification_report(y_test, meta_pred, output_dict=True)
            try:
                auc_score = roc_auc_score(y_test, positive_proba)
            except Exception as e:
                auc_score = None

            results[threshold] = {
                'classification_report': report,
                'roc_auc': auc_score
            }

        # 保存结果
        self.results['ensemble_stacking'] = results
        self.predictions['ensemble_stacking'] = {
            'probabilities': meta_proba
        }
        return results

    def ensemble_average(self, test_data: Data):
        """
        基于平均集成的方式：对所有模型的硬预测标签取平均，
        同时利用平均值作为正类概率（即各模型投票的比例），
        然后根据 0.5 阈值得到最终预测，计算 classification_report 和 ROC AUC。
        """
        y_test = test_data.y.cpu().numpy() if torch.is_tensor(test_data.y) else test_data.y
        all_preds = []
        for name, preds in self.predictions.items():
            # 使用各模型的硬预测标签
            all_preds.append(preds['predictions'])
        all_preds = np.column_stack(all_preds)
        # 计算每个样本中1的比例作为正类概率
        avg_proba = np.mean(all_preds, axis=1)
        ensemble_pred = (avg_proba >= 0.5).astype(int)

        report = classification_report(y_test, ensemble_pred, output_dict=True)
        try:
            auc_score = roc_auc_score(y_test, avg_proba)
        except Exception as e:
            auc_score = None

        result = {
            'classification_report': report,
            'roc_auc': auc_score
        }
        self.results['ensemble_average'] = result
        self.predictions['ensemble_average'] = {
            'predictions': ensemble_pred,
            'probabilities': avg_proba.reshape(-1, 1)
        }
        return result

    def ensemble_hard_voting(self, test_data: Data):
        """
        基于硬投票的集成方法：对所有模型的预测标签进行多数投票，
        若票数相同则默认选择 0，
        同时利用各模型投票比例作为正类概率，计算 classification_report 和 ROC AUC。
        """
        y_test = test_data.y.cpu().numpy() if torch.is_tensor(test_data.y) else test_data.y
        all_preds = []
        for name, preds in self.predictions.items():
            all_preds.append(preds['predictions'])
        all_preds = np.column_stack(all_preds)
        # 对每个样本采用多数投票：若1的票数超过半数则预测为1，否则为0
        majority_vote = (np.sum(all_preds, axis=1) > (all_preds.shape[1] / 2)).astype(int)
        # 票数比例作为正类概率
        vote_proba = np.sum(all_preds, axis=1) / all_preds.shape[1]

        report = classification_report(y_test, majority_vote, output_dict=True)
        try:
            auc_score = roc_auc_score(y_test, vote_proba)
        except Exception as e:
            auc_score = None

        result = {
            'classification_report': report,
            'roc_auc': auc_score
        }
        self.results['ensemble_hard_voting'] = result
        self.predictions['ensemble_hard_voting'] = {
            'predictions': majority_vote,
            'probabilities': vote_proba.reshape(-1, 1)
        }
        return result

# ------------------------------
# 传统机器学习模型（传入Data对象，内部转换为numpy格式）
# ------------------------------
class XGBoostModel(BaseModel):
    def __init__(self, **params):
        self.model = XGBClassifier(**params)

    def train(self, data: Data) -> None:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        y = data.y.cpu().numpy() if torch.is_tensor(data.y) else data.y
        self.model.fit(X, y)

    def predict(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict(X)

    def predict_proba(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict_proba(X)

class SVMModel(BaseModel):
    def __init__(self, kernel: str = 'rbf', C: float = 1.0, gamma: str = 'scale'):
        self.model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)

    def train(self, data: Data) -> None:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        y = data.y.cpu().numpy() if torch.is_tensor(data.y) else data.y
        self.model.fit(X, y)

    def predict(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict(X)

    def predict_proba(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict_proba(X)

class RandomForestModel(BaseModel):
    def __init__(self, n_estimators: int = 100, max_depth: int = None, random_state: int = 42):
        self.model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def train(self, data: Data) -> None:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        y = data.y.cpu().numpy() if torch.is_tensor(data.y) else data.y
        self.model.fit(X, y)

    def predict(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict(X)

    def predict_proba(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict_proba(X)

class LightGBMModel(BaseModel):
    def __init__(self, num_leaves: int = 31, learning_rate: float = 0.05, n_estimators: int = 100):
        self.model = lgb.LGBMClassifier(num_leaves=num_leaves, learning_rate=learning_rate, n_estimators=n_estimators)

    def train(self, data: Data) -> None:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        y = data.y.cpu().numpy() if torch.is_tensor(data.y) else data.y
        self.model.fit(X, y)

    def predict(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict(X)

    def predict_proba(self, data: Data) -> np.ndarray:
        X = data.x.cpu().numpy() if torch.is_tensor(data.x) else data.x
        return self.model.predict_proba(X)

# ------------------------------
# 图神经网络模型：直接使用预先准备好的Data对象，不再转换数据
# ------------------------------
class GCNModel(BaseModel):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # 使用 torch_geometric.nn.GCNConv 组成简单的GCN
        from torch_geometric.nn import GCNConv
        class GCNNet(nn.Module):
            def __init__(self, in_channels, hidden_channels, out_channels):
                super().__init__()
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, out_channels)
            def forward(self, x, edge_index):
                x = F.relu(self.conv1(x, edge_index))
                x = self.conv2(x, edge_index)
                return x
        self.model = GCNNet(in_channels, hidden_channels, out_channels).to(self.device)

    def train(self, data: Data) -> None:
        self.model.train()
        data = data.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        X = data.x  # 由模型选择入口按训练集统计量统一标准化
        class_weights = torch.tensor([0.2,0.8], dtype=torch.float, device=self.device)
        criterion = nn.CrossEntropyLoss(class_weights)
        for epoch in range(100):
            optimizer.zero_grad()
            out = self.model(X, data.edge_index)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()

    def predict(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
        return pred.cpu().numpy()

    def predict_proba(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            proba = torch.softmax(out, dim=1)
        return proba.cpu().numpy()

# ------------------------------
# 基于GAT的模型
# ------------------------------
from torch_geometric.nn import GATConv
class GATNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1)
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x

class GATModel(BaseModel):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, heads: int = 1):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = GATNet(in_channels, hidden_channels, out_channels, heads).to(self.device)

    def train(self, data: Data) -> None:
        self.model.train()
        data = data.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        class_weights = torch.tensor([0.2,0.8], dtype=torch.float, device=self.device)
        criterion = nn.CrossEntropyLoss(class_weights)
        for epoch in range(100):
            optimizer.zero_grad()
            out = self.model(data.x, data.edge_index)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()

    def predict(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
        return pred.cpu().numpy()

    def predict_proba(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            proba = torch.softmax(out, dim=1)
        return proba.cpu().numpy()

# ------------------------------
# 基于GraphSAGE的模型
# ------------------------------
from torch_geometric.nn import SAGEConv
class GraphSAGENet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x

class SAGEModel(BaseModel):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = GraphSAGENet(in_channels, hidden_channels, out_channels).to(self.device)

    def train(self, data: Data) -> None:
        self.model.train()
        data = data.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        class_weights = torch.tensor([0.2,0.8], dtype=torch.float, device=self.device)
        criterion = nn.CrossEntropyLoss(class_weights)
        for epoch in range(100):
            optimizer.zero_grad()
            out = self.model(data.x, data.edge_index)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()

    def predict(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
        return pred.cpu().numpy()

    def predict_proba(self, data: Data) -> np.ndarray:
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            proba = torch.softmax(out, dim=1)
        return proba.cpu().numpy()


class DOMINANTModel(BaseModel):
    def __init__(self, in_channels: int, hidden_channels: int, latent_channels: int):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        from torch_geometric.nn import GCNConv
        self.encoder1 = GCNConv(in_channels, hidden_channels)
        self.encoder2 = GCNConv(hidden_channels, latent_channels)
        self.decoder = nn.Linear(latent_channels, in_channels)
        self.encoder1 = self.encoder1.to(self.device)
        self.encoder2 = self.encoder2.to(self.device)
        self.decoder = self.decoder.to(self.device)

    def get_parameters(self):
        return list(self.encoder1.parameters()) + list(self.encoder2.parameters()) + list(self.decoder.parameters())

    def forward(self, x, edge_index):
        z = F.relu(self.encoder1(x, edge_index))
        z = self.encoder2(z, edge_index)
        x_hat = self.decoder(z)
        return x_hat, z

    def train(self, data: Data) -> None:
        self.encoder1.train()
        self.encoder2.train()
        self.decoder.train()
        data = data.to(self.device)
        optimizer = torch.optim.Adam(self.get_parameters(), lr=0.01)
        for epoch in range(100):
            optimizer.zero_grad()
            x_hat, _ = self.forward(data.x, data.edge_index)
            loss = F.mse_loss(x_hat, data.x)
            loss.backward()
            optimizer.step()

    def predict_proba(self, data: Data) -> np.ndarray:
        """
        使用重构误差作为异常分数，并归一化到[0,1]。
        输出一个二维数组，第一列全为0（正常概率为空），第二列为异常概率。
        """
        self.encoder1.eval()
        self.encoder2.eval()
        self.decoder.eval()
        data = data.to(self.device)
        with torch.no_grad():
            x_hat, _ = self.forward(data.x, data.edge_index)
            scores = torch.mean((data.x - x_hat) ** 2, dim=1)
            min_score = scores.min()
            max_score = scores.max()
            norm_scores = (scores - min_score) / (max_score - min_score + 1e-8)
        norm_scores = norm_scores.cpu().numpy().reshape(-1, 1)
        zeros = np.zeros_like(norm_scores)
        prob_array = np.hstack((zeros, norm_scores))
        return prob_array

    def predict(self, data: Data) -> np.ndarray:
        # 根据预测的异常概率，将异常概率最高的 1000 个节点标记为异常（1），其余为正常（0）
        proba = self.predict_proba(data)
        num_nodes = proba.shape[0]
        labels = np.zeros(num_nodes, dtype=int)
        if num_nodes >= 5000:
            topk = np.argpartition(proba[:, 1], -1000)[-1000:]
        else:
            topk = np.arange(num_nodes)
        labels[topk] = 1
        return labels

# ------------------------------
# 主函数：数据加载、划分以及模型训练
# ------------------------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def run_experiment(models_config, data_path):
    """
    运行实验，输入模型及超参数字典和图数据路径，
    加载数据、划分数据、注册模型、训练评估，并将预测概率保存到 CSV 文件中。

    返回：评估结果字典和 CSV 文件存储路径。
    """
    # 加载数据（pickle 文件中存储的应为 torch_geometric.data.Data 对象）
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    assert isinstance(data, Data), "data 必须是 torch_geometric.data.Data 类型"

    # 使用 RandomLinkSplit 划分数据
    transform = RandomLinkSplit(
        num_val=0.1, num_test=0.2,
        is_undirected=True,
        split_labels=True,
        add_negative_train_samples=False
    )
    train_data, _, test_data = transform(data)

    # 根据输入的模型超参数字典注册模型
    trainer = ModelTrainer()
    for name, config in models_config.items():
        ModelClass = config["class"]
        params = config["params"]
        # 如果是图神经网络模型，则自动传入 in_channels 参数
        instance = ModelClass(in_channels=data.x.shape[1], **params) if config["is_gnn"] else ModelClass(**params)
        trainer.register_model(name, instance)

    # 训练所有模型并评估
    results = trainer.train_all(train_data, test_data)

    # 保存各模型预测概率（统一取第二列，即异常或正类概率）
    prob_df = pd.DataFrame({model_name: preds['probabilities'][:, 1]
                             for model_name, preds in trainer.predictions.items()})
    output_path = "data/model_probabilities.csv"
    prob_df.to_csv(output_path, index=False)

    # 输出各模型评估结果
    for model_name, result in results.items():
        print(f"\n{model_name} 模型评估结果:")
        print(f"ROC AUC: {result['roc_auc']:.4f}, accresult",result['acc'])
        print("分类报告:")
        print(result['classification_report'])
        # for metric, value in result['classification_report'].items():
        #     if isinstance(value, dict):
        #         print(f"\n{metric}:")
        #         for k, v in value.items():
        #             print(f"  {k}: {v:.4f}")
        #     else:
        #         print(f"{metric}: {value:.4f}")
    print(f"\n模型预测概率已保存至: {output_path}")

    # ensemble_hard_voting_result = trainer.ensemble_hard_voting(test_data)
    # print(f"\nhard_voting 模型评估结果:")
    # print(f"ROC AUC: {ensemble_hard_voting_result['roc_auc']:.4f}")
    # print("分类报告:")
    # for metric, value in ensemble_hard_voting_result['classification_report'].items():
    #     if isinstance(value, dict):
    #         print(f"\n{metric}:")
    #         for k, v in value.items():
    #             print(f"  {k}: {v:.4f}")
    #     else:
    #         print(f"{metric}: {value:.4f}")

    # # 基于软投票的集成
    # ensemble_soft_result = trainer.ensemble_soft_voting(test_data)
    # print(f"\nSoft Voting Ensemble 模型评估结果:")
    # print(f"ROC AUC: {ensemble_soft_result['roc_auc']:.4f}")
    # print("分类报告:")
    # for metric, value in ensemble_soft_result['classification_report'].items():
    #     if isinstance(value, dict):
    #         print(f"\n{metric}:")
    #         for k, v in value.items():
    #             print(f"  {k}: {v:.4f}")
    #     else:
    #         print(f"{metric}: {value:.4f}")

    # ------------------------------
    # 基于 stacking 的集成




    # ensemble_avg_result = trainer.ensemble_average(test_data)
    # print(f"\navg 模型评估结果:")
    # print(f"ROC AUC: {ensemble_avg_result['roc_auc']:.4f}")
    # print("分类报告:")
    # for metric, value in ensemble_avg_result['classification_report'].items():
    #     if isinstance(value, dict):
    #         print(f"\n{metric}:")
    #         for k, v in value.items():
    #             print(f"  {k}: {v:.4f}")
    #     else:
    #         print(f"{metric}: {value:.4f}")

    thresholds = [0.01,0.05,0.1,0.2,0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # 定义阈值列表
    ensemble_stacking_result = trainer.ensemble_stacking(train_data, test_data, thresholds=thresholds)
    print(f"\nStacking Ensemble 模型在不同阈值下的评估结果:")
    for threshold, result in ensemble_stacking_result.items():
        print(f"\n阈值: {threshold}")
        print(f"ROC AUC: {result['roc_auc']:.4f}")
        print("分类报告:")
        for metric, value in result['classification_report'].items():
            if isinstance(value, dict):
                print(f"\n{metric}:")
                for k, v in value.items():
                    print(f"  {k}: {v:.4f}")
            else:
                print(f"{metric}: {value:.4f}")

    return results, output_path

def get_supported_models():
    """
    返回当前支持的模型及其默认超参数字典，
    可直接作为 run_experiment() 的模型和超参输入。
    """
    MODEL_CONFIG = {
    "xgboost": {
        "class": XGBoostModel,
        "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 5},
        "is_gnn": False
    },
    "xgboost_1": {
        "class": XGBoostModel,
        "params": {"n_estimators": 150, "learning_rate": 0.2, "max_depth": 6},
        "is_gnn": False
    },
     "svm": {
         "class": SVMModel,
         "params": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
         "is_gnn": False
     },
     "random_forest": {
         "class": RandomForestModel,
         "params": {"n_estimators": 100, "max_depth": 5, "random_state": 42},
         "is_gnn": False
     },
     "lightgbm": {
         "class": LightGBMModel,
         "params": {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 100},
         "is_gnn": False
     },
     "gcn": {
         "class": GCNModel,
         "params": {"hidden_channels": 64, "out_channels": 2},
         "is_gnn": True
     },
    "gat": {
        "class": GATModel,
        "params": {"hidden_channels": 64, "out_channels": 2, "heads": 2},
        "is_gnn": True
    },
     "graphsage": {
         "class": SAGEModel,
     "params": {"hidden_channels": 64, "out_channels": 2},
         "is_gnn": True
     },
     "dominant": {
         "class": DOMINANTModel,
         "params": {"hidden_channels": 64, "latent_channels": 32},
         "is_gnn": True
    }}

    return MODEL_CONFIG

if __name__ == '__main__':
    # 示例：直接使用默认超参和数据路径运行实验
    models_params = get_supported_models()
    data_path = "data/th_graph.pkl"
    run_experiment(models_params, data_path)
