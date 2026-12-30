import matplotlib.pyplot as plt
import numpy as np

# Data
iterations = [1, 2, 5, 10]
precision = [99.50, 98.64, 97.28, 97.04]
recall = [58.08, 60.19, 64.19, 64.20]
f1_score = [62.24, 68.70, 72.01, 72.07]
auc = [85.59, 90.06, 94.77, 94.90]

# 创建图形
plt.figure(figsize=(10, 6))

# 绘制四条折线
plt.plot(iterations, precision, marker='o', linewidth=2, label='Precision')
plt.plot(iterations, recall, marker='s', linewidth=2, label='Recall')
plt.plot(iterations, f1_score, marker='^', linewidth=2, label='F1-score')
plt.plot(iterations, auc, marker='d', linewidth=2, label='AUC')

# 添加标题和标签
plt.title('迭代次数对特征有效性的影响', fontsize=14)
plt.xlabel('迭代次数 (e)', fontsize=12)
plt.ylabel('指标值 (%)', fontsize=12)

# 设置x轴刻度
plt.xticks(iterations)

# 添加网格线
plt.grid(True, linestyle='--', alpha=0.7)

# 添加图例
plt.legend(loc='best', fontsize=12)

# 保存图像
plt.savefig('feature_effectiveness.png', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
