import matplotlib.pyplot as plt
import numpy as np

# Data from the table
e_values = [1, 2, 5, 10]
precision = [99.50, 98.64, 97.28, 97.04]
recall = [58.08, 60.19, 64.19, 64.20]
f1_score = [62.24, 68.70, 72.01, 72.07]
auc = [85.59, 90.06, 94.77, 94.90]

# Create figure and axis
plt.figure(figsize=(9, 5))

# Plot lines with different colors and markers
plt.plot(e_values, precision, marker='o', linewidth=2, color='#1f77b4', label='Precision')
plt.plot(e_values, recall, marker='s', linewidth=2, color='#ff7f0e', label='Recall')
plt.plot(e_values, f1_score, marker='^', linewidth=2, color='#2ca02c', label='F1-score')
plt.plot(e_values, auc, marker='d', linewidth=2, color='#d62728', label='AUC')

# Set x-axis ticks and labels
plt.xticks(e_values, [f'e = {e}' for e in e_values], fontsize=16)
plt.yticks(fontsize=16)
# Set y-axis range to start from a reasonable value
plt.ylim(50, 105)

# Add grid for better readability
plt.grid(True, linestyle='--', alpha=0.7)

# Add labels and title
plt.xlabel('Number of Iterations', fontsize=16)
plt.ylabel('Metric Value (%)', fontsize=16)
# plt.title('Impact of Iterations on Feature Effectiveness', fontsize=20)

# Add legend - moved to outside right
plt.legend(fontsize=16, loc='center left', bbox_to_anchor=(1.02, 0.5))

# Adjust layout
plt.tight_layout()

# Add a subtle background color for better aesthetics
plt.gca().set_facecolor('#f8f9fa')

# Save the figure
plt.savefig('feature_effectiveness_chart.png', dpi=300, bbox_inches='tight')

# Show the plot
plt.show()

print("Chart has been created and saved as 'feature_effectiveness_chart.png'")
