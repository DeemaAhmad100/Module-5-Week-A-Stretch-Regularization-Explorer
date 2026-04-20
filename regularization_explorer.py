import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Suppress sklearn deprecation warnings for penalty parameter
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Load the dataset
df = pd.read_csv("data/telecom_churn.csv")

print("Data loaded successfully!")
print("Shape:", df.shape)
print("Churn rate:", df['churned'].mean().round(4))

# Select features
features = ["tenure", "monthly_charges", "total_charges",
            "num_support_calls", "senior_citizen",
            "has_partner", "has_dependents"]

X = df[features]
y = df["churned"]

# Standardize features so coefficient magnitudes are comparable
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Generate 20 C values from 0.001 to 100 using logspace
C_values = np.logspace(-3, 2, 20)

# Store coefficients for L1 and L2
coefs_l1 = []
coefs_l2 = []

for C in C_values:
    # L1 Regularization (Lasso)
    m1 = LogisticRegression(penalty='l1',
                            C=C,
                            solver='liblinear',
                            max_iter=1000,
                            random_state=42)
    m1.fit(X_scaled, y)
    coefs_l1.append(m1.coef_[0])

    # L2 Regularization (Ridge)
    m2 = LogisticRegression(penalty='l2',
                            C=C,
                            solver='liblinear',
                            max_iter=1000,
                            random_state=42)
    m2.fit(X_scaled, y)
    coefs_l2.append(m2.coef_[0])

coefs_l1 = np.array(coefs_l1)
coefs_l2 = np.array(coefs_l2)

# --- Identify which features are eliminated (zeroed) under L1 ---
# Walk C values from largest to smallest (increasing regularization strength)
# to find the order in which features get zeroed out
elimination_order = []
for idx in range(len(C_values) - 1, -1, -1):
    for i, feat in enumerate(features):
        if abs(coefs_l1[idx, i]) < 1e-10:
            if feat not in [e[0] for e in elimination_order]:
                elimination_order.append((feat, C_values[idx]))

print("\n--- L1 Feature Elimination Order (strongest regularization first) ---")
if elimination_order:
    for rank, (feat, c_val) in enumerate(elimination_order, 1):
        print(f"  {rank}. {feat} (zeroed at C <= {c_val:.4f})")
else:
    print("  No features were fully eliminated in this C range.")

# Features that remain non-zero across all C values
always_active = [f for f in features if f not in [e[0] for e in elimination_order]]
if always_active:
    print(f"\nFeatures never eliminated: {', '.join(always_active)}")

# --- Plotting ---
plt.style.use('seaborn-v0_8-whitegrid')
colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628', '#f781bf']
feature_labels = [f.replace('_', ' ').title() for f in features]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
fig.suptitle('Regularization Paths: L1 (Lasso) vs L2 (Ridge)',
             fontsize=16, fontweight='bold', y=0.98)

# L1 Plot (Lasso)
for i, feat in enumerate(feature_labels):
    ax1.plot(C_values, coefs_l1[:, i], label=feat, color=colors[i],
             linewidth=2.5, marker='o', markersize=3, alpha=0.9)

# Mark zero-crossing points with diamond markers on the zero line
for feat, c_val in elimination_order:
    i = features.index(feat)
    ax1.plot(c_val, 0, marker='D', color=colors[i], markersize=8,
             markeredgecolor='black', markeredgewidth=0.8, zorder=5)

# Build elimination order text box
elim_lines = ["Feature Elimination Order:"]
for rank, (feat, c_val) in enumerate(elimination_order, 1):
    i = features.index(feat)
    elim_lines.append(f"  {rank}. {feature_labels[i]}  (C ≤ {c_val:.3f})")
elim_text = "\n".join(elim_lines)
ax1.text(0.98, 0.02, elim_text, transform=ax1.transAxes,
         fontsize=8, fontfamily='monospace', verticalalignment='bottom',
         horizontalalignment='right',
         bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='grey',
                   alpha=0.92, lw=0.8))

ax1.set_xscale('log')
ax1.axhline(y=0, color='grey', linestyle='--', linewidth=1, alpha=0.6)
ax1.set_xlabel('C (Inverse of Regularization Strength)\n← Stronger  |  Weaker →',
               fontsize=11)
ax1.set_ylabel('Coefficient Value', fontsize=11)
ax1.set_title('L1 — Lasso  (drives coefficients to zero)', fontsize=12,
              fontweight='bold', pad=10)
ax1.legend(fontsize=9, loc='upper left', framealpha=0.9, edgecolor='grey')
ax1.tick_params(labelsize=10)

# L2 Plot (Ridge)
for i, feat in enumerate(feature_labels):
    ax2.plot(C_values, coefs_l2[:, i], label=feat, color=colors[i],
             linewidth=2.5, marker='s', markersize=3, alpha=0.9)

ax2.set_xscale('log')
ax2.axhline(y=0, color='grey', linestyle='--', linewidth=1, alpha=0.6)
ax2.set_xlabel('C (Inverse of Regularization Strength)\n← Stronger  |  Weaker →',
               fontsize=11)
ax2.set_title('L2 — Ridge  (shrinks but never zeroes)', fontsize=12,
              fontweight='bold', pad=10)
ax2.legend(fontsize=9, loc='lower right', framealpha=0.9, edgecolor='grey')
ax2.tick_params(labelsize=10)

plt.tight_layout()
plt.savefig('regularization_path.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nGraph saved successfully as 'regularization_path.png' with 150 DPI")