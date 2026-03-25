import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ─── THEME ────────────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
ACCENT1 = "#58a6ff"   # blue
ACCENT2 = "#f78166"   # coral
ACCENT3 = "#3fb950"   # green
ACCENT4 = "#d2a8ff"   # purple
MUTED   = "#8b949e"
WHITE   = "#e6edf3"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    MUTED,
    "axes.labelcolor":   WHITE,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        WHITE,
    "grid.color":        "#21262d",
    "grid.linewidth":    0.6,
    "font.family":       "monospace",
})

# ─── SYNTHETIC DATASET ────────────────────────────────────────────────────────
np.random.seed(42)
n = 200
experience = np.random.uniform(0, 15, n)
salary = 35_000 + 5_200 * experience + np.random.normal(0, 7_000, n)

# Inject outliers to make box plot interesting
salary[[10, 55, 120]] = [200_000, 5_000, 180_000]

df = pd.DataFrame({
    "Experience_Years": experience.round(1),
    "Annual_Salary":    salary.round(0)
})

print("=" * 50)
print("        DATASET OVERVIEW")
print("=" * 50)
print(df.head(10).to_string())
print(f"\nShape: {df.shape}")

# ─── DESCRIPTIVE STATISTICS ───────────────────────────────────────────────────
sal = df["Annual_Salary"]

mean_val   = sal.mean()
median_val = sal.median()
mode_val   = float(stats.mode(sal.round(-3))[0])   # rounded to nearest 1000
std_val    = sal.std()
skew_val   = sal.skew()
kurt_val   = sal.kurtosis()
var_val    = sal.var()
q1         = sal.quantile(0.25)
q3         = sal.quantile(0.75)
iqr_val    = q3 - q1

print("\n" + "=" * 50)
print("     DESCRIPTIVE STATISTICS")
print("=" * 50)
print(f"  Mean        : ${mean_val:>12,.2f}")
print(f"  Median      : ${median_val:>12,.2f}")
print(f"  Mode        : ${mode_val:>12,.2f}")
print(f"  Std Dev     : ${std_val:>12,.2f}")
print(f"  Variance    : ${var_val:>12,.2f}")
print(f"  Skewness    : {skew_val:>13.4f}")
print(f"  Kurtosis    : {kurt_val:>13.4f}")
print(f"  Q1          : ${q1:>12,.2f}")
print(f"  Q3          : ${q3:>12,.2f}")
print(f"  IQR         : ${iqr_val:>12,.2f}")
print(f"  Min         : ${sal.min():>12,.2f}")
print(f"  Max         : ${sal.max():>12,.2f}")

# ─── PANDAS DESCRIBE ──────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("     PANDAS .describe()")
print("=" * 50)
print(df.describe().to_string())

# ─── CORRELATION ──────────────────────────────────────────────────────────────
df2 = df.copy()
df2["Exp_Squared"] = df2["Experience_Years"] ** 2
df2["Log_Salary"]  = np.log(df2["Annual_Salary"].clip(lower=1))

print("\n" + "=" * 50)
print("     CORRELATION MATRIX")
print("=" * 50)
print(df2.corr().round(4).to_string())

# ─── LINEAR REGRESSION ────────────────────────────────────────────────────────
X = df[["Experience_Years"]]
y = df["Annual_Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred    = model.predict(X_test)
r2        = r2_score(y_test, y_pred)
rmse      = np.sqrt(mean_squared_error(y_test, y_pred))
residuals = y_test.values - y_pred

line_x = np.linspace(0, 15, 300).reshape(-1, 1)
line_y = model.predict(line_x)

print("\n" + "=" * 50)
print("     LINEAR REGRESSION RESULTS")
print("=" * 50)
print(f"  Equation    : Salary = {model.coef_[0]:,.2f} × Experience + {model.intercept_:,.2f}")
print(f"  R² Score    : {r2:.4f}")
print(f"  RMSE        : ${rmse:,.2f}")
print(f"  Slope       : ${model.coef_[0]:,.2f} per year")
print(f"  Intercept   : ${model.intercept_:,.2f}")
print(f"  Train size  : {len(X_train)}")
print(f"  Test size   : {len(X_test)}")

# ─── NUMPY OPERATIONS ─────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("     NUMPY OPERATIONS")
print("=" * 50)
arr = df["Annual_Salary"].values
print(f"  np.mean()   : ${np.mean(arr):>12,.2f}")
print(f"  np.median() : ${np.median(arr):>12,.2f}")
print(f"  np.std()    : ${np.std(arr):>12,.2f}")
print(f"  np.var()    : ${np.var(arr):>12,.2f}")
print(f"  np.min()    : ${np.min(arr):>12,.2f}")
print(f"  np.max()    : ${np.max(arr):>12,.2f}")
print(f"  np.percentile(25) : ${np.percentile(arr, 25):>10,.2f}")
print(f"  np.percentile(75) : ${np.percentile(arr, 75):>10,.2f}")

# ─── FIGURE ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13), facecolor=BG)
fig.suptitle(
    "DATA SCIENCE PROJECT  ·  Salary vs Experience Analysis",
    fontsize=17, fontweight="bold", color=WHITE, y=0.98,
    fontfamily="monospace"
)

gs = gridspec.GridSpec(
    3, 3, figure=fig,
    hspace=0.42, wspace=0.32,
    left=0.06, right=0.97, top=0.93, bottom=0.06
)

def styled_ax(ax, title):
    ax.set_title(title, fontsize=10, color=ACCENT1, pad=8, fontweight="bold")
    ax.grid(True, alpha=0.4)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

# ── 1. Scatter + Regression ──────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.scatter(
    df["Experience_Years"], df["Annual_Salary"],
    c=df["Annual_Salary"], cmap="cool",
    alpha=0.7, s=28, linewidths=0, zorder=3
)
ax1.plot(
    line_x, line_y, color=ACCENT2, lw=2.5,
    label=f"y = {model.coef_[0]:,.0f}x + {model.intercept_:,.0f}"
)
ax1.axhline(mean_val,   color=ACCENT3, ls="--", lw=1.4, label=f"Mean   ${mean_val:,.0f}")
ax1.axhline(median_val, color=ACCENT4, ls=":",  lw=1.4, label=f"Median ${median_val:,.0f}")
ax1.set_xlabel("Experience (years)")
ax1.set_ylabel("Annual Salary ($)")
ax1.legend(fontsize=8, framealpha=0.2, loc="upper left")
styled_ax(ax1, "① Scatter Plot + Linear Regression + Central Tendency")

# ── 2. Stats Card ─────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.axis("off")
stats_text = (
    f"{'DESCRIPTIVE STATISTICS':^28}\n"
    f"{'─'*28}\n"
    f"  Mean       ${mean_val:>10,.0f}\n"
    f"  Median     ${median_val:>10,.0f}\n"
    f"  Mode       ${mode_val:>10,.0f}\n"
    f"  Std Dev    ${std_val:>10,.0f}\n"
    f"  Skewness   {skew_val:>12.3f}\n"
    f"  Kurtosis   {kurt_val:>12.3f}\n"
    f"{'─'*28}\n"
    f"  Samples    {n:>12,d}\n"
    f"\n"
    f"{'REGRESSION METRICS':^28}\n"
    f"{'─'*28}\n"
    f"  R²         {r2:>12.4f}\n"
    f"  RMSE       ${rmse:>10,.0f}\n"
    f"  Slope      ${model.coef_[0]:>10,.0f}/yr\n"
    f"  Intercept  ${model.intercept_:>10,.0f}\n"
)
ax2.text(
    0.05, 0.95, stats_text,
    transform=ax2.transAxes,
    fontsize=8.5, va="top", ha="left", color=WHITE,
    fontfamily="monospace",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#1c2128",
              edgecolor=ACCENT1, alpha=0.9)
)
ax2.set_title("② Stats Summary", fontsize=10, color=ACCENT1, pad=8, fontweight="bold")

# ── 3. Histogram ──────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
counts, bins, patches = ax3.hist(
    df["Annual_Salary"], bins=25,
    color=ACCENT1, alpha=0.75, edgecolor=BG
)
norm = plt.Normalize(counts.min(), counts.max())
for c, p in zip(counts, patches):
    p.set_facecolor(plt.cm.cool(norm(c)))
ax3.axvline(mean_val,   color=ACCENT3, lw=2, label="Mean")
ax3.axvline(median_val, color=ACCENT4, lw=2, label="Median")
ax3.axvline(mode_val,   color=ACCENT2, lw=2, label="Mode")
ax3.legend(fontsize=7, framealpha=0.2)
ax3.set_xlabel("Salary ($)")
ax3.set_ylabel("Frequency")
styled_ax(ax3, "③ Salary Distribution (Histogram)")

# ── 4. Residuals ──────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.scatter(y_pred, residuals, color=ACCENT2, alpha=0.6, s=22, zorder=3)
ax4.axhline(0, color=WHITE, lw=1.2, ls="--")
ax4.set_xlabel("Predicted Salary ($)")
ax4.set_ylabel("Residuals ($)")
styled_ax(ax4, "④ Residual Plot")

# ── 5. Box Plot ───────────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.boxplot(
    df["Annual_Salary"], patch_artist=True, vert=True,
    medianprops=dict(color=ACCENT2, lw=2),
    boxprops=dict(facecolor="#1c2128", edgecolor=ACCENT1),
    whiskerprops=dict(color=MUTED),
    capprops=dict(color=ACCENT1),
    flierprops=dict(marker='o', color=ACCENT4, alpha=0.5, markersize=4)
)
ax5.set_ylabel("Annual Salary ($)")
ax5.set_xticks([])
styled_ax(ax5, "⑤ Box Plot (Outlier Detection)")

# ── 6. Actual vs Predicted ────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 0])
ax6.scatter(y_test, y_pred, color=ACCENT3, alpha=0.6, s=22, zorder=3)
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
ax6.plot([mn, mx], [mn, mx], color=ACCENT2, lw=1.5, ls="--", label="Perfect fit")
ax6.set_xlabel("Actual Salary ($)")
ax6.set_ylabel("Predicted Salary ($)")
ax6.legend(fontsize=7, framealpha=0.2)
styled_ax(ax6, "⑥ Actual vs Predicted")

# ── 7. Correlation Heatmap ────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 1])
corr = df2.corr()
ax7.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
labels = corr.columns.tolist()
ax7.set_xticks(range(len(labels))); ax7.set_yticks(range(len(labels)))
ax7.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
ax7.set_yticklabels(labels, fontsize=7)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax7.text(
            j, i, f"{corr.iloc[i, j]:.2f}",
            ha="center", va="center", fontsize=7,
            color="white" if abs(corr.iloc[i, j]) > 0.5 else MUTED
        )
styled_ax(ax7, "⑦ Correlation Heatmap")

# ── 8. CDF ────────────────────────────────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
sorted_sal = np.sort(df["Annual_Salary"])
cdf = np.arange(1, n + 1) / n
ax8.plot(sorted_sal, cdf, color=ACCENT1, lw=2)
ax8.axvline(mean_val,   color=ACCENT3, lw=1.5, ls="--", label="Mean")
ax8.axvline(median_val, color=ACCENT4, lw=1.5, ls=":",  label="Median")
ax8.set_xlabel("Salary ($)")
ax8.set_ylabel("Cumulative Probability")
ax8.legend(fontsize=7, framealpha=0.2)
styled_ax(ax8, "⑧ Cumulative Distribution Function")

# ─── SAVE ─────────────────────────────────────────────────────────────────────
out = "data_science_project.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
print(f"\nChart saved → {out}")
plt.show()
