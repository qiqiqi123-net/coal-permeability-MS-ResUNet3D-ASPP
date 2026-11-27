# -*- coding: utf-8 -*-
"""
单一分组 Excel 输入：实际值 vs 预测值
输出：
1) 误差指标（RMSE/MAE/MAPE/R2/A20）
2) 复合图：散点 + (X/Y轴)堆积直方图 + KDE密度曲线
3) 将指标写回 Excel 的 [结果汇总] Sheet
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==============================
# 用户配置：Excel 路径和列名关键字
# ==============================
# ⚠️ 修改为你的 Excel 路径（必须包含文件名和 .xlsx 扩展名）
FILE_PATH = r"C:\Users\13790\Desktop\预测精度\2.xlsx"

# 允许的列名关键字（自动匹配，忽略大小写）
ACTUAL_KEYS = ["真实", "actual", "y_true", "target"]
PRED_KEYS   = ["预测", "pred", "y_pred", "estimate"]

# 图像保存文件名
FIG_OUT = os.path.join(os.path.dirname(FILE_PATH), "joint_hist_kde.png")

# ==============================
# 读取 Excel 并识别列
# ==============================
df = pd.read_excel(FILE_PATH)

def _find_col(cols, keys):
    cols_lower = [str(c).lower() for c in cols]
    for i, name in enumerate(cols_lower):
        if any(k in name for k in keys):
            return cols[i]
    return None

x_col = _find_col(df.columns, ACTUAL_KEYS)    # 真实值列
y_col = _find_col(df.columns, PRED_KEYS)      # 预测值列
if x_col is None or y_col is None:
    raise ValueError(
        f"无法自动识别列名，请确认 Excel 至少包含两列：真实值与预测值。\n"
        f"示例列名：'真实渗透率(mD)'、'预测渗透率(mD)'，或包含 {ACTUAL_KEYS} / {PRED_KEYS} 关键字。"
    )

data = df[[x_col, y_col]].copy().dropna()
data = data.rename(columns={x_col: "Actual", y_col: "Pred"})

# ==============================
# 计算误差指标
# ==============================
y_true = data["Actual"].to_numpy().astype(float)
y_pred = data["Pred"].to_numpy().astype(float)

rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
mae  = float(mean_absolute_error(y_true, y_pred))

# MAPE：对真实值为0的样本做保护（忽略），避免除零
nonzero_mask = y_true != 0
if nonzero_mask.sum() > 0:
    mape = float(np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100)
else:
    mape = float("nan")

r2   = float(r2_score(y_true, y_pred))
a20  = float(np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask]) <= 0.2) * 100) if nonzero_mask.sum() > 0 else float("nan")

# 将指标写回 Excel（新增或替换 “结果汇总” sheet）
summary = pd.DataFrame({
    "指标": ["RMSE", "MAE", "MAPE(%)", "R²", "A20(%)"],
    "值":   [rmse,   mae,   mape,       r2,   a20]
})
with pd.ExcelWriter(FILE_PATH, mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
    summary.to_excel(writer, index=False, sheet_name="结果汇总")

print("======= 模型预测误差指标 =======")
print(f"RMSE = {rmse:.6f}")
print(f"MAE  = {mae:.6f}")
print(f"MAPE = {mape:.2f}%")
print(f"R²   = {r2:.4f}")
print(f"A20  = {a20:.2f}%")
print(f"✅ 已写入 Excel -> [结果汇总] sheet")

# ==============================
# 复合图：散点 + 堆积直方图 + KDE 密度（version == 5）
# ==============================
# 单一分组：构造 group_data_list 仅一个分组
group_data_list = [
    ("All", data, "#1f77b4")  # 颜色可自定义
]

# 创建布局：上方直方图、右侧直方图、中间散点
fig = plt.figure(figsize=(9, 9))
# 布局参数
left, width = 0.10, 0.65
bottom, height = 0.10, 0.65
spacing = 0.02

rect_scatter = [left, bottom, width, height]
rect_histx   = [left, bottom + height + spacing, width, 0.20]
rect_histy   = [left + width + spacing, bottom, 0.20, height]

ax_scatter = fig.add_axes(rect_scatter)
ax_histx   = fig.add_axes(rect_histx, sharex=ax_scatter)
ax_histy   = fig.add_axes(rect_histy, sharey=ax_scatter)

# 散点
for group, gdf, color in group_data_list:
    ax_scatter.scatter(gdf["Actual"], gdf["Pred"], s=20, alpha=0.7, label=group, color=color, edgecolor="white", linewidth=0.3)

ax_scatter.set_xlabel("Actual")
ax_scatter.set_ylabel("Predicted")
ax_scatter.grid(True, linestyle=":", alpha=0.3)

# 画 y=x 参考线
lims_min = min(ax_scatter.get_xlim()[0], ax_scatter.get_ylim()[0])
lims_max = max(ax_scatter.get_xlim()[1], ax_scatter.get_ylim()[1])
ax_scatter.plot([lims_min, lims_max], [lims_min, lims_max], color="gray", linestyle="--", linewidth=1, alpha=0.7)

# 直方图 + KDE
bins = 25

# 使用散点的范围设置直方图边界
x_min, x_max = ax_scatter.get_xlim()
y_min, y_max = ax_scatter.get_ylim()
x_bins = np.linspace(x_min, x_max, bins + 1)
y_bins = np.linspace(y_min, y_max, bins + 1)

x_hist_data = []
y_hist_data = []

# 计算分组直方图频数
for group, gdf, color in group_data_list:
    x_counts, _ = np.histogram(gdf["Actual"], bins=x_bins)
    x_hist_data.append((x_counts, color, group))
    y_counts, _ = np.histogram(gdf["Pred"], bins=y_bins)
    y_hist_data.append((y_counts, color, group))

# 上方 X 轴堆积直方图
x_bin_centers = (x_bins[:-1] + x_bins[1:]) / 2
x_bin_width = x_bins[1] - x_bins[0]
x_bottom = np.zeros(len(x_bin_centers))
for x_counts, color, group in x_hist_data:
    ax_histx.bar(x_bin_centers, x_counts, width=x_bin_width,
                 bottom=x_bottom, color=color, alpha=0.6,
                 edgecolor='white', linewidth=0.5)
    x_bottom += x_counts

# 右侧 Y 轴堆积直方图
y_bin_centers = (y_bins[:-1] + y_bins[1:]) / 2
y_bin_width = y_bins[1] - y_bins[0]
y_bottom = np.zeros(len(y_bin_centers))
for y_counts, color, group in y_hist_data:
    ax_histy.barh(y_bin_centers, y_counts, height=y_bin_width,
                  left=y_bottom, color=color, alpha=0.6,
                  edgecolor='white', linewidth=0.5)
    y_bottom += y_counts

# 统一频率轴范围
x_total_counts = np.sum([x_counts for x_counts, _, _ in x_hist_data], axis=0)
y_total_counts = np.sum([y_counts for y_counts, _, _ in y_hist_data], axis=0)
max_x_freq = np.max(x_total_counts) if len(x_total_counts) > 0 else 1
max_y_freq = np.max(y_total_counts) if len(y_total_counts) > 0 else 1
unified_max_freq = max(max_x_freq, max_y_freq) * 1.1

ax_histx.set_ylim(0, unified_max_freq)
ax_histy.set_xlim(0, unified_max_freq)

# KDE 密度曲线：用次坐标轴（独立于频率）
ax_density_x = ax_histx.twinx()
ax_density_y = ax_histy.twiny()

all_x_densities = []
all_y_densities = []

# 生成 x/y 方向 KDE
x_plot = np.linspace(x_min, x_max, 200)
y_plot = np.linspace(y_min, y_max, 200)

for group, gdf, color in group_data_list:
    # 仅当样本数 >= 2 且方差>0 时才进行 KDE
    x_vals = gdf["Actual"].to_numpy()
    y_vals = gdf["Pred"].to_numpy()
    if len(x_vals) >= 2 and np.std(x_vals) > 0:
        x_kde = gaussian_kde(x_vals)
        x_density = x_kde(x_plot)
    else:
        x_density = np.zeros_like(x_plot)

    if len(y_vals) >= 2 and np.std(y_vals) > 0:
        y_kde = gaussian_kde(y_vals)
        y_density = y_kde(y_plot)
    else:
        y_density = np.zeros_like(y_plot)

    all_x_densities.append((x_density, color, group))
    all_y_densities.append((y_density, color, group))

# 统一密度坐标范围
max_x_density = max([d.max() if len(d) else 0 for d, _, _ in all_x_densities]) if all_x_densities else 1
max_y_density = max([d.max() if len(d) else 0 for d, _, _ in all_y_densities]) if all_y_densities else 1
unified_max_density = max(max_x_density, max_y_density) * 1.1

# 绘制密度曲线
for (x_density, color, group), (y_density, _, _) in zip(all_x_densities, all_y_densities):
    ax_density_x.plot(x_plot, x_density, color=color, linewidth=1, alpha=0.9, linestyle='--')
    ax_density_x.fill_between(x_plot, x_density, alpha=0.20, color=color)

    ax_density_y.plot(y_density, y_plot, color=color, linewidth=1, alpha=0.9, linestyle='--')
    ax_density_y.fill_betweenx(y_plot, y_density, alpha=0.15, color=color)

ax_density_x.set_ylim(0, unified_max_density)
ax_density_y.set_xlim(0, unified_max_density)
ax_density_x.set_yticks([])
ax_density_y.set_xticks([])
for spine in ax_density_x.spines.values():
    spine.set_visible(False)
for spine in ax_density_y.spines.values():
    spine.set_visible(False)

# 样式微调
plt.setp(ax_histx.get_xticklabels(), visible=False)
plt.setp(ax_histy.get_yticklabels(), visible=False)
ax_histx.grid(True, linestyle=":", alpha=0.2)
ax_histy.grid(True, linestyle=":", alpha=0.2)
ax_scatter.legend(loc="best")

fig.suptitle("Joint: Scatter + Stacked Hist + KDE (Single Group)", y=0.98, fontsize=12)
plt.savefig(FIG_OUT, dpi=180, bbox_inches="tight")
plt.show()

print(f"✅ 图像已保存：{FIG_OUT}")

