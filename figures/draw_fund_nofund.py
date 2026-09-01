import pickle
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import scienceplots

# 设置学术风格样式
plt.style.use(['nature', 'ieee', 'no-latex'])
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['xtick.labelsize'] = 7
plt.rcParams['ytick.labelsize'] = 7
plt.rcParams['legend.fontsize'] = 7

# 读取数据
with open('../data/6_draw_subjects.pkl', 'rb') as f:
    data = pickle.load(f)

# 定义学科列表（按照您的数据）
# subjects = ['Mathematics', 'Physics', 'Computer science', 'Engineering',
#             'Medicine', 'Chemistry', 'Environmental science']
subjects = ['Mathematics', 'Physics', 'Computer science',
            'Medicine', 'Chemistry', 'Environmental science']
# 年份范围
years = list(data.keys())
years.sort()

# 定义颜色方案
fund_color = '#2C3E50'  # 深蓝色
nofund_color = '#E74C3C'  # 红色

# 创建图形 - 1行7列，每个子图一个学科
fig, axes = plt.subplots(2, 3, figsize=(10, 7), dpi=300,
                         sharex=True, sharey=False)
axes = axes.flatten()

# 绘制每个学科的子图
for idx, subject in enumerate(subjects):
    ax = axes[idx]

    # 提取数据
    fund_avgs = []
    nofund_avgs = []

    for year in years:
        fund_data = data[year]['fund'][subject]
        nofund_data = data[year]['nofund'][subject]

        # 计算平均值
        fund_avg = fund_data['average']
        nofund_avg = nofund_data['average']

        fund_avgs.append(fund_avg)
        nofund_avgs.append(nofund_avg)

    # 绘制fund数据的折线图
    ax.plot(
        years, fund_avgs,
        linewidth=1.5, color=fund_color,
        marker='o', markersize=3.5, markeredgewidth=0.6,
        markerfacecolor=fund_color, markeredgecolor='white',
        alpha=0.9, label='Fund'
    )

    # 绘制nofund数据的折线图
    ax.plot(
        years, nofund_avgs,
        linewidth=1.5, color=nofund_color,
        marker='s', markersize=3.5, markeredgewidth=0.6,
        markerfacecolor=nofund_color, markeredgecolor='white',
        alpha=0.9, label='No Fund'
    )

    # 设置子图标题
    ax.set_title(subject, fontsize=9, pad=4)

    # 设置网格
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)

    # 设置刻度参数
    ax.tick_params(axis='both', which='major', direction='in', length=3, width=0.5)
    ax.tick_params(axis='x', rotation=0)

    # 设置x轴刻度
    ax.set_xticks(years)

    # 设置y轴范围自适应
    local_max = max(max(fund_avgs), max(nofund_avgs))
    ax.set_ylim(0, local_max * 1.15)

    # 为每个子图添加单独的图例
    ax.legend(loc='upper right', fontsize=6, frameon=True,
              framealpha=0.9, edgecolor='gray', fancybox=False)

    # 添加边框
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

# 为所有子图添加统一的x轴标签
for ax in axes:
    ax.set_xlabel('Year', fontsize=8, labelpad=3)

# 为第一个子图添加y轴标签
axes[0].set_ylabel('Average Citation', fontsize=8, labelpad=3)

# 全局标题（论文版不带标题，如需可取消注释）
# fig.suptitle('Average Citations by Subject and Funding Status (2017-2024)',
#              fontsize=10, fontweight='bold', y=1.05)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('fund_and_nofund.png', dpi=300, bbox_inches='tight')
plt.savefig('fund_and_nofund.pdf', dpi=300, bbox_inches='tight')
plt.show()