"""Vẽ 7 hình dùng trong bài báo (paper/main.tex), bản tiếng Việt (_vi) và tiếng Anh (_en).

Nguyên tắc chung
----------------
  - Mỗi hình được vẽ đúng khổ in: FULL_WIDTH inch cho hình chèn với width=\\textwidth (khoảng 4,8 inch
    trong mẫu LNCS). Chữ 9 pt trong code in ra khoảng 7-7,5 pt, gần cỡ chữ chú thích của bài.
  - Font có chân DejaVu Serif (có đủ dấu tiếng Việt), dùng chung cho mọi hình.
  - Không đặt tiêu đề lớn trong hình: chú thích (caption) trong bài đã mô tả hình.
  - Bản _vi dùng dấu phẩy thập phân như văn bản tiếng Việt; bản _en dùng dấu chấm.
    Hai bản dùng chung một bộ số và một hàm vẽ, chỉ khác nhãn chữ, nên luôn đồng bộ.

Nguồn số liệu
-------------
  - Bảng 1 và Bảng 2 của bài (đã đối chiếu với file dữ liệu và log): các hằng số trong file này.
  - Đường hội tụ: log official-bipn (trong git) và bipn/logs/tmall_weighted.log (lấy từ máy train).
  - Cấu trúc đồ thị: visualization/data/graph_stats.json (do compute_graph_stats.py tạo).
  - Alignment/Uniformity: visualization/data/alignment_uniformity.json (do compute_alignment_uniformity.py tạo).

Cách chạy (từ thư mục gốc repo):  python visualization/generate_figures.py
"""

import json
import os
import re
import shutil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, ScalarFormatter

# ------------------------------------------------------------------------------
# Cấu hình chung
# ------------------------------------------------------------------------------
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,               # nhúng font TrueType vào PDF
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.edgecolor': '#333333', 'axes.linewidth': 0.8,
})

FULL_WIDTH = 6.0  # inch, cho hình chèn với width=\textwidth

VIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(VIS_DIR)
PAPER_DIR = os.path.join(ROOT, 'paper')
LOG_OFFICIAL = os.path.join(ROOT, 'official-bipn', 'log', 'model', 'tmall_enb_64_2026-10-17 13_56_43.log')
LOG_WEIGHTED = os.path.join(ROOT, 'bipn', 'logs', 'tmall_weighted.log')

C_BASE, C_INV, C_LGCN, C_W, C_L, C_REF = '#1f77b4', '#ff7f0e', '#7f7f7f', '#2ca02c', '#17becf', '#d62728'


def t(lang, vi, en):
    """Chọn nhãn theo ngôn ngữ."""
    return vi if lang == 'vi' else en


def num(x, lang, digits=4):
    """Định dạng số: dấu phẩy thập phân cho tiếng Việt."""
    s = f'{x:.{digits}f}'
    return s.replace('.', ',') if lang == 'vi' else s


def decimal_axes(fig, lang):
    """Đổi dấu thập phân trên mọi trục số của hình sang dấu phẩy (bản tiếng Việt)."""
    if lang != 'vi':
        return
    fmt = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))  # dấu trừ như bản en
    for ax in fig.axes:
        # Chỉ đổi trục số; trục có nhãn chữ (HR@10, Tmall, ...) giữ nguyên.
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(fmt)


def save(fig, name, lang):
    """Lưu PDF và PNG vào paper/; khổ hình đã đặt sẵn đúng khổ in nên không co giãn thêm."""
    os.makedirs(PAPER_DIR, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(PAPER_DIR, f'{name}_{lang}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Hình 1: phân bố hành vi (Bảng 1)
# ------------------------------------------------------------------------------
def plot_behavior_distribution(lang='vi'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.7))
    data = [
        (ax1, t(lang, '(a) Tmall', '(a) Tmall'),
         [t(lang, 'Xem', 'Click'), t(lang, 'Lưu', 'Collect'), t(lang, 'Mua', 'Buy'), t(lang, 'Giỏ hàng', 'Cart')],
         [1813498, 221514, 181428, 1996], ['#4a90e2', '#50e3c2', '#f5a623', '#d0021b']),
        (ax2, t(lang, '(b) Retailrocket', '(b) Retailrocket'),
         [t(lang, 'Xem', 'View'), t(lang, 'Giỏ hàng', 'Cart'), t(lang, 'Mua', 'Buy')],
         [88304, 22716, 8666], ['#4a90e2', '#d0021b', '#f5a623']),
    ]
    for ax, title, labels, sizes, colors in data:
        total = sum(sizes)
        wedges, _ = ax.pie(sizes, startangle=90, counterclock=False, colors=colors,
                           wedgeprops=dict(width=0.42, edgecolor='white', linewidth=1.0))
        legend = [f'{lab}: {num(100 * v / total, lang, 2)}%' for lab, v in zip(labels, sizes)]
        ax.legend(wedges, legend, loc='center left', bbox_to_anchor=(0.95, 0.5), frameon=False, handlelength=1.0)
        ax.set_title(title, pad=4)
        ax.set_aspect('equal')
    fig.tight_layout(w_pad=0.5)
    save(fig, 'fig_behavior_distribution', lang)


# ------------------------------------------------------------------------------
# Hình 2: đường hội tụ trên Tmall (log thật)
# ------------------------------------------------------------------------------
def _read_logs():
    ep1, loss1, val1 = [], [], []
    with open(LOG_OFFICIAL, encoding='utf-8') as f:
        for line in f:
            m = re.search(r'epoch (\d+).*Train loss is \[([0-9.]+)\]', line)
            if m:
                ep1.append(int(m.group(1)))
                loss1.append(float(m.group(2)))
            m = re.search(r"validate (\d+).*'hit@20': np\.float64\(([0-9.]+)\)", line)
            if m:
                val1.append(float(m.group(2)))
    ep2, loss2, val2 = [], [], []
    with open(LOG_WEIGHTED, encoding='utf-8') as f:
        for line in f:
            m = re.search(r"epoch (\d+) loss ([0-9.]+) valid \{.*?'HR@20': ([0-9.]+)", line)
            if m:
                ep2.append(int(m.group(1)))
                loss2.append(float(m.group(2)))
                val2.append(float(m.group(3)))
    return (ep1, loss1, val1), (ep2, loss2, val2)


def plot_convergence_dynamics(lang='vi'):
    (ep1, loss1, val1), (ep2, loss2, val2) = _read_logs()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6))
    name1 = t(lang, 'official-bipn (tái lập)', 'official-bipn (replicated)')
    name2 = 'BIPN-Weighted'
    # Cùng màu cho một mô hình ở cả hai đồ thị con. Hai đường loss gần trùng nhau nên đường nét đứt vẽ sau.
    ax1.plot(ep2, loss2, '-', color=C_W, lw=1.3, label=name2)
    ax1.plot(ep1, loss1, '--', color=C_BASE, lw=1.3, label=name1)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel(t(lang, 'Hàm mất mát huấn luyện', 'Training loss'))
    ax1.set_title(t(lang, '(a) Hàm mất mát', '(a) Training loss'), pad=4)
    ax2.plot(ep1, val1, '--', color=C_BASE, lw=1.3, label=name1)
    ax2.plot(ep2, val2, '-', color=C_W, lw=1.3, label=name2)
    # Đánh dấu epoch tốt nhất (theo validation) và epoch dừng sớm của mỗi lần chạy.
    for ep, val, best, color in ((ep1, val1, 33, C_BASE), (ep2, val2, 58, C_W)):
        ax2.plot([best], [val[best - 1]], 'o', color=color, ms=5, mec='black', mew=0.6, zorder=5)
        ax2.axvline(ep[-1], color=color, ls=':', lw=0.9)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Valid HR@20')
    ax2.set_title(t(lang, '(b) HR@20 trên tập xác thực', '(b) Validation HR@20'), pad=4)
    for ax in (ax1, ax2):
        ax.grid(True, ls=':', alpha=0.5)
        ax.set_xlim(0, 70)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    decimal_axes(fig, lang)
    save(fig, 'fig_convergence_curve', lang)


# ------------------------------------------------------------------------------
# Hình 3: so sánh hiệu năng (Bảng 2)
# ------------------------------------------------------------------------------
def plot_performance_metrics(lang='vi'):
    base = t(lang, 'BIPN (mốc so sánh)', 'BIPN (reference)')
    inv = 'BIPN-InvWeight'
    lgcn = t(lang, 'LightGCN (đối chứng)', 'LightGCN (baseline)')
    panels = [
        (t(lang, '(a) Tmall, top-10', '(a) Tmall, top-10'), ['HR@10', 'NDCG@10'],
         [(base, [0.1398, 0.0736], C_BASE), (inv, [0.0071, 0.0032], C_INV), (lgcn, [0.0141, 0.0070], C_LGCN),
          ('BIPN-Weighted', [0.1472, 0.0771], C_W), ('BIPN-Learned', [0.1460, 0.0772], C_L)], [0.1414, 0.0741]),
        (t(lang, '(b) Tmall, top-20', '(b) Tmall, top-20'), ['HR@20', 'NDCG@20'],
         [(base, [0.2000, 0.0884], C_BASE), (inv, [0.0127, 0.0046], C_INV), (lgcn, [0.0197, 0.0083], C_LGCN),
          ('BIPN-Weighted', [0.2108, 0.0928], C_W), ('BIPN-Learned', [0.2075, 0.0923], C_L)], [0.2033, 0.0898]),
        (t(lang, '(c) Retailrocket, Hướng tiếp cận 1', '(c) Retailrocket, Approach 1'),
         ['HR@10', 'NDCG\n@10', 'HR@20', 'NDCG\n@20'],
         [(base, [0.1275, 0.0901, 0.1515, 0.0962], C_BASE), (inv, [0.1229, 0.0865, 0.1482, 0.0929], C_INV),
          (lgcn, [0.0003, 0.0001, 0.0007, 0.0002], C_LGCN)], None),
        (t(lang, '(d) Retailrocket, Hướng tiếp cận 2', '(d) Retailrocket, Approach 2'),
         ['Valid\nHR@10', 'Test\nHR@10', 'Test\nNDCG@10', 'Test\nHR@20'],
         [(base, [0.4983, 0.8571, 0.7451, 0.8787], C_BASE), (lgcn, [0.0226, 0.0046, 0.0035, 0.0055], C_LGCN),
          ('BIPN-Weighted', [0.5198, 0.8590, 0.7459, 0.8805], C_W), ('BIPN-Learned', [0.5198, 0.8599, 0.7462, 0.8805], C_L)],
         None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.6))
    for ax, (title, groups, series, ref) in zip(axes.flat, panels):
        x = np.arange(len(groups))
        width = 0.8 / len(series)
        for i, (label, vals, color) in enumerate(series):
            ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width, color=color, edgecolor='black',
                   linewidth=0.4, label=label)
        if ref:
            for xi, r in zip(x, ref):
                ax.hlines(r, xi - 0.45, xi + 0.45, colors=C_REF, linestyles='--', linewidth=1.0,
                          label=t(lang, 'Công bố gốc (SIGIR 2024)', 'Original paper (SIGIR 2024)'))
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(title, pad=4)
        ax.grid(axis='y', ls='--', alpha=0.4)
        ax.set_axisbelow(True)
    # Chú giải chung: gom nhãn của mọi đồ thị con, bỏ trùng.
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.2)
    decimal_axes(fig, lang)
    save(fig, 'fig_performance_metrics', lang)


# ------------------------------------------------------------------------------
# Hình 4: cấu trúc đồ thị (graph_stats.json)
# ------------------------------------------------------------------------------
def plot_graph_connectivity(lang='vi'):
    with open(os.path.join(VIS_DIR, 'data', 'graph_stats.json'), encoding='utf-8') as f:
        stats = json.load(f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6))
    rr = stats['retailrocket']
    n_nodes = rr['single']['nodes']
    for kind, color, marker, label in (
        ('single', C_LGCN, 's', t(lang, 'Chỉ cạnh mua', 'Buy edges only')),
        ('multi', C_BASE, 'o', t(lang, 'Gộp mọi hành vi', 'All behaviors')),
    ):
        hist = {int(k): v for k, v in rr[kind]['degree_hist'].items()}
        ks = np.array(sorted(hist))
        ax1.loglog(ks, np.array([hist[k] for k in ks]) / n_nodes, marker, color=color, ms=2.2, alpha=0.8, label=label)
    ax1.set_xlabel(t(lang, 'Bậc đỉnh $k$', 'Node degree $k$'))
    ax1.set_ylabel(t(lang, 'Tỷ lệ đỉnh có bậc $k$', 'Share of nodes'))
    ax1.set_title(t(lang, '(a) Phân bố bậc, Retailrocket', '(a) Degree distribution, Retailrocket'), pad=4)
    ax1.grid(True, which='major', ls=':', alpha=0.5)

    names, keys = ['Retailrocket', 'Tmall'], ['retailrocket', 'tmall']
    x = np.arange(2)
    for offset, kind, color, label in ((-0.18, 'single', C_LGCN, t(lang, 'Chỉ cạnh mua', 'Buy edges only')),
                                       (0.18, 'multi', C_BASE, t(lang, 'Gộp mọi hành vi', 'All behaviors'))):
        vals = [stats[k][kind]['gcc_pct'] for k in keys]
        bars = ax2.bar(x + offset, vals, 0.36, color=color, edgecolor='black', linewidth=0.4, label=label)
        for b, v in zip(bars, vals):
            ax2.annotate(num(v, lang, 2 if v >= 99.95 else 1) + '%', (b.get_x() + b.get_width() / 2, v),
                         xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel(t(lang, 'Đỉnh thuộc GCC (%)', 'Nodes in GCC (%)'))
    ax2.set_title(t(lang, '(b) Thành phần liên thông lớn nhất', '(b) Giant connected component'), pad=4)
    ax2.grid(axis='y', ls='--', alpha=0.4)
    ax2.set_axisbelow(True)
    # Chú giải chung đặt dưới hình (hai đồ thị con dùng cùng hai nhóm màu).
    fig.legend(*ax2.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    decimal_axes(fig, lang)
    save(fig, 'fig_adv1_graph_connectivity', lang)


# ------------------------------------------------------------------------------
# Hình 5: mật độ hành vi mua (Bảng 1), chèn với width=0.6\textwidth
# ------------------------------------------------------------------------------
def plot_sparsity_robustness(lang='vi'):
    fig, ax = plt.subplots(figsize=(0.6 * FULL_WIDTH, 2.3))
    values = [181428 / 41738, 8666 / 11719]  # số lượt mua train / số người dùng
    bars = ax.bar(['Tmall', 'Retailrocket'], values, color=[C_W, C_REF], width=0.5, edgecolor='black', linewidth=0.4)
    for b, v in zip(bars, values):
        ax.annotate(num(v, lang, 2), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords='offset points',
                    ha='center', va='bottom')
    ax.set_ylabel(t(lang, 'Lượt mua trung bình / người', 'Avg. purchases per user'))
    ax.set_ylim(0, 5.2)
    ax.grid(axis='y', ls='--', alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    decimal_axes(fig, lang)
    save(fig, 'fig_sparsity_robustness', lang)


# ------------------------------------------------------------------------------
# Hình 6: BIPN so với LightGCN và mức thay đổi HR@10 của hai hướng (Bảng 2)
# ------------------------------------------------------------------------------
def plot_relative_gain_ablation(lang='vi'):
    def pct(new, base):
        return (new / base - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6), gridspec_kw={'width_ratios': [1, 1.5]})
    # (a) Tỷ số Test HR@10: BIPN / LightGCN ở khung cơ sở (Tmall: official-bipn / LightGCN-Base;
    #     Retailrocket: BIPN-Base / LightGCN-Base).
    ratios = [0.1398 / 0.0141, 0.1275 / 0.0003]
    bars = ax1.bar(['Tmall', 'Retailrocket'], ratios, color=[C_BASE, C_W], width=0.5, edgecolor='black', linewidth=0.4)
    for b, v in zip(bars, ratios):
        ax1.annotate(num(v, lang, 1) + '×', (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                     textcoords='offset points', ha='center', va='bottom')
    ax1.set_ylim(0, 480)
    ax1.set_ylabel(t(lang, 'HR@10 BIPN / HR@10 LightGCN', 'BIPN / LightGCN HR@10'))
    ax1.set_title(t(lang, '(a) BIPN so với LightGCN', '(a) BIPN vs. LightGCN'), pad=4)

    # (b) Mức thay đổi Test HR@10 (%). Mốc: Tmall dùng official-bipn Ep 33 (0,1398);
    #     Retailrocket dùng BIPN-Base (0,1275) cho Hướng 1 và BIPN-Aligned (0,8571) cho Hướng 2.
    series = [
        (t(lang, 'BIPN-InvWeight (Hướng 1)', 'BIPN-InvWeight (Approach 1)'),
         [pct(0.0071, 0.1398), pct(0.1229, 0.1275)], C_INV),
        (t(lang, 'BIPN-Weighted (Hướng 2)', 'BIPN-Weighted (Approach 2)'),
         [pct(0.1472, 0.1398), pct(0.8590, 0.8571)], C_W),
        (t(lang, 'BIPN-Learned (Hướng 2)', 'BIPN-Learned (Approach 2)'),
         [pct(0.1460, 0.1398), pct(0.8599, 0.8571)], C_L),
    ]
    x = np.arange(2)
    for i, (label, vals, color) in enumerate(series):
        bars = ax2.bar(x + (i - 1) * 0.26, vals, 0.26, color=color, edgecolor='black', linewidth=0.4, label=label)
        for b, v in zip(bars, vals):
            sign = '+' if v >= 0 else '−'
            # Nhãn dựng đứng để các cột sát nhau không đè chữ. Cột âm nhỏ: nhãn dưới đáy cột;
            # cột âm lớn: nhãn nằm trong cột (chữ trắng) để không đè lên nhãn trục hoành.
            inside = v < -20
            ax2.annotate(f'{sign}{num(abs(v), lang, 1)}%', (b.get_x() + b.get_width() / 2, v),
                         xytext=(0, 3 if inside else (-2 if v < 0 else 2)), textcoords='offset points',
                         ha='center', va='bottom' if (inside or v >= 0) else 'top', rotation=90, fontsize=7.5,
                         color='white' if inside else 'black')
    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Tmall', 'Retailrocket'])
    ax2.set_ylim(-130, 50)
    ax2.set_ylabel(t(lang, 'Thay đổi Test HR@10 (%)', 'Change in Test HR@10 (%)'))
    ax2.set_title(t(lang, '(b) Mức thay đổi so với mốc', '(b) Change vs. reference'), pad=4)
    fig.legend(*ax2.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=8, columnspacing=1.0, handletextpad=0.4)
    for ax in (ax1, ax2):
        ax.grid(axis='y', ls='--', alpha=0.4)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    decimal_axes(fig, lang)
    save(fig, 'fig_relative_gain_ablation', lang)


# ------------------------------------------------------------------------------
# Hình 7: Alignment / Uniformity (alignment_uniformity.json), chèn với width=0.95\textwidth
# ------------------------------------------------------------------------------
STYLE = {  # nhãn trong JSON -> (nhãn vi, nhãn en, màu, ký hiệu)
    'BIPN tái lập (official-bipn, Ep 33)': ('official-bipn (Ep 33)', 'official-bipn (Ep 33)', C_BASE, 'o'),
    'BIPN-Aligned (official-bipn, Ep 47)': ('BIPN-Aligned', 'BIPN-Aligned', '#0b3d91', 'P'),
    'BIPN-Aligned': ('BIPN-Aligned', 'BIPN-Aligned', '#0b3d91', 'P'),
    'BIPN-Base (Hướng 1)': ('BIPN-Base', 'BIPN-Base', '#8c564b', '^'),
    'BIPN-InvWeight (Hướng 1)': ('BIPN-InvWeight', 'BIPN-InvWeight', C_REF, 'X'),
    'BIPN-Weighted (Hướng 2)': ('BIPN-Weighted', 'BIPN-Weighted', C_W, '*'),
    'BIPN-Learned (Hướng 2)': ('BIPN-Learned', 'BIPN-Learned', C_L, 'D'),
    'LightGCN-Base': ('LightGCN-Base', 'LightGCN-Base', '#bdbdbd', 's'),
    'LightGCN-Aligned': ('LightGCN-Aligned', 'LightGCN-Aligned', C_LGCN, 's'),
}


def plot_alignment_uniformity(lang='vi'):
    with open(os.path.join(VIS_DIR, 'data', 'alignment_uniformity.json'), encoding='utf-8') as f:
        rows = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(0.95 * FULL_WIDTH, 2.6))
    handles = {}
    for ax, dataset, title in ((axes[0], 'tmall', '(a) Tmall'), (axes[1], 'retailrocket', '(b) Retailrocket')):
        for r in (r for r in rows if r['dataset'] == dataset):
            name_vi, name_en, color, marker = STYLE[r['label']]
            name = t(lang, name_vi, name_en)
            h = ax.scatter(r['align'], r['uniform_user'], color=color, marker=marker,
                           s=70 if marker == '*' else 32, edgecolor='black', linewidth=0.5, zorder=3, label=name)
            handles.setdefault(name, h)
        ax.set_title(title, pad=4)
        ax.set_xlabel(t(lang, 'Alignment (nhỏ hơn tốt hơn)', 'Alignment (lower is better)'))
        ax.grid(True, ls=':', alpha=0.5)
    axes[0].set_ylabel(t(lang, 'Uniformity (âm hơn tốt hơn)', 'Uniformity (lower is better)'))
    fig.legend(handles.values(), handles.keys(), loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.5)
    decimal_axes(fig, lang)
    save(fig, 'fig_adv3_alignment_uniformity', lang)


if __name__ == '__main__':
    for lang in ('vi', 'en'):
        plot_behavior_distribution(lang)
        plot_convergence_dynamics(lang)
        plot_performance_metrics(lang)
        plot_graph_connectivity(lang)
        plot_sparsity_robustness(lang)
        plot_relative_gain_ablation(lang)
        plot_alignment_uniformity(lang)
    # Bản sao giữ tên cũ (một số tài liệu cũ còn trỏ tới các tên này).
    for src, dst in (('fig_behavior_distribution_vi', 'fig_behavior_distribution'),
                     ('fig_convergence_curve_vi', 'fig_convergence_curve'),
                     ('fig_performance_metrics_vi', 'fig_performance_comparison')):
        for ext in ('pdf', 'png'):
            shutil.copyfile(os.path.join(PAPER_DIR, f'{src}.{ext}'), os.path.join(PAPER_DIR, f'{dst}.{ext}'))
    print('Đã vẽ 7 hình của bài báo (vi và en) vào paper/.')
