# =============================================================================
# 实验三：文本分类实验 —— 今日头条新闻语料库
# 模型：朴素贝叶斯 (MultinomialNB) vs 支持向量机 (LinearSVC)
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import jieba
import jieba.analyse
import re
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from sklearn.preprocessing import LabelEncoder

# ---------- 字体设置（支持中文显示）----------
# 优先尝试系统中文字体，找不到则回退英文
def setup_chinese_font():
    candidates = [
        'SimHei', 'Microsoft YaHei', 'PingFang SC',
        'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'Arial Unicode MS'
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            matplotlib.rcParams['font.family'] = font
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"[字体] 使用字体: {font}")
            return font
    print("[字体] 未找到中文字体，图表标签将使用英文替代")
    return None

FONT = setup_chinese_font()

# 若无中文字体，分类标签使用英文缩写
LABEL_MAP_EN = {
    '故事': 'Story', '文化': 'Culture', '娱乐': 'Entertainment',
    '体育': 'Sports', '财经': 'Finance', '房产': 'Property',
    '汽车': 'Auto', '教育': 'Education', '科技': 'Tech',
    '军事': 'Military', '旅游': 'Travel', '国际': 'International',
    '证券': 'Stock', '三农': 'Agriculture', '电竞': 'E-sports'
}


# =============================================================================
# 1. 数据加载
# =============================================================================
def load_data(filepath: str, n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    加载今日头条语料库
    格式：新闻ID _!_ 分类code _!_ 分类名称 _!_ 标题 _!_ 关键词
    """
    cols = ['id', 'code', 'category', 'title', 'keywords']
    df = pd.read_csv(
        filepath,
        sep='_!_',
        names=cols,
        engine='python',
        on_bad_lines='skip',
        encoding='utf-8'
    )
    # 过滤空值
    df.dropna(subset=['title', 'category'], inplace=True)
    df['title'] = df['title'].astype(str).str.strip()
    df = df[df['title'].str.len() > 2]

    # 过滤样本过少的类别（少于 30 条则舍弃）
    valid_cats = df['category'].value_counts()
    valid_cats = valid_cats[valid_cats >= 30].index
    df = df[df['category'].isin(valid_cats)]

    # 抽样
    n = min(n_samples, len(df))
    df = df.sample(n=n, random_state=random_state).reset_index(drop=True)

    print(f"[数据] 加载完成：共 {len(df)} 条，{df['category'].nunique()} 个类别")
    print(df['category'].value_counts().to_string())
    return df


# =============================================================================
# 2. 中文预处理
# =============================================================================
# 内置精简停用词表（可替换为本地文件）
STOPWORDS = set("""
的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去
会 时 年 看 大 两 来 中 自己 地 到 得 这 那 里 与 之 等 及 但
对 从 如 比 还 又 以 将 被 可 而 其 后 能 所 的话 已 于 与 后
""".split())

def load_stopwords(filepath: str = None) -> set:
    """加载停用词；若未提供文件则使用内置词表"""
    if filepath:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return set(line.strip() for line in f if line.strip())
        except FileNotFoundError:
            print(f"[警告] 停用词文件 {filepath} 未找到，使用内置词表")
    return STOPWORDS

def clean_text(text: str) -> str:
    """去除非中文字符、数字、标点"""
    text = re.sub(r'[^\u4e00-\u9fa5]', ' ', str(text))
    return text.strip()

def tokenize(text: str, stopwords: set) -> str:
    """jieba 分词 + 去停用词"""
    text = clean_text(text)
    words = jieba.cut(text, cut_all=False)
    return " ".join(w for w in words if w.strip() and w not in stopwords and len(w) > 1)

def preprocess(df: pd.DataFrame, stopwords_path: str = None) -> pd.DataFrame:
    """对整个 DataFrame 执行预处理"""
    stopwords = load_stopwords(stopwords_path)
    print("[预处理] 正在分词，请稍候...")
    df = df.copy()
    df['cut_title'] = df['title'].apply(lambda x: tokenize(x, stopwords))
    # 打印前5条预处理后的结果，用于调试
    print("[调试] 前5条预处理结果：")
    for i, row in df.head().iterrows():
        print(f"标题: {row['title']}")
        print(f"分词: {row['cut_title']}")
        print(f"分词长度: {len(row['cut_title'])}")
        print("---")
    # 去除分词后内容为空的行
    df = df[df['cut_title'].str.strip().str.len() > 0].reset_index(drop=True)
    print(f"[预处理] 完成，有效样本：{len(df)} 条")
    return df


# =============================================================================
# 3. 构建模型 Pipeline
# =============================================================================
def build_nb_pipeline():
    return Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                  sublinear_tf=True, min_df=2)),
        ('clf', MultinomialNB(alpha=0.5))
    ])

def build_svm_pipeline():
    return Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                  sublinear_tf=True, min_df=2)),
        ('clf', LinearSVC(C=1.0, max_iter=2000, random_state=42))
    ])


# =============================================================================
# 4. SVM 超参数调优（GridSearchCV）
# =============================================================================
def tune_svm(X_train, y_train) -> Pipeline:
    """
    通过 GridSearchCV 在训练集上搜索最优 C 值。
    """
    print("\n[调参] 开始 SVM GridSearchCV（5折交叉验证）...")
    param_grid = {'clf__C': [0.01, 0.1, 1, 5, 10]}
    pipeline = build_svm_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(pipeline, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"[调参] 最优参数: C = {gs.best_params_['clf__C']:.4f}，CV 准确率 = {gs.best_score_:.4f}")
    return gs.best_estimator_


# =============================================================================
# 5. 可视化函数
# =============================================================================
def _label(name):
    """若无中文字体则返回英文名"""
    return LABEL_MAP_EN.get(name, name) if FONT is None else name

def plot_accuracy_comparison(results: dict, save_path: str = None):
    """柱状图对比模型准确率"""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ['#4C72B0', '#DD8452']
    bars = ax.bar(
        [_label(k) for k in results.keys()],
        list(results.values()),
        color=colors, width=0.4, edgecolor='white', linewidth=1.2
    )
    for bar, val in zip(bars, results.values()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=12)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Accuracy', fontsize=12)
    title = '模型准确率对比' if FONT else 'Model Accuracy Comparison'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, labels, title: str, save_path: str = None):
    """绘制归一化混淆矩阵热力图"""
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')
    display_labels = [_label(l) for l in labels]

    fig, ax = plt.subplots(figsize=(max(8, len(labels)), max(6, len(labels) - 1)))
    sns.heatmap(
        cm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=display_labels, yticklabels=display_labels,
        linewidths=0.5, ax=ax, vmin=0, vmax=1
    )
    ax.set_xlabel('Predicted Label', fontsize=11)
    ylabel = '真实标签' if FONT else 'True Label'
    ax.set_xlabel('预测标签' if FONT else 'Predicted Label', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_per_class_f1(y_true, y_pred_nb, y_pred_svm, labels, save_path: str = None):
    """各类别 F1 值对比折线图"""
    from sklearn.metrics import f1_score
    f1_nb  = f1_score(y_true, y_pred_nb,  labels=labels, average=None, zero_division=0)
    f1_svm = f1_score(y_true, y_pred_svm, labels=labels, average=None, zero_division=0)
    display_labels = [_label(l) for l in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.8), 5))
    ax.plot(x, f1_nb,  marker='o', label='NaiveBayes',  color='#4C72B0', linewidth=2)
    ax.plot(x, f1_svm, marker='s', label='SVM (LinearSVC)', color='#DD8452', linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, rotation=30, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('F1-Score', fontsize=12)
    title = '各类别 F1 值对比' if FONT else 'Per-Class F1 Score Comparison'
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_cv_scores(cv_means: list, cv_stds: list, c_values: list, save_path: str = None):
    """绘制 SVM 交叉验证 C 参数曲线"""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(np.log10(c_values), cv_means, yerr=cv_stds,
                marker='o', color='#DD8452', linewidth=2, capsize=4)
    ax.set_xlabel('log₁₀(C)', fontsize=12)
    ax.set_ylabel('CV Accuracy', fontsize=12)
    title = 'SVM 参数 C 调优曲线' if FONT else 'SVM Hyperparameter Tuning (C)'
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_xticks(np.log10(c_values))
    ax.set_xticklabels([str(c) for c in c_values])
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# 6. 主流程
# =============================================================================
def main(data_path: str = 'toutiao_cat_data.txt',
         stopwords_path: str = None,
         n_samples: int = 2000):

    print("=" * 60)
    print("  实验三：文本分类实验")
    print("=" * 60)

    # ── Step 1: 加载数据 ──────────────────────────────────────────
    df = load_data(data_path, n_samples=n_samples)

    # ── Step 2: 预处理 ────────────────────────────────────────────
    df = preprocess(df, stopwords_path=stopwords_path)

    # ── Step 3: 特征与标签 ───────────────────────────────────────
    X = df['cut_title']
    y = df['category']
    labels = sorted(y.unique().tolist())   # 固定标签顺序

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"\n[数据划分] 训练集：{len(X_train)} 条，测试集：{len(X_test)} 条")

    # ── Step 4: 朴素贝叶斯 ──────────────────────────────────────
    print("\n[模型] 训练朴素贝叶斯...")
    nb_pipeline = build_nb_pipeline()
    nb_pipeline.fit(X_train, y_train)
    y_pred_nb = nb_pipeline.predict(X_test)
    acc_nb = accuracy_score(y_test, y_pred_nb)
    print(f"  准确率：{acc_nb:.4f}")
    print("\n朴素贝叶斯分类报告：")
    print(classification_report(y_test, y_pred_nb, target_names=labels, zero_division=0))

    # ── Step 5: SVM + 调参 ──────────────────────────────────────
    # 先收集 CV 曲线数据（用于可视化）
    c_values = [0.01, 0.1, 1, 5, 10]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    svm_base = build_svm_pipeline()
    gs = GridSearchCV(
        svm_base,
        {'clf__C': c_values},
        cv=cv, scoring='accuracy', n_jobs=-1, return_train_score=False
    )
    gs.fit(X_train, y_train)

    cv_means = gs.cv_results_['mean_test_score']
    cv_stds  = gs.cv_results_['std_test_score']
    best_svm = gs.best_estimator_

    y_pred_svm = best_svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    print(f"\n[模型] SVM 最优 C={gs.best_params_['clf__C']}，测试集准确率：{acc_svm:.4f}")
    print("\nSVM 分类报告：")
    print(classification_report(y_test, y_pred_svm, target_names=labels, zero_division=0))

    results = {'朴素贝叶斯\nNaive Bayes': acc_nb, 'SVM\nLinearSVC': acc_svm}

    # ── Step 6: 可视化 ───────────────────────────────────────────
    print("\n[可视化] 生成图表...")

    # 6-a 准确率柱状图
    plot_accuracy_comparison(results, save_path='accuracy_comparison.png')

    # 6-b SVM 参数调优曲线
    plot_cv_scores(cv_means, cv_stds, c_values, save_path='svm_cv_curve.png')

    # 6-c 混淆矩阵（NB）
    nb_title = '朴素贝叶斯 混淆矩阵' if FONT else 'Naive Bayes Confusion Matrix'
    plot_confusion_matrix(y_test, y_pred_nb, labels, nb_title,
                          save_path='cm_naive_bayes.png')

    # 6-d 混淆矩阵（SVM）
    svm_title = 'SVM 混淆矩阵' if FONT else 'SVM Confusion Matrix'
    plot_confusion_matrix(y_test, y_pred_svm, labels, svm_title,
                          save_path='cm_svm.png')

    # 6-e 各类别 F1 对比
    plot_per_class_f1(y_test, y_pred_nb, y_pred_svm, labels,
                      save_path='per_class_f1.png')

    # ── Step 7: 汇总表格 ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  实验结果汇总")
    print("=" * 60)
    summary = pd.DataFrame({
        '模型': ['朴素贝叶斯 (MultinomialNB)', f'支持向量机 (LinearSVC, C={gs.best_params_["clf__C"]})'],
        '测试集准确率': [f'{acc_nb:.4f}', f'{acc_svm:.4f}'],
        'Macro F1': [
            f'{f1_score(y_test, y_pred_nb,  average="macro", zero_division=0):.4f}',
            f'{f1_score(y_test, y_pred_svm, average="macro", zero_division=0):.4f}'
        ]
    })
    print(summary.to_string(index=False))
    print("\n[完成] 所有图表已保存至当前目录。")
    return nb_pipeline, best_svm


# =============================================================================
# 选做：多标签分类示例（使用 MultiLabelBinarizer + OneVsRestClassifier）
# =============================================================================
def demo_multilabel():
    """
    演示多标签分类框架。
    实际使用时请替换 X_multi 和 y_multi 为真实多标签数据。
    """
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer
    from sklearn.metrics import hamming_loss

    print("\n[选做] 多标签分类演示（框架示例）")

    # 模拟数据：每条新闻对应多个标签
    sample_texts = [
        "马斯克发布新款电动汽车创业公司融资",
        "世界杯决赛明星球员受伤赛场",
        "科技巨头股价大涨市值突破",
    ]
    sample_labels = [
        ['科技', '汽车'],
        ['体育'],
        ['科技', '财经'],
    ]

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(sample_labels)

    tfidf = TfidfVectorizer(max_features=500)
    # 使用 jieba 分词
    X = tfidf.fit_transform([" ".join(jieba.cut(t)) for t in sample_texts])

    clf = OneVsRestClassifier(LinearSVC(C=1.0, random_state=42))
    # 注意：此处仅演示接口，数据量太小无法得到有意义结果
    # clf.fit(X_train, Y_train)
    # y_pred = clf.predict(X_test)
    # print(f"Hamming Loss: {hamming_loss(Y_test, y_pred):.4f}")

    print("  多标签分类框架：OneVsRestClassifier + LinearSVC")
    print(f"  标签集合：{list(mlb.classes_)}")
    print("  （请用真实多标签数据替换示例，并划分训练/测试集后运行）")


# =============================================================================
if __name__ == '__main__':
    # ── 修改此处路径以匹配你的本地文件 ──
    DATA_PATH      = 'toutiao_cat_data.txt'
    STOPWORDS_PATH = None          # 如有停用词文件，改为 'stopwords.txt'
    N_SAMPLES      = 2000          # 抽样数量，实验要求 ≥ 500

    nb_model, svm_model = main(
        data_path=DATA_PATH,
        stopwords_path=STOPWORDS_PATH,
        n_samples=N_SAMPLES
    )

    # 运行多标签演示（选做）
    demo_multilabel()
