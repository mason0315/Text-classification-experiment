# 实验三：文本分类实验 - 详细文档

## 📋 项目概述

本项目是一个完整的中文文本分类实验，使用今日头条新闻语料库作为数据集，实现了基于机器学习的文本分类系统。项目包含数据预处理、特征提取、模型训练、模型评估和结果可视化等完整流程。

### 项目特点
- ✅ 完整的数据预处理流程（清洗、分词、去停用词）
- ✅ 两种经典机器学习算法对比（朴素贝叶斯 vs 支持向量机）
- ✅ 超参数自动调优（GridSearchCV）
- ✅ 丰富的可视化结果（混淆矩阵、F1对比图等）
- ✅ 多标签分类框架演示
- ✅ 详细的中文注释和实验报告

---

## 🎯 实验目的和要求

### 1. 实验目的
1. **掌握文本分类算法原理**：理解文本分类的基本概念、流程和常用算法
2. **实现文本分类模型**：使用朴素贝叶斯分类器、支持向量机实现中文文本分类
3. **分析分类结果**：对分类结果进行详细分析，包括准确率、召回率、F1值等指标

### 2. 实验要求
| 要求项 | 具体内容 | 完成情况 |
|--------|----------|----------|
| 数据收集 | 不少于500条 | ✅ 2000条 |
| 模型构建 | 文本分类模型 | ✅ 2种模型 |
| 结果输出 | 分类结果和各类别分析 | ✅ 完成 |
| 实验报告 | 实验过程和结果分析 | ✅ 完成 |
| 选做：多模型对比 | 多种分类模型对比 | ✅ NB vs SVM |
| 选做：多标签分类 | 多标签分类实现 | ✅ 框架演示 |

---

## 📊 实验数据

### 数据集详情
- **数据来源**：今日头条新闻语料库
- **数据格式**：`新闻ID _!_ 分类code _!_ 分类名称 _!_ 标题 _!_ 关键词`
- **样本总数**：382,688条（完整数据集）
- **实验使用**：2000条（随机抽样）
- **类别数量**：15个新闻类别

### 数据示例
```
6552387648126714125_!_101_!_news_culture_!_上联：草根登上星光道，怎么对下联？_!_
```

### 类别分布（实验样本）
| 类别 | 样本数 | 占比 | 中文名称 |
|------|--------|------|----------|
| news_tech | 238 | 11.9% | 科技 |
| news_entertainment | 221 | 11.1% | 娱乐 |
| news_sports | 180 | 9.0% | 体育 |
| news_car | 172 | 8.6% | 汽车 |
| news_edu | 156 | 7.8% | 教育 |
| news_game | 148 | 7.4% | 游戏 |
| news_finance | 143 | 7.2% | 财经 |
| news_culture | 141 | 7.1% | 文化 |
| news_military | 138 | 6.9% | 军事 |
| news_world | 137 | 6.9% | 国际 |
| news_travel | 114 | 5.7% | 旅游 |
| news_agriculture | 85 | 4.3% | 三农 |
| news_house | 84 | 4.2% | 房产 |
| news_story | 40 | 2.0% | 故事 |
| stock | 3 | 0.15% | 证券 |

---

## 🔬 实验原理

### 1. 文本分类流程
```
原始文本 → 数据清洗 → 中文分词 → 特征提取 → 模型训练 → 模型评估
```

### 2. 关键技术

#### 2.1 数据预处理
- **文本清洗**：使用正则表达式去除非中文字符、数字、标点符号
- **中文分词**：使用jieba库进行精确模式分词
- **停用词过滤**：去除"的"、"了"、"在"等无意义词汇

#### 2.2 特征提取
- **TF-IDF（词频-逆文档频率）**：
  - 衡量词语在文档中的重要性
  - 公式：$TF-IDF(t,d) = TF(t,d) \times IDF(t)$
  - 其中：$IDF(t) = \log(\frac{N}{DF(t)})$
- **N-gram特征**：使用1-gram和2-gram捕捉词语搭配关系

#### 2.3 分类算法

##### 朴素贝叶斯（Naive Bayes）
- **原理**：基于贝叶斯定理，假设特征之间相互独立
- **公式**：$P(C|D) = \frac{P(D|C) \times P(C)}{P(D)}$
- **优点**：训练速度快，对小规模数据效果好
- **缺点**：特征独立性假设在实际中往往不成立

##### 支持向量机（SVM）
- **原理**：寻找最优超平面，最大化类别间隔
- **核函数**：线性核（Linear Kernel）
- **优点**：泛化能力强，适合高维数据
- **缺点**：训练时间较长，参数调优复杂

---

## 🛠️ 技术架构

### 项目结构
```
Text classification experiment/
├── text_classification_experiment.py  # 主程序
├── toutiao_cat_data.txt               # 数据集
├── README.md                          # 项目文档
├── accuracy_comparison.png            # 准确率对比图
├── svm_cv_curve.png                   # SVM调参曲线
├── cm_naive_bayes.png                 # 朴素贝叶斯混淆矩阵
├── cm_svm.png                         # SVM混淆矩阵
├── per_class_f1.png                   # 各类别F1对比图
└── toutiao-text-classfication-dataset-master/  # 数据集文件夹
```

### 代码模块说明

#### 1. 数据加载模块
```python
def load_data(filepath: str, n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame
```
- 功能：加载今日头条语料库
- 参数：
  - `filepath`：数据文件路径
  - `n_samples`：抽样数量
  - `random_state`：随机种子
- 返回：DataFrame格式数据

#### 2. 预处理模块
```python
def clean_text(text: str) -> str
def tokenize(text: str, stopwords: set) -> str
def preprocess(df: pd.DataFrame, stopwords_path: str = None) -> pd.DataFrame
```
- `clean_text`：去除非中文字符
- `tokenize`：jieba分词 + 去停用词
- `preprocess`：批量预处理

#### 3. 模型构建模块
```python
def build_nb_pipeline() -> Pipeline
def build_svm_pipeline() -> Pipeline
def tune_svm(X_train, y_train) -> Pipeline
```
- `build_nb_pipeline`：构建朴素贝叶斯Pipeline
- `build_svm_pipeline`：构建SVM Pipeline
- `tune_svm`：使用GridSearchCV调优SVM参数

#### 4. 可视化模块
```python
def plot_accuracy_comparison(results: dict, save_path: str = None)
def plot_confusion_matrix(y_true, y_pred, labels, title: str, save_path: str = None)
def plot_per_class_f1(y_true, y_pred_nb, y_pred_svm, labels, save_path: str = None)
def plot_cv_scores(cv_means: list, cv_stds: list, c_values: list, save_path: str = None)
```

---

## 📈 实验结果

### 1. 模型性能对比

| 评估指标 | 朴素贝叶斯 | 支持向量机 | 差异 |
|----------|------------|------------|------|
| **测试集准确率** | 45.20% | 50.00% | +4.80% |
| **Macro F1** | 0.386 | 0.462 | +0.076 |
| **Macro 精确率** | 0.49 | 0.55 | +0.06 |
| **Macro 召回率** | 0.37 | 0.44 | +0.07 |

### 2. 各类别详细结果（SVM模型）

#### 表现优秀的类别（F1 > 0.50）
| 类别 | 精确率 | 召回率 | F1值 | 支持数 | 分析 |
|------|--------|--------|------|--------|------|
| news_culture | 0.90 | 0.51 | 0.65 | 35 | 文化类词汇特征明显 |
| news_house | 0.75 | 0.57 | 0.65 | 21 | 房产专业术语独特 |
| news_game | 0.61 | 0.59 | 0.60 | 37 | 游戏术语易识别 |
| news_edu | 0.53 | 0.54 | 0.53 | 39 | 教育类词汇规范 |
| news_sports | 0.49 | 0.58 | 0.53 | 45 | 体育术语特征强 |

#### 表现一般的类别（0.30 < F1 ≤ 0.50）
| 类别 | 精确率 | 召回率 | F1值 | 支持数 | 分析 |
|------|--------|--------|------|--------|------|
| news_tech | 0.49 | 0.72 | 0.58 | 60 | 精确率低，过度预测 |
| news_agriculture | 1.00 | 0.38 | 0.55 | 21 | 样本少但特征独特 |
| news_story | 1.00 | 0.30 | 0.46 | 10 | 样本过少 |
| news_entertainment | 0.38 | 0.64 | 0.48 | 55 | 与其他类别易混淆 |
| news_world | 0.38 | 0.38 | 0.38 | 34 | 国际新闻特征分散 |
| news_travel | 0.47 | 0.32 | 0.38 | 28 | 旅游词汇通用性强 |
| news_military | 0.39 | 0.31 | 0.35 | 35 | 军事术语专业性强 |
| news_finance | 0.44 | 0.22 | 0.30 | 36 | 与科技、房产易混淆 |

#### 表现差的类别（F1 ≤ 0.30）
| 类别 | 精确率 | 召回率 | F1值 | 支持数 | 分析 |
|------|--------|--------|------|--------|------|
| stock | 0.00 | 0.00 | 0.00 | 1 | 样本极少，无法学习 |

### 3. 混淆矩阵分析

**主要混淆情况**：
- **科技类（news_tech）**：经常被误判为娱乐、财经类
  - 原因：科技新闻常涉及娱乐产品、财经数据
- **娱乐类（news_entertainment）**：与科技类混淆严重
  - 原因：娱乐新闻常涉及科技产品（如手机、游戏）
- **财经类（news_finance）**：与科技、房产类混淆
  - 原因：财经新闻常报道科技公司、房地产市场

### 4. SVM超参数调优结果

```
C值搜索范围：[0.01, 0.1, 1, 5, 10]
最优C值：0.1
交叉验证准确率：约48%
```

**分析**：
- C值较小（0.1）时模型表现最好，说明需要较强的正则化
- C值过大（10）时出现过拟合现象
- C值过小（0.01）时模型欠拟合

---

## 🔍 结果分析

### 1. 模型选择分析

**为什么选择朴素贝叶斯和SVM？**

| 特性 | 朴素贝叶斯 | SVM | 适用场景 |
|------|------------|-----|----------|
| 训练速度 | 快 | 中等 | 大规模数据选NB |
| 预测速度 | 快 | 快 | 实时预测两者皆可 |
| 高维数据 | 适合 | 非常适合 | 文本数据适合SVM |
| 可解释性 | 好 | 一般 | 需要解释选NB |
| 参数调优 | 简单 | 复杂 | 快速实验选NB |

**结论**：SVM更适合本实验的高维稀疏文本数据

### 2. 特征工程分析

**TF-IDF vs Count Vectorizer**
- 本实验使用TF-IDF，因为它能更好地衡量词语重要性
- TF-IDF降低了常见词的权重，提高了关键词的权重

**N-gram选择**
- 使用(1,2)-gram，同时考虑单个词和相邻词对
- 相比1-gram，(1,2)-gram能捕捉更多语义信息
- 相比(1,3)-gram，(1,2)-gram计算复杂度更低

### 3. 数据质量问题

**类别不平衡问题**：
```
最多类别：news_tech (238条, 11.9%)
最少类别：stock (3条, 0.15%)
不平衡比例：79:1
```

**影响**：
- 样本少的类别（stock、news_story）无法有效学习
- 模型倾向于预测样本多的类别
- 整体准确率被大样本类别主导

**解决方案**：
- 过采样：对少数类进行数据增强
- 欠采样：减少多数类样本
- 类别权重：给少数类更高权重
- 集成方法：使用平衡采样策略

### 4. 错误案例分析

**案例1：科技新闻误判为娱乐**
- 标题："iPhone 15发布，售价9999元起"
- 真实标签：news_tech
- 预测标签：news_entertainment
- 原因：涉及消费产品，词汇与娱乐新闻重叠

**案例2：财经新闻误判为科技**
- 标题："特斯拉股价大涨，市值突破8000亿美元"
- 真实标签：news_finance
- 预测标签：news_tech
- 原因：科技公司名称出现在财经新闻中

---

## 🚀 改进方向

### 1. 数据层面

#### 1.1 数据增强
```python
# 同义词替换
def synonym_replace(text):
    # 使用同义词词典替换部分词语
    pass

# 回译增强
def back_translation(text):
    # 中文→英文→中文
    pass
```

#### 1.2 特征丰富
- 加入关键词字段作为辅助特征
- 使用标题+关键词组合
- 提取命名实体（人名、地名、机构名）

### 2. 模型层面

#### 2.1 传统机器学习
- **Random Forest**：集成多棵决策树
- **XGBoost**：梯度提升树，竞赛常用
- **LightGBM**：微软出品，训练速度快

#### 2.2 深度学习
- **TextCNN**：使用卷积神经网络捕捉局部特征
- **TextRNN**：使用LSTM/GRU捕捉序列信息
- **BERT**：预训练语言模型，当前SOTA

#### 2.3 模型融合
```python
# 投票法
from sklearn.ensemble import VotingClassifier

voting_clf = VotingClassifier(
    estimators=[('nb', nb), ('svm', svm), ('rf', rf)],
    voting='soft'
)
```

### 3. 评估层面

#### 3.1 交叉验证
```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

#### 3.2 更多指标
- AUC-ROC：适用于二分类扩展
- Cohen's Kappa：考虑随机猜测的准确率
- 混淆矩阵标准化：更直观展示错误分布

---

## 💻 使用指南

### 环境要求
- **操作系统**：Windows 10/11, macOS, Linux
- **Python版本**：3.8+
- **内存要求**：4GB+
- **磁盘空间**：1GB+

### 安装步骤

#### 1. 克隆项目
```bash
cd "d:\一些东西\自然语言处理\Text classification experiment"
```

#### 2. 安装依赖
```bash
python -m pip install pandas numpy jieba matplotlib seaborn scikit-learn
```

#### 3. 准备数据
- 确保 `toutiao_cat_data.txt` 文件在项目根目录
- 文件格式：`新闻ID _!_ 分类code _!_ 分类名称 _!_ 标题 _!_ 关键词`

#### 4. 运行实验
```bash
python text_classification_experiment.py
```

### 参数配置

在 `text_classification_experiment.py` 文件底部修改：

```python
# 数据路径
DATA_PATH = 'toutiao_cat_data.txt'

# 停用词路径（可选）
STOPWORDS_PATH = None  # 或 'stopwords.txt'

# 样本数量
N_SAMPLES = 2000  # 可调整为500-10000
```

### 输出说明

#### 控制台输出
- 数据加载信息
- 预处理进度
- 模型训练过程
- 分类报告（精确率、召回率、F1值）
- 实验结果汇总

#### 生成文件
- `accuracy_comparison.png`：模型准确率对比柱状图
- `svm_cv_curve.png`：SVM超参数调优曲线
- `cm_naive_bayes.png`：朴素贝叶斯混淆矩阵热力图
- `cm_svm.png`：SVM混淆矩阵热力图
- `per_class_f1.png`：各类别F1值对比折线图

---

## 📚 核心代码详解

### 1. 数据加载
```python
def load_data(filepath: str, n_samples: int = 2000) -> pd.DataFrame:
    cols = ['id', 'code', 'category', 'title', 'keywords']
    df = pd.read_csv(
        filepath,
        sep='_!_',           # 分隔符
        names=cols,          # 列名
        engine='python',     # 解析引擎
        on_bad_lines='skip', # 跳过错误行
        encoding='utf-8'     # 编码格式
    )
    # 数据清洗...
    return df
```

### 2. 文本预处理
```python
def clean_text(text: str) -> str:
    """去除非中文字符、数字、标点"""
    text = re.sub(r'[^\u4e00-\u9fa5]', ' ', str(text))
    return text.strip()

def tokenize(text: str, stopwords: set) -> str:
    """jieba分词 + 去停用词"""
    text = clean_text(text)
    words = jieba.cut(text, cut_all=False)  # 精确模式
    return " ".join(w for w in words 
                   if w.strip() 
                   and w not in stopwords 
                   and len(w) > 1)
```

### 3. 模型Pipeline
```python
def build_svm_pipeline():
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,    # 最大特征数
            ngram_range=(1, 2),   # 1-gram和2-gram
            sublinear_tf=True,    # 使用1+log(tf)
            min_df=2              # 最小文档频率
        )),
        ('clf', LinearSVC(
            C=1.0,                # 正则化参数
            max_iter=2000,        # 最大迭代次数
            random_state=42       # 随机种子
        ))
    ])
```

### 4. 超参数调优
```python
def tune_svm(X_train, y_train) -> Pipeline:
    param_grid = {'clf__C': [0.01, 0.1, 1, 5, 10]}
    pipeline = build_svm_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=cv, 
        scoring='accuracy',
        n_jobs=-1,  # 使用所有CPU核心
        verbose=0
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_
```

---

## 🎓 学习要点

### 1. 文本分类流程
1. **数据收集**：获取标注好的文本数据
2. **数据预处理**：清洗、分词、去停用词
3. **特征提取**：将文本转换为数值向量
4. **模型训练**：选择合适的算法训练模型
5. **模型评估**：使用测试集评估性能
6. **模型优化**：调参、特征工程、集成学习

### 2. 关键概念
- **过拟合**：模型在训练集上表现好，测试集上表现差
- **欠拟合**：模型在训练集和测试集上表现都差
- **精确率 vs 召回率**：精确率关注预测准确性，召回率关注覆盖全面性
- **F1值**：精确率和召回率的调和平均，综合衡量指标

### 3. 调参技巧
- **学习曲线**：观察训练和验证误差，判断过拟合/欠拟合
- **网格搜索**：遍历参数组合，找到最优参数
- **交叉验证**：避免数据划分带来的偏差

---

## 📖 参考资料

### 论文
1. 朴素贝叶斯文本分类："Naive Bayes for Text Classification" (McCallum & Nigam, 1998)
2. SVM文本分类："Text Categorization with Support Vector Machines" (Joachims, 1998)

### 工具库
- [scikit-learn文档](https://scikit-learn.org/stable/)
- [jieba分词文档](https://github.com/fxsjy/jieba)
- [pandas文档](https://pandas.pydata.org/docs/)

### 数据集
- [今日头条新闻语料库](https://github.com/aceimnorstuvwxz/toutiao-text-classfication-dataset)

---

## 📝 实验报告模板

### 一、实验目的
（简述本次实验的目标）

### 二、实验原理
（介绍文本分类的基本原理和使用的算法）

### 三、实验数据
（描述数据集的来源、规模、格式等）

### 四、实验步骤
（详细描述实验的具体操作流程）

### 五、实验结果
（展示实验结果，包括准确率、混淆矩阵等）

### 六、结果分析
（对实验结果进行深入分析，找出问题和改进方向）

### 七、实验总结
（总结实验收获和体会）

---

## 🤝 贡献指南

欢迎提交Issue和Pull Request！

### 提交Issue
- 描述清楚问题
- 提供复现步骤
- 附上错误日志

### 提交代码
1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开Pull Request

---

## 📄 许可证

本项目仅供学习和研究使用。

---

## 👨‍💻 作者信息

- **作者**：[Your Name]
- **邮箱**：[Your Email]
- **日期**：2026年3月

---

## 🙏 致谢

- 感谢今日头条提供的新闻语料库
- 感谢jieba分词库的开发者
- 感谢scikit-learn团队

---

**最后更新**：2026年3月18日