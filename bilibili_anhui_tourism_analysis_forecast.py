# -*- coding: utf-8 -*-
"""
B站_安徽景点分析预测.py

作用：
1. 读取爬虫生成的 B站_安徽景点原始数据.csv
2. 生成景点 B站视频热度排行榜
3. 生成景点口碑排名
4. 输出热度/口碑柱状图
5. 预测未来 7 天各景点热度，并放在同一张折线图中对比

注意：
- 不使用 PyTorch
- 不修改原爬虫代码
- 如果原始数据里没有“日期/发布时间”，则使用规则预测模型
- 如果后续你给爬虫补充了发布时间字段，本脚本会自动尝试使用 sklearn 模型预测
"""

import os
import re
import math
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# =========================
# 1. 基础配置
# =========================

INPUT_FILE = "B站_安徽景点原始数据.csv"
OUTPUT_DIR = "分析结果"

TOP_N = 11
FORECAST_DAYS = 7

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# 2. 中文字体设置
# =========================

def set_chinese_font():
    """
    尽量自动适配常见中文字体，避免图表中文乱码。
    """
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "PingFang SC",
        "Heiti SC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei"
    ]
    plt.rcParams["font.sans-serif"] = candidates
    plt.rcParams["axes.unicode_minus"] = False


set_chinese_font()


# =========================
# 3. 工具函数
# =========================

def safe_number(x):
    try:
        if pd.isna(x):
            return 0
        return float(x)
    except Exception:
        return 0


def minmax(series):
    """
    归一化到 0-100。
    如果所有值一样，统一给 50，避免除零。
    """
    s = pd.Series(series).fillna(0).astype(float)
    if s.max() == s.min():
        return pd.Series([50] * len(s), index=s.index)
    return (s - s.min()) / (s.max() - s.min()) * 100


def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).replace("\n", " ").replace("\r", " ").strip()


def extract_comment_text(row):
    """
    优先使用 评论 字段。
    如果评论为空，则用 原始文本 + 视频标题 辅助判断口碑。
    """
    parts = []
    for col in ["评论", "原始文本", "视频标题"]:
        if col in row:
            text = clean_text(row[col])
            if text:
                parts.append(text)
    return " ".join(parts)


# =========================
# 4. 评论区风向 / 口碑分析
# =========================

POSITIVE_WORDS = [
    "好看", "震撼", "绝美", "值得", "推荐", "舒服", "治愈", "壮观", "漂亮", "惊艳",
    "喜欢", "不错", "很美", "太美", "人间仙境", "仙境", "宝藏", "值得去", "风景好",
    "体验好", "干净", "方便", "有意思", "开心", "满意", "性价比", "攻略详细",
    "想去", "再去", "去了还想去", "名不虚传"
]

NEGATIVE_WORDS = [
    "差", "坑", "避雷", "失望", "不值", "难吃", "排队", "拥挤", "人太多", "宰客",
    "贵", "商业化", "体验差", "不好玩", "一般", "后悔", "脏", "乱", "累", "堵",
    "踩雷", "不推荐", "没意思", "服务差", "门票贵", "交通不便", "被骗"
]


def lexicon_sentiment_score(text):
    """
    词典法口碑分，范围约 0-100。
    50 为中性，高于 50 偏正面，低于 50 偏负面。
    """
    text = clean_text(text)
    if not text:
        return 50

    pos = sum(text.count(w) for w in POSITIVE_WORDS)
    neg = sum(text.count(w) for w in NEGATIVE_WORDS)

    # 加一点标题/文本热词增强
    if re.search(r"攻略|打卡|旅行|自驾|五一|国庆|暑假|周末|避暑|亲子|情侣", text):
        pos += 0.5

    if pos == 0 and neg == 0:
        return 50

    raw = (pos - neg) / (pos + neg + 1)
    score = 50 + raw * 45
    return max(0, min(100, score))


def snownlp_sentiment_score(text):
    """
    如果安装了 SnowNLP，则使用 SnowNLP 做辅助情感分析。
    SnowNLP 对通用中文较方便，但旅游评论不一定绝对准确。
    """
    try:
        from snownlp import SnowNLP
        text = clean_text(text)
        if not text:
            return 50
        return SnowNLP(text[:1000]).sentiments * 100
    except Exception:
        return None


def final_sentiment_score(text):
    """
    综合口碑分：
    - 有 SnowNLP 时：SnowNLP 60% + 词典法 40%
    - 没有 SnowNLP 时：只用词典法
    """
    lex = lexicon_sentiment_score(text)
    snow = snownlp_sentiment_score(text)

    if snow is None:
        return lex

    return snow * 0.6 + lex * 0.4


# =========================
# 5. 节假日 / 工作日判断
# =========================

def get_calendar_features(date_obj):
    """
    返回某一天的节假日、周末、工作日特征。
    优先使用 chinese-calendar。
    如果没有安装，则退化为：周六周日算休息日，其他算工作日。
    """
    is_weekend = date_obj.weekday() >= 5

    try:
        from chinese_calendar import is_holiday, is_workday
        holiday = bool(is_holiday(date_obj))
        workday = bool(is_workday(date_obj))
    except Exception:
        holiday = is_weekend
        workday = not is_weekend

    # 节假日/周末对旅游热度的影响
    if holiday:
        calendar_multiplier = 1.35
    elif is_weekend:
        calendar_multiplier = 1.22
    elif workday:
        calendar_multiplier = 0.92
    else:
        calendar_multiplier = 1.00

    return {
        "是否周末": int(is_weekend),
        "是否节假日": int(holiday),
        "是否工作日": int(workday),
        "星期": date_obj.weekday() + 1,
        "日历系数": calendar_multiplier
    }


def title_trend_bonus(text):
    """
    从视频标题和原始文本中提取短期热度倾向。
    比如 五一、暑假、周末、攻略、避暑 等词会增强未来短期热度。
    """
    text = clean_text(text)

    bonus = 0

    high_words = [
        "五一", "国庆", "春节", "清明", "端午", "中秋",
        "暑假", "寒假", "周末", "假期", "小长假",
        "攻略", "避暑", "自驾", "亲子", "情侣", "毕业旅行",
        "打卡", "网红", "人少", "省钱", "路线"
    ]

    bad_words = [
        "避雷", "踩雷", "不推荐", "排队", "人太多", "宰客",
        "失望", "后悔", "不好玩"
    ]

    for w in high_words:
        if w in text:
            bonus += 0.015

    for w in bad_words:
        if w in text:
            bonus -= 0.025

    return max(-0.15, min(0.20, bonus))


# =========================
# 6. 读取数据
# =========================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"没有找到 {INPUT_FILE}。请先运行你的爬虫代码，生成 CSV 后再运行本脚本。"
    )

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

required_cols = ["景点", "视频标题", "播放量", "弹幕数"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"原始数据缺少必要字段：{col}")

df["播放量"] = df["播放量"].apply(safe_number)
df["弹幕数"] = df["弹幕数"].apply(safe_number)

if "评论" not in df.columns:
    df["评论"] = ""

if "原始文本" not in df.columns:
    df["原始文本"] = ""

df["评论文本"] = df.apply(extract_comment_text, axis=1)
df["单视频口碑分"] = df["评论文本"].apply(final_sentiment_score)
df["标题趋势加成"] = df["评论文本"].apply(title_trend_bonus)


# =========================
# 7. 景点聚合排名
# =========================

summary = (
    df.groupby("景点", as_index=False)
    .agg(
        视频数=("视频标题", "count"),
        总播放量=("播放量", "sum"),
        平均播放量=("播放量", "mean"),
        总弹幕数=("弹幕数", "sum"),
        平均弹幕数=("弹幕数", "mean"),
        平均口碑分=("单视频口碑分", "mean"),
        标题趋势加成=("标题趋势加成", "mean")
    )
)

summary["弹幕播放互动率"] = summary["总弹幕数"] / summary["总播放量"].replace(0, np.nan)
summary["弹幕播放互动率"] = summary["弹幕播放互动率"].fillna(0)

# 归一化指标
summary["播放量指数"] = minmax(summary["总播放量"])
summary["弹幕指数"] = minmax(summary["总弹幕数"])
summary["视频数量指数"] = minmax(summary["视频数"])
summary["互动率指数"] = minmax(summary["弹幕播放互动率"])
summary["口碑指数"] = summary["平均口碑分"]

# 热度评分：播放量为主，弹幕和视频数量辅助
summary["热度评分"] = (
    summary["播放量指数"] * 0.60
    + summary["弹幕指数"] * 0.20
    + summary["视频数量指数"] * 0.12
    + summary["互动率指数"] * 0.08
)

# 口碑评分：评论/文本情绪为主，互动率和视频规模辅助
summary["口碑评分"] = (
    summary["口碑指数"] * 0.70
    + summary["互动率指数"] * 0.15
    + summary["视频数量指数"] * 0.10
    + summary["弹幕指数"] * 0.05
)

summary["热度排名"] = summary["热度评分"].rank(ascending=False, method="min").astype(int)
summary["口碑排名"] = summary["口碑评分"].rank(ascending=False, method="min").astype(int)

summary = summary.sort_values("热度评分", ascending=False)

rank_file = os.path.join(OUTPUT_DIR, "B站_安徽景点_综合排名.csv")
summary.to_csv(rank_file, index=False, encoding="utf-8-sig")


# =========================
# 8. 绘制柱状图
# =========================

def plot_bar(data, x_col, y_col, title, ylabel, save_name):
    plot_df = data.sort_values(y_col, ascending=True).tail(TOP_N)

    plt.figure(figsize=(12, 7))
    plt.barh(plot_df[x_col], plot_df[y_col])
    plt.title(title, fontsize=16)
    plt.xlabel(ylabel, fontsize=12)
    plt.ylabel("景点", fontsize=12)

    for i, v in enumerate(plot_df[y_col]):
        plt.text(v, i, f"{v:.1f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=300)
    plt.close()


plot_bar(
    summary,
    x_col="景点",
    y_col="热度评分",
    title="安徽景点 B站视频热度排行榜",
    ylabel="热度评分",
    save_name="图1_景点热度排行榜.png"
)

plot_bar(
    summary.sort_values("口碑评分", ascending=False),
    x_col="景点",
    y_col="口碑评分",
    title="安徽景点 B站口碑排行榜",
    ylabel="口碑评分",
    save_name="图2_景点口碑排行榜.png"
)


# =========================
# 9. 未来 7 天热度预测
# =========================

def has_date_column(dataframe):
    possible_cols = ["日期", "发布时间", "采集日期", "发布日", "time", "date"]
    for c in possible_cols:
        if c in dataframe.columns:
            return c
    return None


def try_parse_date(x):
    if pd.isna(x):
        return pd.NaT
    x = str(x).strip()
    try:
        return pd.to_datetime(x)
    except Exception:
        return pd.NaT


def forecast_by_rules(summary_df, start_date=None, days=7):
    """
    无日期字段时使用规则预测：
    预测热度 = 基础热度 * 日历系数 * 口碑系数 * 趋势系数 * 周期微调

    该方法适合你的当前数据结构，因为你的爬虫结果没有发布时间/历史每日数据。
    """
    if start_date is None:
        start_date = datetime.today().date()

    records = []

    for _, row in summary_df.iterrows():
        spot = row["景点"]

        base_heat = float(row["热度评分"])
        reputation = float(row["口碑评分"])
        trend_bonus = float(row["标题趋势加成"])

        # 口碑影响：口碑高于 50 增强，低于 50 削弱
        reputation_multiplier = 1 + (reputation - 50) / 300
        reputation_multiplier = max(0.82, min(1.20, reputation_multiplier))

        for i in range(days):
            date_obj = start_date + timedelta(days=i + 1)
            cal = get_calendar_features(date_obj)

            # 越接近未来第 1-3 天，B站短视频/搜索热度惯性更强；后面略微回归
            short_term_decay = 1 - i * 0.018

            # 星期周期：周五、周六、周日更容易触发旅游内容搜索
            weekday = date_obj.weekday()
            if weekday == 4:
                weekday_multiplier = 1.08
            elif weekday == 5:
                weekday_multiplier = 1.18
            elif weekday == 6:
                weekday_multiplier = 1.12
            else:
                weekday_multiplier = 1.00

            predicted = (
                base_heat
                * cal["日历系数"]
                * reputation_multiplier
                * (1 + trend_bonus)
                * short_term_decay
                * weekday_multiplier
            )

            records.append({
                "日期": date_obj.strftime("%Y-%m-%d"),
                "景点": spot,
                "预测热度": round(predicted, 2),
                "是否周末": cal["是否周末"],
                "是否节假日": cal["是否节假日"],
                "是否工作日": cal["是否工作日"],
                "星期": cal["星期"],
                "基础热度评分": round(base_heat, 2),
                "口碑评分": round(reputation, 2),
                "标题趋势加成": round(trend_bonus, 4)
            })

    return pd.DataFrame(records)


def forecast_by_sklearn_if_possible(raw_df, summary_df, start_date=None, days=7):
    """
    如果原始数据里存在日期字段，则尝试用 sklearn 训练一个简单模型。
    没有日期字段时返回 None，自动走规则预测。
    """
    date_col = has_date_column(raw_df)
    if date_col is None:
        return None

    temp = raw_df.copy()
    temp["日期解析"] = temp[date_col].apply(try_parse_date)
    temp = temp.dropna(subset=["日期解析"])

    if temp.empty:
        return None

    temp["日期"] = temp["日期解析"].dt.date

    daily = (
        temp.groupby(["日期", "景点"], as_index=False)
        .agg(
            日播放量=("播放量", "sum"),
            日弹幕数=("弹幕数", "sum"),
            日视频数=("视频标题", "count"),
            日口碑分=("单视频口碑分", "mean")
        )
    )

    # 历史天数太少时，机器学习模型没有意义，退回规则预测
    if daily["日期"].nunique() < 5:
        return None

    feature_rows = []
    for _, r in daily.iterrows():
        d = r["日期"]
        cal = get_calendar_features(d)
        feature_rows.append({
            "日期": d,
            "景点": r["景点"],
            "日播放量": r["日播放量"],
            "日弹幕数": r["日弹幕数"],
            "日视频数": r["日视频数"],
            "日口碑分": r["日口碑分"],
            "是否周末": cal["是否周末"],
            "是否节假日": cal["是否节假日"],
            "是否工作日": cal["是否工作日"],
            "星期": cal["星期"]
        })

    train = pd.DataFrame(feature_rows)

    train["目标热度"] = (
        minmax(train["日播放量"]) * 0.65
        + minmax(train["日弹幕数"]) * 0.20
        + minmax(train["日视频数"]) * 0.10
        + train["日口碑分"] * 0.05
    )

    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
    except Exception:
        return None

    X = train[[
        "景点",
        "日播放量",
        "日弹幕数",
        "日视频数",
        "日口碑分",
        "是否周末",
        "是否节假日",
        "是否工作日",
        "星期"
    ]]
    y = train["目标热度"]

    numeric_features = [
        "日播放量", "日弹幕数", "日视频数", "日口碑分",
        "是否周末", "是否节假日", "是否工作日", "星期"
    ]
    categorical_features = ["景点"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                max_depth=6
            ))
        ]
    )

    model.fit(X, y)

    if start_date is None:
        start_date = datetime.today().date()

    future_rows = []

    for _, row in summary_df.iterrows():
        spot = row["景点"]

        # 用当前聚合值作为未来基础输入
        avg_play = row["平均播放量"]
        avg_danmu = row["平均弹幕数"]
        avg_video = max(1, row["视频数"] / max(1, train["日期"].nunique()))
        rep = row["口碑评分"]

        for i in range(days):
            d = start_date + timedelta(days=i + 1)
            cal = get_calendar_features(d)

            future_rows.append({
                "日期": d.strftime("%Y-%m-%d"),
                "景点": spot,
                "日播放量": avg_play,
                "日弹幕数": avg_danmu,
                "日视频数": avg_video,
                "日口碑分": rep,
                "是否周末": cal["是否周末"],
                "是否节假日": cal["是否节假日"],
                "是否工作日": cal["是否工作日"],
                "星期": cal["星期"]
            })

    future = pd.DataFrame(future_rows)

    pred = model.predict(future[[
        "景点",
        "日播放量",
        "日弹幕数",
        "日视频数",
        "日口碑分",
        "是否周末",
        "是否节假日",
        "是否工作日",
        "星期"
    ]])

    future["预测热度"] = np.round(pred, 2)

    # 补充解释字段
    future = future.merge(
        summary_df[["景点", "热度评分", "口碑评分", "标题趋势加成"]],
        on="景点",
        how="left"
    )

    future = future.rename(columns={"热度评分": "基础热度评分"})

    return future[[
        "日期", "景点", "预测热度",
        "是否周末", "是否节假日", "是否工作日", "星期",
        "基础热度评分", "口碑评分", "标题趋势加成"
    ]]


start_date = datetime.today().date()

forecast_df = forecast_by_sklearn_if_possible(
    raw_df=df,
    summary_df=summary,
    start_date=start_date,
    days=FORECAST_DAYS
)

if forecast_df is None:
    forecast_df = forecast_by_rules(
        summary_df=summary,
        start_date=start_date,
        days=FORECAST_DAYS
    )

forecast_file = os.path.join(OUTPUT_DIR, "B站_安徽景点_未来7天热度预测.csv")
forecast_df.to_csv(forecast_file, index=False, encoding="utf-8-sig")


# =========================
# 10. 未来 7 天折线图
# =========================

plt.figure(figsize=(15, 8))

line_data = forecast_df.copy()
line_data["日期"] = pd.to_datetime(line_data["日期"])

# 为避免图太乱，默认展示全部景点；如果你后续景点变多，可以改成只画 top 8
spots_order = (
    summary.sort_values("热度评分", ascending=False)["景点"]
    .head(TOP_N)
    .tolist()
)

for spot in spots_order:
    temp = line_data[line_data["景点"] == spot].sort_values("日期")
    if temp.empty:
        continue
    plt.plot(
        temp["日期"],
        temp["预测热度"],
        marker="o",
        linewidth=2,
        label=spot
    )

plt.title("安徽景点未来7天 B站热度预测对比", fontsize=16)
plt.xlabel("日期", fontsize=12)
plt.ylabel("预测热度", fontsize=12)
plt.xticks(rotation=30)
plt.legend(loc="best", fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "图3_未来7天景点热度预测折线图.png"), dpi=300)
plt.close()


# =========================
# 11. 控制台输出
# =========================

print("\n========== 分析完成 ==========")
print(f"综合排名文件：{rank_file}")
print(f"未来7天预测文件：{forecast_file}")

print("\n热度排行榜 TOP：")
print(
    summary[[
        "热度排名", "景点", "视频数", "总播放量", "总弹幕数", "热度评分"
    ]]
    .sort_values("热度排名")
    .head(TOP_N)
    .to_string(index=False)
)

print("\n口碑排行榜 TOP：")
print(
    summary[[
        "口碑排名", "景点", "平均口碑分", "口碑评分"
    ]]
    .sort_values("口碑排名")
    .head(TOP_N)
    .to_string(index=False)
)

print("\n已生成图片：")
print(os.path.join(OUTPUT_DIR, "图1_景点热度排行榜.png"))
print(os.path.join(OUTPUT_DIR, "图2_景点口碑排行榜.png"))
print(os.path.join(OUTPUT_DIR, "图3_未来7天景点热度预测折线图.png"))