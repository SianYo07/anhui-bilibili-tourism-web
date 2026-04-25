# -*- coding: utf-8 -*-
"""
app.py

安徽景点 B站视频热度分析与未来7天预测系统
用于网络评审展示。

运行方式：
python -m streamlit run app.py

文件要求：
1. app.py
2. bilibili_anhui.py
3. bilibili_anhui_tourism_analysis_forecast.py
4. B站_安徽景点原始数据.csv 或 B站_安徽景点热度数据.csv
"""

import os
import sys
import subprocess
import pandas as pd
import streamlit as st


# =========================
# 1. 页面基础配置
# =========================

st.set_page_config(
    page_title="安徽景点B站热度分析与预测系统",
    page_icon="📊",
    layout="wide"
)


# =========================
# 2. 文件路径配置
# =========================

ANALYSIS_SCRIPT = "bilibili_anhui_tourism_analysis_forecast.py"
CRAWLER_SCRIPT = "bilibili_anhui.py"

POSSIBLE_RAW_FILES = [
    "B站_安徽景点原始数据.csv",
    "B站_安徽景点热度数据.csv",
]

POSSIBLE_RESULT_DIRS = [
    "分析结果",
    "output",
]

RANK_FILENAME = "B站_安徽景点_综合排名.csv"
FORECAST_FILENAME = "B站_安徽景点_未来7天热度预测.csv"

HEAT_BAR_FILENAME = "图1_景点热度排行榜.png"
REPUTATION_BAR_FILENAME = "图2_景点口碑排行榜.png"
FORECAST_LINE_FILENAME = "图3_未来7天景点热度预测折线图.png"


def find_raw_file():
    """
    自动查找原始 CSV。
    """
    for file in POSSIBLE_RAW_FILES:
        if os.path.exists(file):
            return file
    return POSSIBLE_RAW_FILES[0]


def find_result_dir():
    """
    自动查找分析结果目录。
    优先查找已经包含完整结果文件的目录。
    """
    for folder in POSSIBLE_RESULT_DIRS:
        rank_path = os.path.join(folder, RANK_FILENAME)
        forecast_path = os.path.join(folder, FORECAST_FILENAME)
        if os.path.exists(rank_path) and os.path.exists(forecast_path):
            return folder

    # 如果都不存在，默认使用“分析结果”
    return "分析结果"


def get_result_paths():
    """
    根据当前结果目录生成所有结果文件路径。
    """
    result_dir = find_result_dir()

    rank_file = os.path.join(result_dir, RANK_FILENAME)
    forecast_file = os.path.join(result_dir, FORECAST_FILENAME)

    heat_bar_img = os.path.join(result_dir, HEAT_BAR_FILENAME)
    reputation_bar_img = os.path.join(result_dir, REPUTATION_BAR_FILENAME)
    forecast_line_img = os.path.join(result_dir, FORECAST_LINE_FILENAME)

    return result_dir, rank_file, forecast_file, heat_bar_img, reputation_bar_img, forecast_line_img


RAW_FILE = find_raw_file()
RESULT_DIR, RANK_FILE, FORECAST_FILE, HEAT_BAR_IMG, REPUTATION_BAR_IMG, FORECAST_LINE_IMG = get_result_paths()


# =========================
# 3. 页面美化 CSS
# =========================

st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(135deg, #0f4c81 0%, #1f8ac0 55%, #41b6c4 100%);
        padding: 34px 40px;
        border-radius: 24px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(15, 76, 129, 0.25);
    }

    .hero h1 {
        font-size: 40px;
        margin-bottom: 10px;
        font-weight: 800;
    }

    .hero p {
        font-size: 18px;
        line-height: 1.8;
        margin-bottom: 0;
    }

    .section-card {
        background: white;
        padding: 24px 28px;
        border-radius: 20px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
        margin-bottom: 20px;
        border: 1px solid #edf1f7;
    }

    .section-title {
        font-size: 25px;
        font-weight: 800;
        color: #0f4c81;
        margin-bottom: 14px;
    }

    .sub-text {
        color: #475569;
        font-size: 16px;
        line-height: 1.8;
    }

    .tag {
        display: inline-block;
        padding: 6px 12px;
        margin: 4px 6px 4px 0;
        border-radius: 999px;
        background: #e8f4fb;
        color: #0f4c81;
        font-weight: 600;
        font-size: 14px;
    }

    .flow-box {
        background: #f0f7ff;
        border: 1px solid #cfe8ff;
        border-radius: 16px;
        padding: 14px;
        text-align: center;
        font-weight: 700;
        color: #0f4c81;
        min-height: 82px;
        display: flex;
        align-items: center;
        justify-content: center;
        line-height: 1.6;
    }

    .arrow {
        text-align: center;
        font-size: 26px;
        color: #0f4c81;
        font-weight: 800;
        padding-top: 20px;
    }

    .value-card {
        background: #ffffff;
        border-radius: 18px;
        padding: 20px;
        border-left: 6px solid #1f8ac0;
        box-shadow: 0 4px 16px rgba(0,0,0,0.05);
        min-height: 155px;
    }

    .value-card h4 {
        color: #0f4c81;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .value-card p {
        color: #475569;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .footer {
        text-align: center;
        color: #64748b;
        padding: 20px;
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# 4. 运行分析脚本
# =========================

def run_analysis_script():
    """
    自动运行分析预测脚本。
    作用：
    读取已有 CSV，生成排行榜、预测表和图表。
    """

    if not os.path.exists(ANALYSIS_SCRIPT):
        st.error(f"未找到分析脚本：{ANALYSIS_SCRIPT}")
        st.info("请确认 app.py 和 bilibili_anhui_tourism_analysis_forecast.py 在同一个文件夹。")
        st.stop()

    raw_file = find_raw_file()

    if not os.path.exists(raw_file):
        st.error("未找到原始数据 CSV 文件。")
        st.info("请确认项目目录下至少有：B站_安徽景点原始数据.csv 或 B站_安徽景点热度数据.csv")
        st.stop()

    os.makedirs("分析结果", exist_ok=True)

    with st.spinner("系统正在自动运行分析程序，请稍候..."):
        try:
            result = subprocess.run(
                [sys.executable, ANALYSIS_SCRIPT],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=90
            )
        except subprocess.TimeoutExpired:
            st.error("分析脚本运行超过 90 秒，已自动停止。")
            st.info("请先在终端单独运行：python bilibili_anhui_tourism_analysis_forecast.py，检查是否卡住。")
            st.stop()

    if result.returncode != 0:
        st.error("分析脚本运行失败。")
        st.warning("下面是分析脚本返回的错误信息：")
        st.code(result.stderr)
        st.stop()


# =========================
# 5. 运行爬虫脚本
# =========================

def run_crawler_script():
    """
    可选运行爬虫脚本，重新采集 B站最新公开数据。
    注意：
    网络评审时不建议默认自动运行爬虫，避免受网络、B站页面变化、Playwright环境影响。
    """

    if not os.path.exists(CRAWLER_SCRIPT):
        st.error(f"未找到爬虫脚本：{CRAWLER_SCRIPT}")
        st.info("请确认 bilibili_anhui.py 和 app.py 在同一个项目文件夹。")
        st.stop()

    with st.spinner("正在尝试采集 B站 最新公开视频数据，请稍候..."):
        try:
            result = subprocess.run(
                [sys.executable, CRAWLER_SCRIPT],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=240
            )
        except subprocess.TimeoutExpired:
            st.error("爬虫运行超过 240 秒，系统已自动停止。")
            st.info("这通常是网络较慢、B站页面加载失败或 Playwright 环境异常导致的。建议使用已有样本数据进行评审展示。")
            st.stop()

    if result.returncode != 0:
        st.error("爬虫运行失败。")
        st.warning("下面是爬虫脚本返回的错误信息：")
        st.code(result.stderr)
        st.stop()

    st.success("B站数据采集脚本已运行完成。")


# =========================
# 6. 检查分析结果
# =========================

if not os.path.exists(RANK_FILE) or not os.path.exists(FORECAST_FILE):
    st.info("系统正在检查分析结果。如结果不存在，将自动基于已有 CSV 生成排行榜、预测表和图表。")
    run_analysis_script()

    # 分析完成后，重新定位结果路径
    RAW_FILE = find_raw_file()
    RESULT_DIR, RANK_FILE, FORECAST_FILE, HEAT_BAR_IMG, REPUTATION_BAR_IMG, FORECAST_LINE_IMG = get_result_paths()

if not os.path.exists(RANK_FILE):
    st.error("综合排名文件仍未生成。")
    st.write("当前工作目录：", os.getcwd())
    st.write("系统正在查找：", RANK_FILE)
    st.info("请检查分析脚本实际把综合排名 CSV 输出到了哪个文件夹。")
    st.stop()

if not os.path.exists(FORECAST_FILE):
    st.error("未来7天预测文件仍未生成。")
    st.write("当前工作目录：", os.getcwd())
    st.write("系统正在查找：", FORECAST_FILE)
    st.info("请检查分析脚本实际把预测 CSV 输出到了哪个文件夹。")
    st.stop()


# =========================
# 7. 读取数据
# =========================

try:
    rank_df = pd.read_csv(RANK_FILE, encoding="utf-8-sig")
except Exception:
    rank_df = pd.read_csv(RANK_FILE)

try:
    forecast_df = pd.read_csv(FORECAST_FILE, encoding="utf-8-sig")
except Exception:
    forecast_df = pd.read_csv(FORECAST_FILE)

raw_df = None
RAW_FILE = find_raw_file()

if os.path.exists(RAW_FILE):
    try:
        raw_df = pd.read_csv(RAW_FILE, encoding="utf-8-sig")
    except Exception:
        raw_df = pd.read_csv(RAW_FILE)


# =========================
# 8. 顶部展示区
# =========================

st.markdown(
    """
    <div class="hero">
        <h1>安徽景点 B站视频热度分析与未来7天预测系统</h1>
        <p>
        基于 B站公开视频数据，融合播放量、弹幕数、视频数量、文本风向与日历效应，
        构建面向游客出行与景区运营的文旅热度智能分析方案。
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# 9. 功能按钮区
# =========================

btn_col1, btn_col2, btn_col3 = st.columns([1.3, 1.6, 4.1])

with btn_col1:
    if st.button("重新生成分析结果"):
        run_analysis_script()
        st.success("分析结果已重新生成。")
        st.rerun()

with btn_col2:
    if st.button("尝试采集B站最新数据"):
        run_crawler_script()
        st.success("数据采集完成，正在重新生成分析结果。")
        run_analysis_script()
        st.rerun()

with btn_col3:
    st.info(
        "网络评审说明：系统默认读取已采集的 B站公开样本数据并实时完成分析展示；"
        "如需更新数据，可点击“尝试采集B站最新数据”，系统会重新运行爬虫并自动生成分析结果。"
    )

st.warning(
    "提示：重新采集数据需要访问 B站，运行时间受网络环境、页面加载情况和 Playwright 环境影响。"
    "评审展示时建议优先点击“重新生成分析结果”，该功能基于已有 CSV 数据，运行更稳定。"
)


# =========================
# 10. 核心指标
# =========================

total_spots = rank_df["景点"].nunique() if "景点" in rank_df.columns else 0
total_videos = int(rank_df["视频数"].sum()) if "视频数" in rank_df.columns else 0
total_play = int(rank_df["总播放量"].sum()) if "总播放量" in rank_df.columns else 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("分析景点数量", total_spots)
col2.metric("采集视频数量", f"{total_videos:,}")
col3.metric("累计播放量", f"{total_play:,}")
col4.metric("预测天数", "7天")


# =========================
# 11. 项目简介
# =========================

st.markdown(
    """
    <div class="section-card">
        <div class="section-title">一、项目定位</div>
        <div class="sub-text">
        本项目面向安徽文旅场景，利用 Python 自动化采集 B站平台中景点相关公开视频数据，
        对黄山、九华山、宏村、西递、天柱山、徽州古城、三河古镇等景区进行视频热度分析、
        口碑风向评价和未来7天短期热度预测。系统既可以辅助游客错峰出行，也可以为景区运营方
        提供内容传播效果监测和营销排期参考。
        </div>
        <br>
        <span class="tag">B站公开视频数据</span>
        <span class="tag">安徽文旅</span>
        <span class="tag">热度排行榜</span>
        <span class="tag">口碑分析</span>
        <span class="tag">未来7天预测</span>
        <span class="tag">可视化展示</span>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# 12. 系统技术流程
# =========================

st.markdown(
    """
    <div class="section-card">
        <div class="section-title">二、系统技术流程</div>
        <div class="sub-text">
        系统形成了从数据采集、数据清洗、特征提取、热度建模、趋势预测到网页展示的完整闭环。
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

f1, a1, f2, a2, f3, a3, f4 = st.columns([2, 0.4, 2, 0.4, 2, 0.4, 2])

with f1:
    st.markdown(
        '<div class="flow-box">1. 景点名单设定<br>安徽典型景点关键词</div>',
        unsafe_allow_html=True
    )

with a1:
    st.markdown('<div class="arrow">→</div>', unsafe_allow_html=True)

with f2:
    st.markdown(
        '<div class="flow-box">2. B站数据采集<br>Playwright动态爬取</div>',
        unsafe_allow_html=True
    )

with a2:
    st.markdown('<div class="arrow">→</div>', unsafe_allow_html=True)

with f3:
    st.markdown(
        '<div class="flow-box">3. 数据清洗<br>播放量/弹幕数标准化</div>',
        unsafe_allow_html=True
    )

with a3:
    st.markdown('<div class="arrow">→</div>', unsafe_allow_html=True)

with f4:
    st.markdown(
        '<div class="flow-box">4. 结果输出<br>排行榜/预测图/CSV</div>',
        unsafe_allow_html=True
    )

f5, a5, f6, a6, f7 = st.columns([2, 0.4, 2, 0.4, 2])

with f5:
    st.markdown(
        '<div class="flow-box">5. 热度建模<br>播放量+弹幕+视频数+互动率</div>',
        unsafe_allow_html=True
    )

with a5:
    st.markdown('<div class="arrow">→</div>', unsafe_allow_html=True)

with f6:
    st.markdown(
        '<div class="flow-box">6. 口碑风向<br>标题/评论/原始文本情感词</div>',
        unsafe_allow_html=True
    )

with a6:
    st.markdown('<div class="arrow">→</div>', unsafe_allow_html=True)

with f7:
    st.markdown(
        '<div class="flow-box">7. 未来预测<br>周末/节假日/工作日修正</div>',
        unsafe_allow_html=True
    )


# =========================
# 13. 核心分析结果
# =========================

st.markdown(
    """
    <div class="section-card">
        <div class="section-title">三、核心分析结果</div>
        <div class="sub-text">
        系统自动生成热度排行榜、口碑排行榜和未来7天热度预测折线图。
        评委可通过下方图表直观看到不同景点在 B站平台上的传播强弱、
        用户文本风向以及短期趋势变化。
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["热度排行榜", "口碑排行榜", "未来7天预测", "综合数据表", "原始数据"]
)


# ---------- 热度排行榜 ----------
with tab1:
    st.subheader("安徽景点 B站视频热度排行榜")

    if os.path.exists(HEAT_BAR_IMG):
        st.image(HEAT_BAR_IMG, use_container_width=True)
    else:
        st.warning("未找到热度排行榜图片。")

    heat_cols = [
        "热度排名", "景点", "视频数", "总播放量", "总弹幕数",
        "弹幕播放互动率", "热度评分"
    ]
    heat_cols = [c for c in heat_cols if c in rank_df.columns]

    show_heat = rank_df.copy()
    if "热度排名" in show_heat.columns:
        show_heat = show_heat.sort_values("热度排名")

    st.dataframe(
        show_heat[heat_cols],
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        **说明：**  
        热度评分综合考虑播放量、弹幕数、视频数量和互动率。
        相比只看播放量，该方法能更全面地反映景点在 B站平台上的传播效果。
        """
    )


# ---------- 口碑排行榜 ----------
with tab2:
    st.subheader("安徽景点 B站口碑排行榜")

    if os.path.exists(REPUTATION_BAR_IMG):
        st.image(REPUTATION_BAR_IMG, use_container_width=True)
    else:
        st.warning("未找到口碑排行榜图片。")

    rep_cols = [
        "口碑排名", "景点", "平均口碑分", "口碑评分",
        "弹幕播放互动率", "视频数"
    ]
    rep_cols = [c for c in rep_cols if c in rank_df.columns]

    show_rep = rank_df.copy()
    if "口碑排名" in show_rep.columns:
        show_rep = show_rep.sort_values("口碑排名")

    st.dataframe(
        show_rep[rep_cols],
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        **说明：**  
        口碑评分主要依据视频标题、评论字段和原始文本中的旅游情感词进行判断，
        例如“推荐、绝美、值得、避雷、排队、人太多”等词。
        """
    )


# ---------- 未来7天预测 ----------
with tab3:
    st.subheader("未来7天景点热度预测对比")

    if os.path.exists(FORECAST_LINE_IMG):
        st.image(FORECAST_LINE_IMG, use_container_width=True)
    else:
        st.warning("未找到未来7天预测折线图。")

    show_forecast = forecast_df.copy()

    if "日期" in show_forecast.columns:
        try:
            show_forecast["日期"] = pd.to_datetime(show_forecast["日期"]).dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    st.dataframe(
        show_forecast,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        **预测逻辑：**  
        预测热度综合考虑景点当前基础热度、口碑评分、标题趋势关键词、
        周末效应、节假日效应和工作日效应。
        该方法轻量、可解释，不使用 PyTorch，适合当前项目数据规模。
        """
    )


# ---------- 综合数据表 ----------
with tab4:
    st.subheader("综合排名数据表")

    st.dataframe(
        rank_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = rank_df.to_csv(index=False, encoding="utf-8-sig")

    st.download_button(
        label="下载综合排名 CSV",
        data=csv_data,
        file_name=RANK_FILENAME,
        mime="text/csv"
    )


# ---------- 原始数据 ----------
with tab5:
    st.subheader("B站景点原始采集数据")

    if raw_df is None:
        st.warning("未找到原始数据文件。")
    else:
        st.write(f"原始数据文件：{RAW_FILE}")
        st.write(f"原始数据共 {len(raw_df)} 条。")

        st.dataframe(
            raw_df,
            use_container_width=True,
            hide_index=True
        )

        raw_csv = raw_df.to_csv(index=False, encoding="utf-8-sig")

        st.download_button(
            label="下载原始数据 CSV",
            data=raw_csv,
            file_name=RAW_FILE,
            mime="text/csv"
        )


# =========================
# 14. 技术亮点
# =========================

st.markdown(
    """
    <div class="section-card">
        <div class="section-title">四、技术亮点</div>
        <div class="sub-text">
        <b>1. 动态页面采集：</b>使用 Playwright 模拟浏览器访问，适配 B站动态渲染页面。<br>
        <b>2. 多结构兼容：</b>兼容新版和旧版视频卡片结构，提高搜索结果提取稳定性。<br>
        <b>3. 多指标融合：</b>综合播放量、弹幕数、视频数量和互动率，避免单一指标片面评价。<br>
        <b>4. 文本风向分析：</b>利用旅游正负情感词识别景点口碑倾向。<br>
        <b>5. 日历效应预测：</b>结合周末、节假日和工作日因素，生成未来7天热度趋势。<br>
        <b>6. 展示端自动化：</b>评委只需运行网站文件，系统即可自动生成并展示分析结果。<br>
        <b>7. 可选实时更新：</b>系统保留爬虫更新按钮，可尝试重新采集 B站最新公开视频数据。<br>
        <b>8. 轻量可解释：</b>不使用 PyTorch，模型逻辑清晰，便于答辩说明和项目部署。
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# 15. 应用价值
# =========================

v1, v2 = st.columns(2)

with v1:
    st.markdown(
        """
        <div class="value-card">
            <h4>游客端价值</h4>
            <p>
            游客可根据热度排行榜和未来7天预测趋势，避开过度热门的景点和高峰日期，
            选择热度适中、口碑较好的景区，实现错峰出行，提升游览体验。
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with v2:
    st.markdown(
        """
        <div class="value-card">
            <h4>景区运营价值</h4>
            <p>
            景区运营方可通过视频热度、弹幕互动和文本风向，判断内容传播效果，
            优化宣传主题、活动排期和服务资源配置，提高文旅运营效率。
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================
# 16. 项目总结
# =========================

st.markdown(
    """
    <div class="section-card">
        <div class="section-title">五、项目总结</div>
        <div class="sub-text">
        本系统完成了从 B站公开视频数据采集、数据清洗、热度建模、口碑分析、
        未来预测到网页展示的完整闭环。作品具有较强的工程完整性、展示直观性和应用推广价值。
        系统默认使用已采集样本数据进行稳定展示，同时保留可选实时采集功能，
        后续可进一步扩展到其他省份景点、城市商圈、美食街区、展会活动等线下消费场景。
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="footer">
        BiliTravel Insight · Anhui Scenic Spot Heat Analysis and Forecasting System
    </div>
    """,
    unsafe_allow_html=True
)