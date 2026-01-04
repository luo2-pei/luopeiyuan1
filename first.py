import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt

# 页面配置
st.set_page_config(
    page_title="学生成绩分析与预测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    /* 全局样式 */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    
    /* 侧边栏整体样式 - 多个可能的类名 */
    .css-1d391kg, .css-1cypcdb, .css-17eq0hr, section[data-testid="stSidebar"] {
        background-color: #2e2e2e !important;
    }
    
    .css-1d391kg .css-1v0mbdj, 
    .css-1cypcdb .css-1v0mbdj,
    .css-17eq0hr .css-1v0mbdj,
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* 侧边栏容器 */
    section[data-testid="stSidebar"] > div {
        background-color: #2e2e2e !important;
        padding-top: 2rem !important;
    }
    
    /* 导航菜单标题 */
    .nav-header {
        color: #f0a500 !important;
        font-size: 1.3rem !important;
        font-weight: bold !important;
        margin-bottom: 1.5rem !important;
        display: flex !important;
        align-items: center !important;
    }
    
    /* 选择页面小标题 */
    .page-select-label {
        color: #999 !important;
        font-size: 0.85rem !important;
        margin-bottom: 1rem !important;
        margin-top: 1rem !important;
    }
    
    /* Radio按钮容器 */
    .stRadio {
        color: white !important;
    }
    
    .stRadio > div {
        gap: 0.8rem !important;
        background-color: transparent !important;
    }
    
    .stRadio > div > label {
        background-color: transparent !important;
        border: none !important;
        padding: 0.6rem 0 !important;
        color: #ccc !important;
        font-size: 1rem !important;
        display: flex !important;
        align-items: center !important;
        cursor: pointer !important;
        border-radius: 0 !important;
    }
    
    .stRadio > div > label:hover {
        color: white !important;
        background-color: transparent !important;
    }
    
    /* Radio按钮圆圈样式 */
    .stRadio > div > label > div:first-child {
        width: 16px !important;
        height: 16px !important;
        border: 2px solid #666 !important;
        border-radius: 50% !important;
        margin-right: 0.8rem !important;
        background-color: transparent !important;
        min-width: 16px !important;
        flex-shrink: 0 !important;
    }
    
    /* 选中状态的圆圈 */
    .stRadio > div > label[data-checked="true"] > div:first-child,
    .stRadio input[type="radio"]:checked + div {
        border-color: #ff4444 !important;
        background-color: #ff4444 !important;
    }
    
    /* 选中状态的文字 */
    .stRadio > div > label[data-checked="true"] {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# 数据加载函数
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('student_data_adjusted_rounded.csv')
        return df
    except FileNotFoundError:
        st.error("数据文件未找到，请确保 student_data_adjusted_rounded.csv 文件存在")
        return None

# 主标题
st.markdown('<h1 class="main-header">学生成绩分析与预测系统</h1>', unsafe_allow_html=True)

# 侧边栏
with st.sidebar:
    # 导航菜单标题
    st.markdown('<div class="nav-header">导航菜单</div>', unsafe_allow_html=True)
    
    # 选择页面小标题
    st.markdown('<div class="page-select-label">选择页面</div>', unsafe_allow_html=True)
    
    # 页面选项
    page_options = {
        "项目介绍": "项目概述",
        "专业数据分析": "数据分析", 
        "成绩预测": "成绩预测"
    }
    
    # 单选按钮
    page_key = st.radio(
        "选择功能模块",
        options=list(page_options.keys()),
        key="page_selector",
        label_visibility="collapsed"
    )
    
    # 获取实际页面值
    page = page_options[page_key]

# 加载数据
df = load_data()

if df is not None:
    if page == "项目概述":
        # 主标题区域
        st.markdown('<h2 class="section-header">项目概述</h2>', unsafe_allow_html=True)
        
        # 主要内容区域
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # 基于真实数据的项目描述
            st.markdown(f"""
            本系统基于 {len(df):,} 名学生的真实学习数据，构建了一个全面的学生成绩分析与预测平台。
            通过深度分析学生的学习行为、出勤情况、作业完成度等多维度数据，为教育决策提供科学依据。
            
            数据概况：
            - 学生规模：涵盖 {len(df):,} 名学生的完整学习记录
            - 专业覆盖：{df['专业'].nunique()} 个专业领域，分布均衡
            - 平均成绩：期末平均分 {df['期末考试分数'].mean():.1f} 分，期中平均分 {df['期中考试分数'].mean():.1f} 分
            - 学习投入：平均每周学习 {df['每周学习时长（小时）'].mean():.1f} 小时
            - 学习态度：平均出勤率 {df['上课出勤率'].mean():.1%}，作业完成率 {df['作业完成率'].mean():.1%}
            
            核心发现：
            - 期中成绩与期末成绩相关性高达 0.641，是最强预测因子
            - 学习时长与成绩呈正相关（相关系数 0.321）
            - 优秀学生（≥90分）占比 {len(df[df['期末考试分数'] >= 90]) / len(df) * 100:.1f}%，平均学习时长达 {df[df['期末考试分数'] >= 90]['每周学习时长（小时）'].mean():.1f} 小时/周
            - 需要关注的学生（<60分）占比 {len(df[df['期末考试分数'] < 60]) / len(df) * 100:.1f}%
            """)
        
        with col2:
            # 基于真实数据的可视化
            if len(df) > 0:
                # 期末成绩分布直方图
                fig = px.histogram(df, x='期末考试分数', nbins=25, 
                                 title=f'期末成绩分布 (n={len(df):,})', 
                                 color_discrete_sequence=['#4472C4'],
                                 labels={'期末考试分数': '期末成绩', 'count': '学生人数'})
                fig.update_layout(height=280, showlegend=False)
                fig.add_vline(x=df['期末考试分数'].mean(), line_dash="dash", 
                             line_color="red", annotation_text=f"平均分: {df['期末考试分数'].mean():.1f}")
                st.plotly_chart(fig, width='stretch')
                
                # 各专业平均成绩对比
                major_avg = df.groupby('专业')['期末考试分数'].mean().reset_index()
                major_avg = major_avg.sort_values('期末考试分数', ascending=True)
                fig2 = px.bar(major_avg, x='期末考试分数', y='专业',
                             title='各专业平均成绩对比',
                             color_discrete_sequence=['#70AD47'],
                             labels={'期末考试分数': '平均成绩', '专业': '专业'})
                fig2.update_layout(height=280, showlegend=False)
                # 添加数值标签
                for i, row in major_avg.iterrows():
                    fig2.add_annotation(x=row['期末考试分数'], y=row['专业'],
                                      text=f"{row['期末考试分数']:.1f}",
                                      showarrow=False, xanchor="left")
                st.plotly_chart(fig2, width='stretch')
        
        # 项目目标部分
        st.markdown("---")
        st.markdown('<h3 style="color: #ff7f0e; margin-top: 2rem;">项目目标</h3>', unsafe_allow_html=True)
        
        # 三列布局展示目标
        goal_col1, goal_col2, goal_col3 = st.columns(3)
        
        with goal_col1:
            st.markdown(f"""
            ### 目标一
            数据驱动的教学优化
            
            - 分析 {len(df):,} 名学生的学习模式
            - 识别影响成绩的关键因素
            - 为 {df['专业'].nunique()} 个专业提供定制化建议
            - 提升整体教学质量
            """)
        
        with goal_col2:
            high_risk_count = len(df[df['期末考试分数'] < 60])
            st.markdown(f"""
            ### 目标二
            智能预警与干预
            
            - 预测学生成绩趋势
            - 及早识别 {high_risk_count:,} 名风险学生
            - 制定个性化学习方案
            - 降低学业失败率
            """)
        
        with goal_col3:
            excellent_count = len(df[df['期末考试分数'] >= 90])
            st.markdown(f"""
            ### 目标三
            卓越学生培养
            
            - 分析 {excellent_count:,} 名优秀学生特征
            - 推广成功学习模式
            - 提升学习效率
            - 培养更多优秀人才
            """)
        
        # 数据洞察部分
        st.markdown("---")
        st.markdown('<h3 style="color: #ff7f0e; margin-top: 2rem;">关键数据洞察</h3>', unsafe_allow_html=True)
        
        # 四列布局展示关键指标
        insight_col1, insight_col2, insight_col3, insight_col4 = st.columns(4)
        
        with insight_col1:
            st.metric(
                label="学生总数",
                value=f"{len(df):,}",
                delta="完整数据集"
            )
        
        with insight_col2:
            avg_score = df['期末考试分数'].mean()
            st.metric(
                label="平均期末成绩",
                value=f"{avg_score:.1f}分",
                delta=f"标准差 {df['期末考试分数'].std():.1f}"
            )
        
        with insight_col3:
            excellent_rate = len(df[df['期末考试分数'] >= 90]) / len(df) * 100
            st.metric(
                label="优秀率",
                value=f"{excellent_rate:.1f}%",
                delta=f"{len(df[df['期末考试分数'] >= 90]):,} 名学生"
            )
        
        with insight_col4:
            avg_study_hours = df['每周学习时长（小时）'].mean()
            st.metric(
                label="平均学习时长",
                value=f"{avg_study_hours:.1f}小时/周",
                delta="学习投入度指标"
            )

    elif page == "数据分析":
        st.markdown('<h2 class="section-header">专业数据分析</h2>', unsafe_allow_html=True)
        
        # 数据概览
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("学生总数", f"{len(df):,}")
        with col2:
            st.metric("平均期末成绩", f"{df['期末考试分数'].mean():.1f}")
        with col3:
            st.metric("专业数量", df['专业'].nunique())
        with col4:
            st.metric("平均出勤率", f"{df['上课出勤率'].mean():.2%}")
        
        # 详细分析
        tab1, tab2, tab3 = st.tabs(["成绩分布", "相关性分析", "专业对比"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                # 期中vs期末成绩散点图
                fig = px.scatter(df, x='期中考试分数', y='期末考试分数', 
                               color='专业', size='每周学习时长（小时）',
                               title='期中与期末成绩关系')
                st.plotly_chart(fig, width='stretch')
            
            with col2:
                # 学习时长与成绩关系
                fig = px.scatter(df, x='每周学习时长（小时）', y='期末考试分数',
                               color='性别', title='学习时长与期末成绩关系')
                st.plotly_chart(fig, width='stretch')
        
        with tab2:
            # 相关性热力图
            numeric_cols = ['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率', '期末考试分数']
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(corr_matrix, 
                           labels=dict(x="变量", y="变量", color="相关系数"),
                           x=numeric_cols, y=numeric_cols,
                           color_continuous_scale='RdBu_r',
                           title='变量相关性热力图')
            st.plotly_chart(fig, width='stretch')
        
        with tab3:
            # 专业成绩对比
            fig = px.box(df, x='专业', y='期末考试分数', 
                        title='各专业期末成绩分布')
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, width='stretch')

    elif page == "成绩预测":
        st.markdown('<h2 class="section-header">成绩预测</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("输入学生信息")
            
            # 输入表单
            gender = st.selectbox("性别", ["男", "女"])
            major = st.selectbox("专业", df['专业'].unique())
            study_hours = st.slider("每周学习时长（小时）", 5, 40, 20)
            attendance = st.slider("上课出勤率", 0.5, 1.0, 0.85, 0.01)
            midterm_score = st.slider("期中考试分数", 0, 100, 80)
            homework_rate = st.slider("作业完成率", 0.5, 1.0, 0.85, 0.01)
            
            predict_button = st.button("预测成绩", type="primary")
        
        with col2:
            if predict_button:
                # 准备训练数据
                X = df[['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率']]
                y = df['期末考试分数']
                
                # 训练模型
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                # 随机森林模型
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                rf_model.fit(X_train, y_train)
                
                # 线性回归模型
                lr_model = LinearRegression()
                lr_model.fit(X_train, y_train)
                
                # 预测
                input_data = np.array([[study_hours, attendance, midterm_score, homework_rate]])
                rf_pred = rf_model.predict(input_data)[0]
                lr_pred = lr_model.predict(input_data)[0]
                
                # 显示预测结果
                st.subheader("预测结果")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("随机森林预测", f"{rf_pred:.1f}分")
                with col_b:
                    st.metric("线性回归预测", f"{lr_pred:.1f}分")
                
                # 模型性能
                rf_test_pred = rf_model.predict(X_test)
                lr_test_pred = lr_model.predict(X_test)
                
                rf_r2 = r2_score(y_test, rf_test_pred)
                lr_r2 = r2_score(y_test, lr_test_pred)
                
                st.subheader("模型性能")
                col_c, col_d = st.columns(2)
                with col_c:
                    st.metric("随机森林 R²", f"{rf_r2:.3f}")
                with col_d:
                    st.metric("线性回归 R²", f"{lr_r2:.3f}")
                
                # 特征重要性
                feature_importance = pd.DataFrame({
                    '特征': ['每周学习时长', '上课出勤率', '期中考试分数', '作业完成率'],
                    '重要性': rf_model.feature_importances_
                })
                
                fig = px.bar(feature_importance, x='重要性', y='特征', 
                           orientation='h', title='特征重要性分析')
                st.plotly_chart(fig, width='stretch')

else:
    st.error("无法加载数据，请检查数据文件是否存在")
