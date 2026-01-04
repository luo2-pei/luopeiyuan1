# 学生成绩数据生成与分析脚本
import pandas as pd
import numpy as np

def gen_student_data(n=100):
    # 生成学生样本数据
    np.random.seed(123)  # 固定随机种子保证结果可复现
    
    # 基础信息
    ids = [f"2023{str(i).zfill(6)}" for i in range(1, n+1)]
    genders = np.random.choice(['男', '女'], n, p=[0.6, 0.4])
    majors = np.random.choice(['工商管理', '人工智能', '财务管理', '电子商务'], n)
    
    # 学习相关数据
    study_hours = np.clip(np.random.normal(20, 8, n), 5, 40)
    attendance = np.clip(np.random.beta(8, 2, n), 0.5, 1.0)
    homework_rate = np.clip(np.random.beta(7, 2, n), 0.5, 1.0)
    
    # 成绩计算（带相关性）
    core_score = study_hours * 1.5 + attendance * 30 + homework_rate * 25 + np.random.normal(0, 10, n)
    midterm = np.clip(core_score + np.random.normal(0, 8, n), 0, 100)
    final = np.clip(core_score * 0.7 + midterm * 0.3 + np.random.normal(0, 5, n), 0, 100)
    
    # 构建数据框
    df = pd.DataFrame({
        '学号': ids,
        '性别': genders,
        '专业': majors,
        '每周学习时长（小时）': np.round(study_hours, 2),
        '上课出勤率': np.round(attendance, 2),
        '期中考试分数': np.round(midterm, 2),
        '作业完成率': np.round(homework_rate, 2),
        '期末考试分数': np.round(final, 2)
    })
    
    return df

def data_analysis(df):
    # 基础数据分析
    print("数据概览：")
    print(f"学生总数: {len(df)}")
    print(f"平均期末成绩: {df['期末考试分数'].mean():.1f}")
    print(f"成绩标准差: {df['期末考试分数'].std():.1f}")
    print("专业分布:")
    print(df['专业'].value_counts())
    
    print("\n相关性分析（与期末成绩）：")
    num_cols = ['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率', '期末考试分数']
    corr = df[num_cols].corr()['期末考试分数'].drop('期末考试分数')
    for col, val in corr.items():
        print(f"{col}: {val:.3f}")

if __name__ == "__main__":
    # 生成并保存数据
    print("生成学生样本数据...")
    df = gen_student_data(200)
    
    df.to_csv('student_data_demo.csv', index=False, encoding='utf-8-sig')
    print("数据已保存至 student_data_demo.csv")
    
    # 执行基础分析
    data_analysis(df)
    
    print("\n使用说明：")
    print("1. 启动应用：streamlit run first.py")
    print("2. 访问地址：http://localhost:8502")
    print("3. 侧边栏切换功能模块，成绩预测页可输入信息预测")
