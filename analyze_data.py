# 学生成绩数据统计分析脚本
import pandas as pd
import numpy as np

def analyze_student_data():
    # 读取学生数据文件
    df = pd.read_csv('student_data_adjusted_rounded.csv')
    
    # 基础数据概览
    print("学生数据分析报告")
    print("-" * 20)
    print(f"数据总量：{len(df)} 名学生")
    print(f"字段数量：{len(df.columns)} 个")
    
    # 基本统计信息
    print("\n基本统计信息：")
    print(f"平均期末成绩：{df['期末考试分数'].mean():.1f}分")
    print(f"期末成绩标准差：{df['期末考试分数'].std():.1f}")
    print(f"期末成绩最高分：{df['期末考试分数'].max()}分")
    print(f"期末成绩最低分：{df['期末考试分数'].min()}分")
    
    print(f"\n平均期中成绩：{df['期中考试分数'].mean():.1f}分")
    print(f"平均学习时长：{df['每周学习时长（小时）'].mean():.1f}小时/周")
    print(f"平均出勤率：{df['上课出勤率'].mean():.1%}")
    print(f"平均作业完成率：{df['作业完成率'].mean():.1%}")
    
    # 专业分布
    print("\n专业分布：")
    major_counts = df['专业'].value_counts()
    for major, count in major_counts.items():
        percentage = count / len(df) * 100
        print(f"{major}：{count}人，占比{percentage:.1f}%")
    
    # 性别分布
    print("\n性别分布：")
    gender_counts = df['性别'].value_counts()
    for gender, count in gender_counts.items():
        percentage = count / len(df) * 100
        print(f"{gender}：{count}人，占比{percentage:.1f}%")
    
    # 各专业平均成绩
    print("\n各专业平均期末成绩：")
    major_avg_scores = df.groupby('专业')['期末考试分数'].mean()
    for major, avg_score in major_avg_scores.items():
        print(f"{major}：{avg_score:.1f}分")
    
    # 成绩分布
    print("\n成绩分布：")
    score_ranges = [
        (90, 101, "优秀"),  # 包含100分
        (80, 90, "良好"), 
        (70, 80, "中等"),
        (60, 70, "及格"),
        (0, 60, "不及格")
    ]
    
    for min_score, max_score, level in score_ranges:
        count = len(df[(df['期末考试分数'] >= min_score) & (df['期末考试分数'] < max_score)])
        percentage = count / len(df) * 100
        print(f"{level}（{min_score}-{max_score-1 if max_score>100 else max_score}分）：{count}人，占比{percentage:.1f}%")
    
    # 相关性分析
    print("\n各指标与期末成绩相关性：")
    numeric_cols = ['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率']
    corr = df[numeric_cols + ['期末考试分数']].corr()['期末考试分数']
    for col in numeric_cols:
        print(f"{col}：{corr[col]:.3f}")
    
    # 高分学生特征
    print("\n高分学生（≥90分）特征：")
    high_scorers = df[df['期末考试分数'] >= 90]
    print(f"人数：{len(high_scorers)}人")
    print(f"平均学习时长：{high_scorers['每周学习时长（小时）'].mean():.1f}小时/周")
    print(f"平均出勤率：{high_scorers['上课出勤率'].mean():.1%}")
    print(f"平均作业完成率：{high_scorers['作业完成率'].mean():.1%}")
    
    # 低分学生特征
    print("\n低分学生（<60分）特征：")
    low_scorers = df[df['期末考试分数'] < 60]
    print(f"人数：{len(low_scorers)}人")
    print(f"平均学习时长：{low_scorers['每周学习时长（小时）'].mean():.1f}小时/周")
    print(f"平均出勤率：{low_scorers['上课出勤率'].mean():.1%}")
    print(f"平均作业完成率：{low_scorers['作业完成率'].mean():.1%}")
    
    return df

if __name__ == "__main__":
    df = analyze_student_data()
