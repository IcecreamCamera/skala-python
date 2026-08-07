# 프로그램 설명: Adult Census Income 데이터셋을 활용한 End2End 데이터 분석 파이프라인
# 기능: Pandas/Polars 로딩 비교, 결측치 처리, 통계 분석, 가설 검정, ML 파이프라인 구축 및 평가, 분석 결과 리포트 자동 생성
# 작성자: 서경덕

import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import plotly.express as px
from pathlib import Path
import platform
import warnings

# 불필요한 경고 메시지 숨김 처리
warnings.filterwarnings('ignore')

# OS별 한글 폰트 설정
if platform.system() == 'Darwin':
    plt.rc('font', family='AppleGothic')
elif platform.system() == 'Windows':
    plt.rc('font', family='Malgun Gothic')
plt.rcParams['axes.unicode_minus'] = False

# 파일 저장 경로 상수화
FILE_PATH = "adult_census.csv"
REPORT_PATH = "report.md"
MODEL_PATH = "adult_pipeline_model.joblib"

def prepare_and_eda():
    # 1. 데이터 준비 및 로딩
    print("========== [1] 데이터 로딩 및 EDA ==========")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    cols = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]

    # 강의 기준 코드 엄격 적용 (na_values=" ?")
    df_pd = pd.read_csv(url, header=None, names=cols, na_values=" ?", skipinitialspace=True)

    # Polars 비교를 위한 로컬 캐싱
    df_pd.to_csv(FILE_PATH, index=False)
    df_pl = pl.read_csv(FILE_PATH)

    print(f"* Pandas 로딩 데이터 크기: {df_pd.shape}")
    print(f"* Polars 로딩 데이터 크기: {df_pl.shape}")

    # 2. 결측치 및 중복 처리
    initial_len = len(df_pd)
    df_pd = df_pd.dropna().drop_duplicates().copy()
    final_len = len(df_pd)
    print(f"* 정제 완료: {initial_len}행 -> {final_len}행 (결측/중복 제거)")

    # 3. 기본 EDA 출력
    print("\n[EDA: 데이터셋 요약 정보]")
    df_pd.info()

    # 종속변수(Target) 안정적 생성: 공백이나 특수문자 포함 여부에 대비하여 문자열 포함 검사 수행
    df_pd['income_target'] = df_pd['income'].astype(str).str.contains('>50K').astype(int)

    return df_pd

def create_visualizations_2(df):
    print("\n========== [2] 시각화 생성 및 저장 ==========")

    # 1. Seaborn 정적 차트: 직업군(occupation)별 소득 수준 누적 바 차트
    plt.figure(figsize=(12, 6))
    
    # 직업군과 소득 기준 정렬을 위해 countplot 활용 (인기도 순 정렬)
    order = df['occupation'].value_counts().index
    
    # multiple="fill" 옵션으로 각 직업군 내 고소득자(>50K)의 비율을 100% 기준으로 시각화
    sns.histplot(
        data=df, 
        y='occupation', 
        hue='income', 
        multiple='fill', 
        stat='proportion',
        discrete=True,
        shrink=0.8
    )
    
    plt.title('직업군(Occupation)별 소득 수준 비율 (100% 기준)', fontsize=14)
    plt.xlabel('비율(Proportion)')
    plt.ylabel('직업군(Occupation)')
    plt.axvline(0.5, color='red', linestyle='--', alpha=0.5) # 50% 가이드라인
    plt.tight_layout()
    plt.savefig('seaborn_occupation_income.png')
    print("* Seaborn 정적 차트 저장 완료: 'seaborn_occupation_income.png'")

    # 2. Plotly 인터랙티브 차트: 인종(race) 및 성별(sex)에 따른 소득 분포 트리맵
    # 대용량 시각화 최적화를 위해 그룹화 후 카운트 데이터 생성
    df_grouped = df.groupby(['race', 'sex', 'income']).size().reset_index(name='인구수')
    
    fig = px.treemap(
        df_grouped,
        path=['race', 'sex', 'income'],  # 계층 구조 설정 (인종 -> 성별 -> 소득수준)
        values='인구수',
        color='income',
        color_discrete_map={'<=50K': '#3498db', '>50K': '#e74c3c'}, # 소득별 색상 직관적 지정
        title='인종 및 성별에 따른 소득 수준 트리맵 분포 (클릭하여 확대 가능)'
    )
    
    fig.update_layout(margin=dict(t=50, l=25, r=25, b=25))
    fig.write_html('plotly_race_income.html')
    print("* Plotly 인터랙티브 차트 저장 완료: 'plotly_race_income.html'")

def create_visualizations(df):
    # 시각화 (정적 1종, 인터랙티브 1종) 및 파일 저장
    print("\n========== [2] 시각화 생성 및 저장 ==========")

    # 1. Seaborn (분포 및 그룹 비교)
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='age', hue='income', kde=True, bins=30)
    plt.title('소득 수준별 연령 분포', fontsize=14)
    plt.xlabel('연령(Age)')
    plt.ylabel('빈도(Count)')
    plt.tight_layout()
    plt.savefig('seaborn_age_income.png')
    print("* Seaborn 정적 차트 저장 완료: 'seaborn_age_income.png'")

    # 2. Plotly (변수 간 상관관계 확인용 산점도, 메모리 확보를 위한 샘플링)
    sample_df = df.sample(n=1000, random_state=42)
    fig = px.scatter(
        sample_df,
        x='age',
        y='hours-per-week',
        color='income',
        title='연령 및 주당 근무시간 분포',
        labels={'age': '연령', 'hours-per-week': '주당 근무시간'}
    )
    fig.write_html('plotly_scatter.html')
    print("* Plotly 인터랙티브 차트 저장 완료: 'plotly_scatter.html'")

def run_statistics(df, report_file):
    # 기술통계, 상관계수 산출 및 가설 검정 진행
    print("\n========== [3] 통계 분석 ==========")

    # 1. 기술통계 및 변수 간 상관계수 출력
    desc_stats = df[['age', 'education-num', "capital-gain", "workclass", "capital-loss",'hours-per-week']].describe()
    corr_matrix = df[['age', 'education-num', "capital-gain", "workclass", "capital-loss",'hours-per-week', 'income_target']].corr()

    print("[주요 수치형 변수 기술통계]")
    print(desc_stats)
    print("\n[변수 간 상관계수]")
    print(corr_matrix)

    # 2. t-test (독립표본 t검정): 고소득자와 저소득자의 연령 차이
    group_high = df[df['income_target'] == 1]['age']
    group_low = df[df['income_target'] == 0]['age']

    t_stat, p_val = stats.ttest_ind(group_high, group_low, equal_var=False)
    print(f"\n[T-test 결과] 통계량: {t_stat:.4f}, p-value: {p_val:.4e}")

    # 3. p-value 해석
    if p_val < 0.05:
        ttest_msg = "p-value가 0.05 미만이므로 소득 수준에 따른 연령 차이는 통계적으로 유의미합니다."
    else:
        ttest_msg = "p-value가 0.05 이상이므로 소득 수준에 따른 연령 차이는 통계적으로 유의미하지 않습니다."
    print(f"해석: {ttest_msg}")

    # 리포트 기록
    report_file.write("## 1. 통계 분석 결과\n\n")
    report_file.write("### 주요 변수 기술통계\n")
    report_file.write(desc_stats.to_markdown() + "\n\n")
    report_file.write("### 변수 간 상관계수\n")
    report_file.write(corr_matrix.to_markdown() + "\n\n")
    report_file.write("### T-test 가설 검정 (소득 그룹 간 연령 차이)\n")
    report_file.write(f"- 통계량: {t_stat:.4f}\n")
    report_file.write(f"- p-value: {p_val:.4e}\n")
    report_file.write(f"- **해석:** {ttest_msg}\n\n")

def execute_ml_pipeline(df, report_file):
    # Pipeline 객체를 활용한 전처리 및 모델 학습 자동화
    print("\n========== [4] ML 파이프라인 구성 및 평가 ==========")

    # 학습에 사용할 피처 분리 (범주형, 수치형 혼합 구성)
    X = df[['age', 'education-num', 'hours-per-week', 'sex', 'workclass']]
    y = df['income_target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 전처리 트랜스포머 구성
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['age', 'education-num', 'hours-per-week']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['sex', 'workclass'])
        ])

    # Pipeline 객체로 전처리기와 모델(RandomForest) 결합
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=50, random_state=42))
    ])

    # 학습 및 평가
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"* 모델 정확도(Accuracy): {acc:.4f}")
    print(f"* F1 Score: {f1:.4f}")

    # 모델 저장
    joblib.dump(pipeline, MODEL_PATH)
    print(f"* 파이프라인 모델 파일 저장 완료: '{MODEL_PATH}'")

    # 리포트 기록
    report_file.write("## 2. ML 파이프라인 평가 결과\n\n")
    report_file.write("- **모델:** RandomForestClassifier 결합 파이프라인\n")
    report_file.write(f"- **정확도(Accuracy):** {acc:.4f}\n")
    report_file.write(f"- **F1 Score:** {f1:.4f}\n")
    report_file.write(f"- **산출 파일:** `{MODEL_PATH}`\n")

def main():
    # 전체 분석 파이프라인 실행 및 마크다운 파일 생성
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("# 성인 소득 데이터(Adult Census) End2End 분석 리포트\n\n")

        df = prepare_and_eda()
        create_visualizations(df)
        create_visualizations_2(df)
        run_statistics(df, f)
        execute_ml_pipeline(df, f)

    print("\n========== [5] 자동화 완료 ==========")
    print(f"* 마크다운 리포트 생성 완료: '{REPORT_PATH}'")

if __name__ == "__main__":
    main()