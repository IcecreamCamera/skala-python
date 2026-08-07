# 이상치가 제거된 DataFrame(sales_100k.csv) df 사용 (시각화 통계검정 입력데이터로 사용, Pipeline의 학습 데이터 원본)
# region, category groupby 결과 적용된 result_polars사용 (카이 제곱 분할표 기반 변수로 활용 가능)
# test_3.py에 있음

# 1) EDA 시각화 4종 (2×2 서브플롯)
# fig, axes = plt.subplots(2,2)로 히스토그램+KDE / 박스플롯 / 월별 라인 / 상관 히트맵을 작성

# 2) 통계 검정 — t-test + 카이제곱
# 서울 vs 부산 평균 매출 차이를 t-test로, 지역×카테고리 독립성을 카이제곱 검정으로 확인

# 3) sklearn Pipeline 구성 + 저장
# ColumnTransformer + Pipeline을 완성하고 훈련·평가·저장·재로딩을 순서대로 수행

# 4) Plotly 인터랙티브 차트 저장
# 지역·카테고리별 총매출을 Plotly Express 막대 차트로 만들고 HTML로 저장

# Checkpoint
# - 2×2 서브플롯으로 4종 차트 구성 — 히스토그램·박스플롯·바차트·히트맵 (또는 유사 조합) 한 figure에 출력
# - 두 그룹(예: 성별·지역 등) 선택 후 scipy.stats.ttest_ind 적용, t통계량·p-value 출력 및 유의미 여부 해석 한 줄 출력
# - 두 범주형 변수(예: category·payment_method)로 분할표 생성 후 chi2_contingency 적용, p-value 출력 및 해석
# - 전처리 + 모델 1개 이상을 Pipeline 객체로 구성, fit·predict·score 실행 후 joblib으로 모델 파일 저장
# - Plotly 인터랙티브 차트 1개 이상 작성 후 .html파일로 저장

# 감점 대상(감점 점수)
# - 서브플롯 미사용 — 차트 4개를 개별 plt.show()로 따로 출력, fig, axes로 묶지 않은 경우 (-20)
# - p-value 해석 누락 — t-test·카이제곱 결과에서 수치만 출력하고 유의미 여부(p < 0.05) 판단, 코드·주석 없는 경우 (-20)
# - Pipeline 미사용 — 전처리와 모델을 개별 단계로 분리 실행하고 Pipeline 객체로 묶지 않은 경우(-20)
# - 모델 저장 누락 — joblib.dump() 없이 학습만 하고 .pkl 또는 .joblib 파일 미생성 (-20)
# - Plotly 차트 파일 미저장 — fig.show()로 화면 출력만 하고 .write_html() 미호출 (-20)

# 오류/예외에 대한 코드 반영도 하세요
# Python Code를 통한 이해관계자와의 Comment: 프로그램 전체 설명 및 변경내역(머리말), 함수/기능 설명(중간)

"""
===============================================================================
프로그램 설명:
- 본 프로그램은 sales_100k.csv 데이터를 기반으로 탐색적 데이터 분석(EDA),
  추론 통계 검정, 머신러닝 파이프라인 구축 및 시각화 리포트를 자동 생성합니다.
- 주요 기능:
  1) EDA 시각화 4종 (2x2 서브플롯): 히스토그램+KDE, 박스플롯, 월별 라인 차트, 상관관계 히트맵
  2) 통계 검정: 서울 vs 부산 매출 평균 차이 검정(t-test), 지역x카테고리 독립성 검정(카이제곱 검정)
  3) Scikit-learn Pipeline 구축: ColumnTransformer 전처리 + Regressor 학습, 평가, joblib 저장 및 재로딩
  4) Plotly 인터랙티브 차트: 지역 및 카테고리별 총매출 인터랙티브 막대 차트 생성 후 HTML 저장

변경내역:
- 2026-08-07: 최초 작성 - 2x2 서브플롯, t-test/카이제곱 통계검정, sklearn Pipeline, joblib 저장, Plotly HTML 저장 완료
- 데이터 정제: 결측치 수치형 평균대체, 범주형 최빈값 대체, IQR 방법 이상치 제거 적용
===============================================================================
"""

import os
import pandas as pd
import polars as pl
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 한글 폰트 설정 (Mac/Linux/Windows 호환)
plt.rc('font', family='AppleGothic' if os.name == 'posix' and 'darwin' in os.sys.platform else 'NanumGothic')
plt.rcParams['axes.unicode_minus'] = False


def load_and_preprocess_data():
    """
    [기능 0] 데이터 로딩, 결측치 처리 및 IQR 기반 이상치 제거
    - test_3.py의 전처리 로직을 계승하여 이상치가 제거된 데이터프레임(df) 및 polars 집계 결과 생성
    """
    try:
        # 파일 경로 유연한 탐색
        possible_paths = [
            "test/data/sales_100k.csv",
            "data/sales_100k.csv",
            os.path.join(os.path.dirname(__file__), "data", "sales_100k.csv")
        ] # 여러 경로 이용해보기
        csv_path = None
        for path in possible_paths:
            if os.path.exists(path):
                csv_path = path
                break
        
        if csv_path is None:
            raise FileNotFoundError("❌ sales_100k.csv 파일 경로를 찾을 수 없습니다.")

        df = pd.read_csv(csv_path)
        print(f"✅ CSV 파일 로딩 성공: {csv_path} (초기 행 수: {len(df)})")

        # 결측치 처리 (수치형: 평균, 범주형: 최빈값)
        if df["amount"].isnull().sum() > 0:
            mean_val = df["amount"].mean()
            df.fillna({"amount": mean_val}, inplace=True)
            print(f"- amount 결측치 {mean_val:.2f}로 채움")

        for col in ["region", "category", "payment_method", "customer_gender"]:
            if col in df.columns and df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]
                df.fillna({col: mode_val}, inplace=True)
                print(f"- {col} 결측치 '{mode_val}'로 채움")

        # IQR 방법 이상치 제거
        Q1 = df['amount'].quantile(0.25)
        Q3 = df['amount'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        before_rows = len(df)
        df = df[df['amount'].between(lower_bound, upper_bound)].copy()
        after_rows = len(df)
        print(f"✅ IQR 이상치 제거 완료: {before_rows}행 -> {after_rows}행 (범위: {lower_bound:.2f} ~ {upper_bound:.2f})")

        # Polars Lazy API를 활용한 region, category groupby 집계 (pratice_3)
        try:
            lf = (
                pl.scan_csv(csv_path)
                .with_columns([
                    pl.col("amount").fill_null(df["amount"].mean()),
                    pl.col("region").fill_null(df["region"].mode()[0]),
                    pl.col("category").fill_null(df["category"].mode()[0])
                ])
                .filter(pl.col("amount").is_between(lower_bound, upper_bound))
                .group_by(["region", "category"])
                .agg([
                    pl.col("amount").sum().alias("total"),
                    pl.col("amount").mean().alias("mean"),
                    pl.col("amount").count().alias("count")
                ])
                .sort("total", descending=True)
            )
            result_polars = lf.collect()
            print("✅ Polars Lazy API 집계(result_polars) 생성 성공")
        except Exception as pe:
            print(f"⚠️ Polars 집계 처리 중 경고: {pe}")
            result_polars = None

        return df, result_polars

    except Exception as e:
        print(f"❌ 데이터 전처리 단계 중 오류 발생: {e}")
        raise e


def visualize_eda_2x2(df):
    """
    [실습 1] EDA 시각화 4종 (2x2 서브플롯)
    - fig, axes = plt.subplots(2, 2)를 이용하여 단일 Figure 내에 4종 차트 작성
    1) 히스토그램 + KDE
    2) 카테고리별 박스플롯
    3) 월별 총매출 라인 차트
    4) 수치형 변수 상관관계 히트맵
    """
    try:
        print("\n=== [1] EDA 시각화 4종 (2x2 서브플롯) 작성 시작 ===")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Sales Data EDA Overview (2x2 Subplots)', fontsize=16, fontweight='bold')

        # 1) 히스토그램 + KDE
        sns.histplot(df['amount'], kde=True, ax=axes[0, 0], color='skyblue', bins=30)
        axes[0, 0].set_title('1) Sales Amount Distribution (Histogram + KDE)')
        axes[0, 0].set_xlabel('Amount')
        axes[0, 0].set_ylabel('Density / Count')

        # 2) 카테고리별 박스플롯
        sns.boxplot(x='category', y='amount', data=df, ax=axes[0, 1], palette='Set2')
        axes[0, 1].set_title('2) Amount Distribution by Category (Boxplot)')
        axes[0, 1].set_xlabel('Category')
        axes[0, 1].set_ylabel('Amount')

        # 3) 월별 라인 차트
        df_line = df.copy()
        df_line['order_date'] = pd.to_datetime(df_line['order_date'])
        df_line['year_month'] = df_line['order_date'].dt.to_period('M').astype(str)
        monthly_sales = df_line.groupby('year_month')['amount'].sum().reset_index()

        axes[1, 0].plot(monthly_sales['year_month'], monthly_sales['amount'], marker='o', color='crimson', linewidth=2)
        axes[1, 0].set_title('3) Monthly Total Sales Trend (Line Chart)')
        axes[1, 0].set_xlabel('Year-Month')
        axes[1, 0].set_ylabel('Total Sales Amount')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 4) 수치형 변수 상관 히트맵
        num_cols = df.select_dtypes(include=[np.number]).columns
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='Blues', ax=axes[1, 1], cbar=True)
        axes[1, 1].set_title('4) Numerical Features Correlation (Heatmap)')

        plt.tight_layout()
        output_fig_path = "eda_2x2_subplots.png"
        plt.savefig(output_fig_path, dpi=300)
        print(f"✅ 2x2 서브플롯 시각화 완성 및 이미지 저장 완료: {output_fig_path}")
        plt.show()

    except Exception as e:
        print(f"❌ 시각화 생성 중 오류 발생: {e}")


def perform_statistical_tests(df):
    """
    [실습 2] 통계 검정 - t-test 및 카이제곱 검정
    - t-test: 서울 vs 부산 평균 매출 차이 검정
    - 카이제곱: 지역(region) x 카테고리(category) 범주형 독립성 검정
    - p-value 출력 및 유의미 여부(p < 0.05) 해석 포함
    """
    try:
        print("\n=== [2] 통계 검정 (t-test & Chi-Square Test) ===")
        
        # 1) t-test (서울 vs 부산 평균 매출 차이)
        seoul_sales = df[df['region'] == '서울']['amount']
        busan_sales = df[df['region'] == '부산']['amount']

        t_stat, p_val_ttest = stats.ttest_ind(seoul_sales, busan_sales, equal_var=False)
        print("\n--- [t-test] 서울 vs 부산 평균 매출 차이 검정 ---")
        print(f"t-statistic: {t_stat:.4f}, p-value: {p_val_ttest:.6e}")
        
        # p-value 해석 판단 및 출력
        if p_val_ttest < 0.05:
            ttest_interpretation = "해석: p-value < 0.05 이므로 유의수준 5%에서 서울과 부산의 평균 매출 차이는 통계적으로 유의미합니다."
        else:
            ttest_interpretation = "해석: p-value >= 0.05 이므로 유의수준 5%에서 서울과 부산의 평균 매출 차이는 통계적으로 유의미하지 않습니다."
        print(ttest_interpretation)

        # 2) 카이제곱 검정 (지역 x 카테고리 독립성 검정)
        contingency_table = pd.crosstab(df['region'], df['category'])
        chi2_stat, p_val_chi2, dof, expected = stats.chi2_contingency(contingency_table)
        print("\n--- [Chi-Square Test] 지역 x 카테고리 독립성 검정 ---")
        print(f"Chi2 statistic: {chi2_stat:.4f}, p-value: {p_val_chi2:.6e}, 자유도: {dof}")

        # p-value 해석 판단 및 출력
        if p_val_chi2 < 0.05:
            chi2_interpretation = "해석: p-value < 0.05 이므로 유의수준 5%에서 지역과 카테고리는 상호 연관성이 있으며 독립적이지 않습니다."
        else:
            chi2_interpretation = "해석: p-value >= 0.05 이므로 유의수준 5%에서 지역과 카테고리는 통계적으로 독립적입니다."
        print(chi2_interpretation)

    except Exception as e:
        print(f"❌ 통계 검정 중 오류 발생: {e}")


def build_and_save_pipeline(df):
    """
    [실습 3] sklearn Pipeline 구성 + 훈련·평가·저장·재로딩
    - ColumnTransformer (수치형: Imputer+Scaler, 범주형: Imputer+OneHotEncoder)
    - Pipeline (ColumnTransformer + HistGradientBoostingRegressor <-이게 좋다고 하네요 RandomForest보다 빠르고 정확하다고 합니다.)
    - fit -> predict -> score -> joblib 저장 -> re-loading 검증
    """
    try:
        print("\n=== [3] sklearn Pipeline 구성, 훈련, 평가, 저장 및 재로딩 ===")
        
        # 특성(X) 및 타겟(y) 분리
        feature_cols = ['quantity', 'unit_price', 'customer_age', 'region', 'category', 'payment_method', 'customer_gender']
        X = df[feature_cols]
        y = df['amount']

        # 수치형 및 범주형 컬럼 파악
        num_features = ['quantity', 'unit_price', 'customer_age']
        cat_features = ['region', 'category', 'payment_method', 'customer_gender']

        # 수치형 전처리 파이프라인
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        # 범주형 전처리 파이프라인 (HistGradientBoostingRegressor 입력 호환을 위한 sparse_output=False)
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
        ])

        # ColumnTransformer 통합
        preprocessor = ColumnTransformer(transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ])

        # 전체 ML Pipeline 구성 (HistGradientBoostingRegressor)
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', HistGradientBoostingRegressor(random_state=42))
        ])

        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 훈련 (fit)
        print("Model Pipeline 훈련 중...")
        model_pipeline.fit(X_train, y_train)

        # 예측 (predict) 및 평가 (score)
        y_pred = model_pipeline.predict(X_test)
        r2 = model_pipeline.score(X_test, y_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print(f"✅ Pipeline 평가 결과 — R2 Score: {r2:.4f}, RMSE: {rmse:.2f}")

        # joblib 저장
        model_filename = "sales_pipeline.joblib"
        joblib.dump(model_pipeline, model_filename)
        print(f"✅ 파이프라인 모델 파일 저장 완료: {model_filename}")

        # 모델 재로딩 및 검증
        loaded_pipeline = joblib.load(model_filename)
        reloaded_pred = loaded_pipeline.predict(X_test)
        reloaded_r2 = loaded_pipeline.score(X_test, y_test)
        print(f"✅ 재로딩된 모델 검증 — R2 Score: {reloaded_r2:.4f} (기존 모델과 동일 여부: {np.isclose(r2, reloaded_r2)})")

    except Exception as e:
        print(f"❌ Pipeline 구성 및 저장 중 오류 발생: {e}")


def create_and_save_plotly_chart(df):
    """
    [기능 4] Plotly 인터랙티브 차트 생성 및 HTML 저장
    - 지역 및 카테고리별 총매출 집계
    - Plotly Express 막대 차트(px.bar) 작성
    - .write_html()로 HTML 파일 저장
    """
    try:
        print("\n=== [4] Plotly 인터랙티브 차트 작성 및 HTML 저장 ===")
        
        # 지역 및 카테고리별 총매출 집계
        df_grouped = df.groupby(['region', 'category'], as_index=False)['amount'].sum()

        # Plotly Express 막대 차트
        fig = px.bar(
            df_grouped,
            x='region',
            y='amount',
            color='category',
            barmode='group',
            title='지역 및 카테고리별 총매출 (Plotly Interactive Chart)',
            labels={'amount': '총매출 (Amount)', 'region': '지역 (Region)', 'category': '카테고리 (Category)'},
            template='plotly_white'
        )

        # HTML 파일로 저장
        html_filename = "plotly_sales_by_region_category.html"
        fig.write_html(html_filename)
        print(f"✅ Plotly 차트 HTML 저장 완료: {html_filename}")

    except Exception as e:
        print(f"❌ Plotly 차트 생성/저장 중 오류 발생: {e}")


# 최종 실행 함수
def main():
    """
    메인 실행 함수: 전체 워크플로우를 순차적으로 실행
    """
    print("=========================================================================")
    print("        [데이터 분석 & 머신러닝 파이프라인 전체 프로세스 시작]          ")
    print("=========================================================================")
    
    # 0) 데이터 로딩 및 이상치 제거
    df, result_polars = load_and_preprocess_data()
    
    if df is not None and not df.empty:
        # 1) EDA 2x2 서브플롯 시각화
        visualize_eda_2x2(df)
        
        # 2) 통계 검정 (t-test & 카이제곱)
        perform_statistical_tests(df)
        
        # 3) sklearn Pipeline 구성, fit, score, joblib 저장 & 재로딩
        build_and_save_pipeline(df)
        
        # 4) Plotly 인터랙티브 차트 작성 및 HTML 저장
        create_and_save_plotly_chart(df)
        
        print("\n=========================================================================")
        print("        [전체 데이터 분석 및 파이프라인 프로세스가 성공적으로 완료되었습니다.]   ")
        print("=========================================================================")
    else:
        print("❌ 유효한 DataFrame이 준비되지 않아 이후 단계를 중단합니다.")


if __name__ == "__main__":
    main()