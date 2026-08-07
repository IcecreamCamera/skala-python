# 1) Pandas EDA 기초 탐색 + 이상치 처리
# sales_100k.csv를 로딩하고 기본 EDA를 수행한 뒤 IQR 방법으로 이상치를 제거
# between(Q1-1.5*IQR, Q3+1.5*IQR)은 IQR 기준 정상 범위를 의미합니다

# 2) Pandas groupby named aggregation
# region·category별 총매출·평균·건수를 named aggregation으로 계산하고 총매출 내림차순으로 정렬
# named aggregation: total=('amount','sum') 형태로 결과 컬럼명을 직접 지정


# 3) Polars Lazy API로 동일 집계 작성
# 2번 실습과 동일한 집계를 Polars Lazy API로 작성
# scan_csv → filter → group_by → agg → sort → collect

# 4) DuckDB SQL + 세 도구 성능 비교
# DuckDB로 동일 집계를 SQL로 작성하고, timeit으로 세 도구의 실행 시간을 비교

# check point
# df.info(), isnull().sum() 출력 후 IQR 방법으로 이상치 제거, 제거 전·후 행 수 출력
# region·category별 total·mean·count named aggregation으로 계산, 총매출 내림차순 정렬
# scan_csv → filter → group_by → agg →sort → collect 체인 완성 및 결과 출력
# 동일 집계를 SQL GROUP BY로 작성, 결과 DataFrame으로 출력
# timeit으로 세 도구 실행 시간 측정, 동일 반복 횟수로 결과 출력

# 감점 대상
# IQR 공식 오류 — Q1 - 1.5*IQR / Q3 + 1.5*IQR 범위 잘못 적용(-20)
# named aggregation 미사용 — agg({'amount': 'sum'}) 방식으로 결과 컬럼명이 지정되지 않은 경우 (-20)
# Polars Eager 사용 — scan_csv 대신 read_csv 사용으로 Lazy API 미적용 (-20)
# collect() 누락 — Polars 체인 끝에 collect() 없이 LazyFrame 상태로 제출 (-20)
# timeit 반복 횟수 미통일 — 세 도구의number 값이 달라 공정 비교 불가한 경우 (-20)

# 오류/예외 처리도 넣으세요
#Python Code를 통한 이해관계자와의 Comment: 프로그램 전체 설명 및 변경내역(머리말), 함수/기능 설명(중간)

"""
프로그램 설명:
- sales_100k.csv 데이터를 불러와 기본 EDA 수행
- IQR 방법으로 이상치 제거
- Pandas groupby named aggregation으로 집계
- Polars Lazy API로 동일 집계
- DuckDB SQL로 동일 집계
- timeit으로 세 도구 성능 비교

변경내역:
- IQR 계산 공식 검증 및 적용
- named aggregation 사용
- Polars Lazy API(scan_csv → filter → group_by → agg → sort → collect) 적용
- DuckDB SQL GROUP BY 작성
- timeit 반복 횟수 동일하게 설정
- 오류 처리 강화 (파일 없음, 컬럼 누락, 타입 오류, SQL 오류 등)
"""


import pandas as pd
import polars as pl
import duckdb
import timeit

# -------------------------------
# 1) Pandas EDA 기초 탐색 + 이상치 처리
# -------------------------------
try:
    # CSV 파일 로딩
    try:
        csv_path = "test/data/sales_100k.csv"
        df = pd.read_csv(csv_path)
        print("CSV 파일 로딩 성공!")
    except FileNotFoundError:
        raise FileNotFoundError("❌ sales_100k.csv 파일을 찾을 수 없습니다.")
    except pd.errors.EmptyDataError:
        raise ValueError("❌ CSV 파일이 비어 있습니다.")
    except pd.errors.ParserError:
        raise ValueError("❌ CSV 파싱 오류 발생 (구분자 확인 필요).")
    except UnicodeDecodeError:
        raise ValueError("❌ 인코딩 문제 발생 (encoding 옵션 확인 필요).")

    # 데이터 기본 정보 출력
    print("=== 기본 정보 ===")
    print(df.info())

    # 결측치 개수 확인
    print("\n=== 결측치 개수 ===")
    print(df.isnull().sum())

    # 결측치 처리
    try:
    # 수치형 컬럼: 평균으로 채우기
        if df["amount"].isnull().sum() > 0:
            mean_val = df["amount"].mean()
            df.fillna({"amount": mean_val}, inplace=True)  # 평균대체
            print(f"amount 결측치 {mean_val:.2f}로 채움")

    # 범주형 컬럼: 최빈값(mode)으로 채우기
        for col in ["region", "category"]:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]  # 최빈값 대체
                df.fillna({col:mode_val}, inplace=True)  
                print(f"{col} 결측치 '{mode_val}'로 채움")

        print("\n=== 결측치 처리 후 개수 ===")
        print(df.isnull().sum())

    except Exception as e:
        print("결측치 처리 오류:", e)

    # IQR 계산 (Q1, Q3, IQR)
    Q1 = df['amount'].quantile(0.25) #Q1 설정
    Q3 = df['amount'].quantile(0.75) #Q3 설정
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    print(f"\nIQR 기준 정상 범위: {lower_bound:.2f} ~ {upper_bound:.2f}")

    # 이상치 제거 전/후 행 수 비교
    before_rows = len(df)   # 이전 행 개수
    df = df[df['amount'].between(lower_bound, upper_bound)]  # lower bound와 upper bound 사이 값만 추출
    after_rows = len(df)    # 제거 후 행 개수

    print(f"제거 전 행 수: {before_rows}, 제거 후 행 수: {after_rows}")
except Exception as e:
    print("EDA 단계 오류:", e)

# -------------------------------
# 2) Pandas groupby named aggregation
# -------------------------------
try:
    # region, category별 집계 (총매출, 평균, 건수)
    result_pandas = (
        df.groupby(['region', 'category'])    # 지역, 카테고리별 총매출, 평균, 건수
            .agg(total=('amount', 'sum'),
                mean=('amount', 'mean'),
                count=('amount', 'count'))
            .sort_values('total', ascending=False)  # 총매출 내림차순 정렬
    )
    print("\n=== Pandas 집계 결과 ===")
    print(result_pandas.head())

except Exception as e:
    print("Pandas 집계 오류:", e)

# -------------------------------
# 3) Polars Lazy API로 동일 집계 작성
# -------------------------------
try:
    # LazyFrame 생성 및 체인 적용
    lf = (
        pl.scan_csv(csv_path)  # Lazy API: scan_csv 사용
        .filter(pl.col("amount").is_between(lower_bound, upper_bound))  # 이상치 제거
        # 결측치 처리
        .with_columns([
            pl.col("amount").fill_null(pl.col("amount").mean()),  # 평균 대체
            pl.col("region").fill_null(
                pl.col("region").mode().first()  # 최빈값 대체 (Polars 1.0 이상 지원)
            ),
            pl.col("category").fill_null(
                pl.col("category").mode().first()
            )
        ])
        .group_by(["region", "category"])  # 그룹화
        .agg([
            pl.col("amount").sum().alias("total"),
            pl.col("amount").mean().alias("mean"),
            pl.col("amount").count().alias("count")
        ])
        .sort("total", descending=True)  # 총매출 내림차순 정렬
    )

    # collect()로 실행 결과 materialize
    result_polars = lf.collect()
    print("\n=== Polars 집계 결과 ===")
    print(result_polars.head())

except Exception as e:
    print("Polars 집계 오류:", e)

# -------------------------------
# 4) DuckDB SQL + 세 도구 성능 비교
# -------------------------------

# DuckDB SQL

try:
    # DuckDB 연결 및 테이블 생성
    con = duckdb.connect()
    con.execute("CREATE TABLE sales AS SELECT * FROM read_csv_auto(?)", [csv_path])

    # 1. amount 평균값 및 region, category 최빈값 구하기
    mean_val_duck = con.execute("SELECT AVG(amount) FROM sales").fetchone()[0]
    region_mode_duck = con.execute("SELECT MODE() WITHIN GROUP (ORDER BY region) FROM sales").fetchone()[0]
    category_mode_duck = con.execute("SELECT MODE() WITHIN GROUP (ORDER BY category) FROM sales").fetchone()[0]

    # 2. DuckDB 쿼리: 범주형/수치형 결측치 모두 COALESCE 처리 후 IQR 필터링
    query = f"""
        WITH cleaned AS (
            SELECT 
                COALESCE(region, '{region_mode_duck}') AS region,
                COALESCE(category, '{category_mode_duck}') AS category,
                COALESCE(amount, {mean_val_duck}) AS amount
            FROM sales
        )
        SELECT 
            region, 
            category,
            SUM(amount) AS total,
            AVG(amount) AS mean,
            COUNT(amount) AS count
        FROM cleaned
        WHERE amount BETWEEN {lower_bound} AND {upper_bound}
        GROUP BY region, category
        ORDER BY total DESC;
    """
    result_duckdb = con.execute(query).fetchdf()
    print("\n=== DuckDB 집계 결과 ===")
    print(result_duckdb.head())

except Exception as e:
    print("DuckDB 집계 오류:", e)


# 성능 비교 (timeit)

try:
    number = 100  # 측정 반복 횟수

    # 1. Pandas 측정
    # 매번 'df'에 대해 전처리(결측치/IQR)부터 groupby까지 수행
    def run_pandas():
        # 결측치 채우기
        df_temp = df.copy()
        df_temp.fillna({'amount': mean_val, 'region': df['region'].mode()[0], 'category': df['category'].mode()[0]}, inplace=True)
        # IQR 필터링
        df_temp = df_temp[df_temp['amount'].between(lower_bound, upper_bound)]
        # GroupBy
        return (
            df_temp.groupby(['region', 'category'])
            .agg(total=('amount', 'sum'), mean=('amount', 'mean'), count=('amount', 'count'))
            .sort_values('total', ascending=False)
        )

    # 2. Polars 측정
    # Lazy Pipeline 생성부터 collect()까지 포함
    def run_polars():
        return (
            pl.scan_csv(csv_path)
            .with_columns([
                pl.col("amount").fill_null(mean_val),
                pl.col("region").fill_null(pl.col("region").mode().first()),
                pl.col("category").fill_null(pl.col("category").mode().first())
            ])
            .filter(pl.col("amount").is_between(lower_bound, upper_bound))
            .group_by(["region", "category"])
            .agg([
                pl.col("amount").sum().alias("total"),
                pl.col("amount").mean().alias("mean"),
                pl.col("amount").count().alias("count")
            ])
            .sort("total", descending=True)
            .collect()
        )

    # 3. DuckDB 측정
    # DuckDB가 CSV 파일에서 직접 읽어 SQL을 처리하는 전체 과정 측정
    def run_duckdb():
        return con.execute(query).fetchdf()

    # --- 워밍업 (Warm-up) 1회 실행 ---
    run_pandas()
    run_polars()
    run_duckdb()

    # --- 실제 측정 (평균 실행 시간 초 단위) ---
    t_pandas = timeit.timeit(run_pandas, number=number) / number
    t_polars = timeit.timeit(run_polars, number=number) / number
    t_duckdb = timeit.timeit(run_duckdb, number=number) / number

    print("\n=== 평균 실행 시간 (초/1회) ===")
    print(f"Pandas : {t_pandas:.6f} 초")
    print(f"Polars : {t_polars:.6f} 초")
    print(f"DuckDB : {t_duckdb:.6f} 초")

except Exception as e:
    print("성능 비교 오류:", e)
finally:
    try:
        con.close()
    except:
        pass