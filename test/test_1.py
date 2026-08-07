# 1) 리스트/딕셔너리 컴프리헨션 Python_Practice1_Data.json(Sales)
# 리스트에서
# ① amount ≥ 1000인 거래만 필터링하고,
# ② 지역별 총매출 dict를 컴프리헨션으로 계산
# 이 파일은 첫번째 실습입니다.


import json # json 불러오기

file_path = "test/data/Python_Practice1_Data.json"

# (1)
try:
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
except FileNotFoundError:
    print(f"파일을 찾을 수 없습니다: {file_path}") #예외처리

filtered_data = [item for item in data if item["amount"] >= 1000] # comprehension 사용
print("거래량 1000 이상인 거래:\n", filtered_data)
print("\n")

# (2)
from collections import defaultdict
region = defaultdict(list)     # region에 빈값을 넣은 리스트 삽입

for item in data:
    region[item["region"]].append(item["amount"]) 

total_sales = {region: sum(amounts_list) for region, amounts_list in region.items()}
print("지역별 총매출\n", total_sales)
print("\n")


# 2) Counter + defaultdict
# Counter로 지역별 거래 건수를, defaultdict로 카테고리별 amount 리스트

from collections import Counter

region_count = Counter([item["region"] for item in data])

category_amounts = defaultdict(list)
for item in data:
    category_amounts[item["category"]].append(item["amount"])

print("지역별 거래 건수 (Counter):\n", dict(region_count))
print("카테고리별 amount 리스트\n", dict(category_amounts))
print("\n")


# 3) 제너레이터 — 메모리 비교
# amount > 1000 인 행만 yield 하는 제너레이터를 작성하고, 리스트 버전과 메모리 크기를 비교

import sys

# 제너레이터
def generator(sales):
        for i in sales:
            if i["amount"] > 1000:
                yield i
# 메모리 절약: 한 번에 한 행씩
list_ver = [i for i in data if i["amount"] > 1000]

gen_ver = generator(data)

print(f"리스트 버전 메모리: {sys.getsizeof(list_ver)} bytes")

print(f"제너레이터 버전 메모리: {sys.getsizeof(gen_ver)} bytes")
print("\n")

# 4) 종합 - 월별 카테고리 매출 집계
# sales 데이터를 month·category 기준으로 그룹핑해 총매출 dict를 완성
# (컴프리헨션 + defaultdict)

sales_map = defaultdict(list)
for item in data:
    key = (item['month'], item["category"])
    sales_map[key].append(item["amount"])

total_sales_monca = {key: sum(amounts) for key, amounts in sales_map.items()}

print("월, 카테고리별 총매출\n")
print(total_sales_monca)