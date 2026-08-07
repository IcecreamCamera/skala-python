# safe_load_csv 동작 + assert None 통과
# ValidationError 발생 시 오류 내용 출력
# valid 4건 / errors 3건 assert 통과
# 재로딩 후 len(reloaded)==4 통과

#hello
# 1) 예외 처리 + 파일 읽기
# 함수명 : safe_load_csv()
# 완성파일 없으면 None 반환·logger.error , 성공 시 dict 리스트 반환·logger.info, finally에서 '로딩 종료' 출력

import csv
import json
import logging

file_path = "test/data/Python_Practice1_Data.json"

logging.basicConfig(level = logging.INFO, format = "%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def safe_load_json(file_path: str):
    try:
        with open(file_path, mode = "r", encoding = 'utf-8') as file:
            data = json.load(file)
        logger.info(f"성공: {file_path} 파일 로딩 완료")
        return data
    # 파일이 없을 때
    except FileNotFoundError:
        logger.error(f"오류: {file_path} 파일이 존재하지 않습니다.")
        return None
    # 파일은 있으나 JSON 형식이 깨져있거나 내용이 없을 때
    except json.JSONDecodeError:
        logger.error(f"오류: {file_path} 파일의 JSON 형식이 올바르지 않거나 비어있습니다.")
        return None
    finally:
        print("로딩 끝")

# 테스트 ㄱㄱ
#파일 없어야 통과
result_fail = safe_load_json("non_existent_file.json")
assert result_fail is None
#파일 있어야 통과
result_success = safe_load_json(file_path)
assert result_success is not None 

# 2) Pydantic v2 스키마 정의
# SalesRecord 모델을 완성
# month·region: 비어있으면 안 됨
# amount: 0 초과
# category: 없어도 됨

from typing import Optional, List, Tuple
from pydantic import BaseModel, Field, field_validator, ValidationError

file_path = "test/Python_Practice1_Data.json"

class SalesRecord(BaseModel):
    month: str
    region: str
    amount: float = Field(..., gt=0)   # 0 초과여야 함
    category: Optional[str] = None     # 없어도 됨 (null 또는 키 자체가 없어도 OK)

    @field_validator("month", "region")
    @classmethod
    def not_empty(cls, v: str, info):
        if v is None or v.strip() == "":
            raise ValueError(f"{info.field_name} 값은 비어있을 수 없습니다.")
        return v


# 안전한 JSON 로딩 함수

def safe_load_json(filepath: str) -> Tuple[List[SalesRecord], List[dict]]:
    
    # JSON 파일(list of dict)을 읽어서
    # 유효한 레코드는 SalesRecord 객체로 valid 리스트에
    # 유효하지 않은 레코드는 원본 데이터 + 에러 정보를 errors 리스트에 담아 반환
    
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    valid: List[SalesRecord] = []
    errors: List[dict] = []

    for i, record in enumerate(data):
        try:
            validated = SalesRecord(**record)
            valid.append(validated)
        except ValidationError as e:
            errors.append({
                "index": i,
                "record": record,
                "error": e
            })

    return valid, errors

# 3) 검증 파이프라인 (valid / errors 분리)
# raw_data를 순회하며 SalesRecord로 변환
# 성공→valid, 실패→errors({row, error}) 리스트
def validate_records(raw_data: list) -> Tuple[List[SalesRecord], List[dict]]:
    # raw_data(list of dict)를 순회하며 SalesRecord로 변환.
    # 성공하면 valid 리스트에, 실패하면 {row, error} 형태로 errors 리스트에 담는다.
    valid: List[SalesRecord] = []
    errors: List[dict] = []

    for row in raw_data:
        try:
            record = SalesRecord(**row)
            valid.append(record)
        except ValidationError as e:
            errors.append({
                "row": row,
                "error": e
            })
    return valid, errors

# 4) 결과 파일 저장 + 재로딩 확인
# valid 레코드를 CSV로, errors를 JSON으로 저장하고 다시 읽어 건수를 검증




def save_valid_to_csv(valid: List[SalesRecord], filepath: str):
    """valid 레코드를 CSV 파일로 저장"""
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["month", "region", "amount", "category"])
        writer.writeheader()
        for record in valid:
            writer.writerow(record.model_dump())  # pydantic v2: dict 변환


def save_errors_to_json(errors: List[dict], filepath: str):
    """errors를 JSON 파일로 저장 (ValidationError는 문자열로 변환해야 저장 가능)"""
    serializable_errors = []
    for err in errors:
        serializable_errors.append({
            "row": err["row"],
            "error": err["error"].errors()  # ValidationError -> list[dict]로 변환
        })

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serializable_errors, f, ensure_ascii=False, indent=2)


def reload_csv(filepath: str) -> list:
    """CSV 재로딩"""
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def reload_json(filepath: str) -> list:
    """JSON 재로딩"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# 실행 / 테스트

if __name__ == "__main__":
    filepath = file_path  # 교수님이 주신 JSON 파일 경로로 변경

    valid, errors = safe_load_json(filepath)

    # None 통과 확인 (에러 없이 함수가 정상적으로 리턴됐는지)
    assert valid is not None
    assert errors is not None

    # ValidationError 발생 시 오류 내용 출력
    for err in errors:
        print(f"[레코드 {err['index']}] 오류 발생")
        print(f"원본 데이터: {err['record']}")
        print(err["error"])
        print("-" * 50)

    print(f"\n valid: {len(valid)}건 / errors: {len(errors)}건")

    # 3번 문제 추가부분
    raw = json.load(open(file_path, encoding="utf-8"))
    valid, errors = validate_records(raw)
    print("valid:", len(valid), "/ errors:", len(errors))


    # 4번 문제 추가부분
    save_valid_to_csv(valid, "valid_records.csv")
    save_errors_to_json(errors, "error_records.json")

    reloaded_csv = reload_csv("valid_records.csv")
    reloaded_json = reload_json("error_records.json")

    assert len(reloaded_csv) == len(valid), (
        f"CSV 재로딩 개수 불일치: {len(reloaded_csv)} != {len(valid)}"
    )
    assert len(reloaded_json) == len(errors), (
        f"JSON 재로딩 개수 불일치: {len(reloaded_json)} != {len(errors)}"
    )

    print(f"✅ CSV 저장/재로딩 통과: {len(reloaded_csv)}건")
    print(f"✅ JSON 저장/재로딩 통과: {len(reloaded_json)}건")


    # 재로딩 테스트
    reloaded, _ = safe_load_json(filepath)
    assert len(reloaded) == 100, f"재로딩 개수 불일치: {len(reloaded)}"
    print(f"재로딩 후 len(reloaded) == {len(reloaded)} 통과")






