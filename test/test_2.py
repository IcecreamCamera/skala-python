#hello
#args  (가변 위치 인자 (tuple로 저장))
#kwargs (가변 키워드 인자 (dict로 저장))
# 클로저: 내부함수가 외부 함수 변수 기억
def make_multiplier(n):
    def multiply(x): return x*n
    return multiply
double = make_multiplier(2)
print(double(5))