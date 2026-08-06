employees = [
{"name": "Alice", "department": "Engineering", "age": 30, "salary": 85000},
{"name": "Bob", "department": "Marketing", "age": 25, "salary": 60000},
{"name": "Charlie", "department": "Engineering", "age": 35, "salary": 95000},
{"name": "David", "department": "HR", "age": 45, "salary": 70000},
{"name": "Eve", "department": "Engineering", "age": 28, "salary": 78000},
]

#1
eng_high_salary = [emp["name"] for emp in employees
if emp["department"] == "Engineering" and emp["salary"] >= 80000]
print(eng_high_salary)
# ['Alice', 'Charlie']

#2
over_30 = [(emp["name"], emp["department"]) for emp in employees if emp["age"] >= 30]
print(over_30)
# [('Alice', 'Engineering'), ('Charlie', 'Engineering'), ('David', 'HR')]

#3
sorted_by_salary = sorted(employees, key=lambda x: x["salary"], reverse=True)
top3 = [(emp["name"], emp["salary"]) for emp in sorted_by_salary[:3]]
print(top3)
# [('Charlie', 95000), ('Alice', 85000), ('Eve', 78000)]