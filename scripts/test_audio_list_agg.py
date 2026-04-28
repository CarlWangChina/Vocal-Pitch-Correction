import pandas as pd

# 读取 CSV
df = pd.read_csv("/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/data/datalist_debug.csv")

# 分组聚合
result = df.groupby(["问题类型", "详细描述"]).agg({
    "whisper匹配度": ["max", "min", "mean", "var"],
    "contact匹配度": ["max", "min", "mean", "var"]
})

# 展平多级列名（可选，但推荐）
result.columns = [
    f"{col[0]}_{col[1]}" for col in result.columns
]

# 重置索引（变回普通表）
result = result.reset_index()
result.to_csv("result.csv", index=False, encoding="utf-8-sig")
# print(result)