import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from openpyxl import load_workbook
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter
from copy import deepcopy

file = "./exports/w49/precond/precond_summary.csv"
df = pd.read_csv(file)
df["e_type"] = [i.split("_")[0] for i in df.experiment.tolist()]

conds = df.cond.unique().tolist()
headers = ["method"] + conds
methods = df.method.unique().tolist()
table = dict(
    zip(
        headers,
        [[] for _ in headers],
    )
)
tables = []
metric = "max_delta_100"
metric = "max_delta_95"
for exp in ["dd", "mp"]:
    tbl = deepcopy(table)
    for m in methods:
        tbl["method"].append(m)
        for i, con in enumerate(conds):
            mask = (df.e_type == exp) & (df.cond == con) & (df.method == m)
            result = df.loc[mask, metric]
            val = result.item() if not result.empty else None
            tbl[con].append(val)
    tables.append(tbl)

df_table = pd.DataFrame(tables[0])
print(df_table)

with pd.ExcelWriter(
    "./exports/w49/precond/precond_agg.xlsx", engine="openpyxl"
) as writer:
    df1 = pd.DataFrame(tables[0])
    df2 = pd.DataFrame(tables[1])
    df1.to_excel(writer, sheet_name="dd", index=False)
    df2.to_excel(writer, sheet_name="mp", index=False)

wb = load_workbook("./exports/w49/precond/precond_agg.xlsx")
for name, df in [("dd", df1), ("mp", df2)]:
    ws = wb[name]
    ref = f"A1:{get_column_letter(df.shape[1])}{df.shape[0] + 1}"
    table = Table(displayName=name.replace(" ", "_") + "_table", ref=ref)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws.add_table(table)
wb.save("./exports/w49/precond/precond_agg.xlsx")
print("END")
