import pandas as pd

file_path = "fraud.csv"  
df = pd.read_csv(file_path, nrows=10000)


output_path = "first_10000_rows.csv"
df.to_csv(output_path, index=False)

print(f"Saved first 10000 rows to {output_path}")
