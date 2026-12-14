import pandas as pd

root = "data/raw/Charades/"
df = pd.read_csv(root + "Charades_v1_train.csv")
print(df.columns.tolist())
print(df.iloc[0].to_dict())
print(len(df), df["subject"].nunique())
print(open(root + "Charades_v1_classes.txt").read().splitlines()[:10])