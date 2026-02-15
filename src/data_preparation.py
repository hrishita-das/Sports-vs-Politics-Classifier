import pandas as pd

# 1. Load the raw dataset from the data folder
# '../' goes up to the main folder, then into 'data/'
df = pd.read_csv('../data/BBC News Train.csv')

# 2. Filter for only 'sport' and 'politics'
df_filtered = df[df['Category'].isin(['sport', 'politics'])]

# 3. Quick Check
print(f"Total rows: {len(df_filtered)}")
print(df_filtered['Category'].value_counts())

# 4. Save the filtered version to the data folder
df_filtered.to_csv('../data/sports_politics_data.csv', index=False)
print("Filtered data saved to ../data/sports_politics_data.csv")