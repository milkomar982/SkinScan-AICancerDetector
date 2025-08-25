import pandas as pd


csv_path = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_metadata.csv"

metadata = pd.read_csv(csv_path)
print(metadata.head())


print(metadata['dx'].value_counts())