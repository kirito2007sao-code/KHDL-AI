import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load
file_path = "Financial Statement Anomaly Dataset.csv"

# Load the latest version
df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "zara2099/financial-statement-anomaly-dataset",
  file_path,
)

print("First 5 records:")
print(df.head())
