"""Download the project dataset from Kaggle into ./data"""
import shutil
import kagglehub

DATASET = "mohamedtawfik/heart-disease-risk-prediction-dataset"  # copy from kaggle.com/datasets/<owner>/<dataset-name>

path = kagglehub.dataset_download(DATASET)
shutil.copytree(path, "data", dirs_exist_ok=True)
print("Dataset saved to ./data")
