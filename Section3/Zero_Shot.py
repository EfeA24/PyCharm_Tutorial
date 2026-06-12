import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers import pipeline

token = os.environ["HF_TOKEN"] = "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"
rand = random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 16
learning_rate = 3e-1

url = "https://lazyprogrammer.me/course_files/nlp/bbc_text_cls.csv"
output_path = r"C:\Users\DELL\Desktop\Python\Projects\Transformer_Models\excel_dataset"
file_name = "bbc_text_cls.csv"

full_file_path = os.path.join(output_path, file_name)

def download_file(url, output_dir, file_path):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    try:
        with requests.get(url, stream=True) as response:
            response.raise_for_status()
            with open(file_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
        print(f"downloaded: {file_path}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")


if not os.path.exists(full_file_path):
    download_file(url, output_path, full_file_path)


classifier = pipeline(
    "zero-shot-classification",
    model = "facebook/bart-large-mnli",
    device = device,
    token = token
)

df = pd.read_csv(full_file_path)

labels = list(set(df["labels"]))

classifier(
    df.iloc[1024]['text'],
    candidate_labels=labels,
    batch_size=batch_size,
    truncation=True
)

preds = classifier(
    df['text'].tolist(),
    candidate_labels=labels,
    batch_size=batch_size,
    truncation=True
)

print(preds)