import os
import numpy as np
import pandas as pd
import textwrap
import requests
from pprint import pprint
from transformers import pipeline
import os

os.environ["HF_TOKEN"] = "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"

url = "https://lazyprogrammer.me/course_files/nlp/bbc_text_cls.csv"
output_path = "../text_dataset/bbc_text_cls.csv"

df = pd.read_csv('../text_dataset/bbc_text_cls.csv')

all_labels = (sorted(list(set(df['labels']))))
label = all_labels[0]

texts = []
#gets indexes and values in each row
for index, row in df.iterrows():
    if row['labels'] == label:
        texts.append(row['text'])

texts = pd.DataFrame(texts)

np.random.seed(1234)

i = np.random.choice( #takes random from dimensions
    texts.shape[0] # takes only 0th dimension in vector (510)
)
doc = texts.iloc[i].item() #gets random part and save as an object

print(textwrap.fill(doc, replace_whitespace=False, fix_sentence_endings=True))

mlm = pipeline('fill-mask')

masked = mlm('Paul Tellier, who was also Bombardiers president, left the company <mask> an ongoing restructuring.')
#<mask> token changes the string to something else

pprint(masked)