import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from transformers import pipeline
import seaborn as sn

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device = "cuda")

data_set = pd.read_csv(r"/Tweets.csv")
df = data_set[['airline_sentiment', 'text']].copy()

#histogram = df['airline_sentiment'].hist() #data distribution in positive, negative and natural ways (does not mandatory)

df = df[df.airline_sentiment != 'neutral'].copy() #removes the neutrals

target_map = {'positive': 1, 'negative': 0,}
df['target'] = df['airline_sentiment'].map(target_map)

text = df['text'].tolist()#turns everything under text column to list
predictions = classifier.predict(text)#makes classification of the datas under text column

#if prediction label starts with P take it as it is
# if it's not (negative condition) subtract from 1
#with this we don't need labels
probs = [d['score'] if d['label'].startswith('P') else 1 - d['score'] \
         for d in predictions]

preds = [1 if d['label'] == 'positive' else 0 for d in predictions]
preds = np.array(preds)


conf_mat = confusion_matrix( #compare output and correct answers
    df['target'], #correct answers
    preds, #outputs
    normalize='true' #gives output as percentile so we can easily conver to percentage
)

def plot_cm(cm):
  classes = ['negative', 'positive']
  df_cm = pd.DataFrame(cm, index=classes, columns=classes)
  ax = sn.heatmap(df_cm, annot=True, fmt='g')
  ax.set_xlabel("Predicted")
  ax.set_ylabel("Target")