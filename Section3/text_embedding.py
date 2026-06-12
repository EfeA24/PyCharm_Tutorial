from transformers import pipeline,set_seed
from pprint import pprint
import textwrap
import numpy as np
import matplotlib.pyplot as plt

import os
os.environ["HF_TOKEN"] = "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"

data_root = r'C:\Users\DELL\Desktop\Python\Projects\Transformer_Models\text_dataset\robert_frost.txt'

#first line.strip() removes the empty spaces in the beginning and end of the sentences
#open(data_root) opens the data
#if line.strip() filters out and skips completely empty lines
lines = [line.strip() for line in open(data_root) if line.strip()]

text_gen = pipeline(
    "text-generation",
    model="gpt2",
)

outputs = text_gen(
    lines[0],
    num_return_sequences=1,
    do_sample=True
)

print(outputs)

def wrap(x):
    return textwrap.fill(x, replace_whitespace=False, fix_sentence_endings=True)

#out = text_gen(lines[0], max_length=30)
#print(wrap(out[0]['generated_text']))

prompt = "Neural networks with attention have been used with great success"  + \
  " in natural language processing."
out = text_gen(prompt, max_length=300)
print(wrap(out[0]['generated_text']))