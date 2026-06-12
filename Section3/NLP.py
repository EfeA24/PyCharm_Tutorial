import os
import pickle
import requests
import torch
from pprint import pprint

from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import pipeline
from nltk.tokenize.treebank import TreebankWordDetokenizer

train_df_url = "https://lazyprogrammer.me/course_files/nlp/ner_train.pkl"
test_df_url = "https://lazyprogrammer.me/course_files/nlp/ner_test.pkl"

output_dir = "../NLP_DataFrame"
train_path = os.path.join(output_dir, "ner_train.pkl")
test_path = os.path.join(output_dir, "ner_test.pkl")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


def download_file(url, destination_path):
    if not os.path.exists(destination_path):
        print(f"{os.path.basename(destination_path)} is downloading...")

        #We retrieve data from the internet using 'requests'
        res = requests.get(url)
        with open(destination_path, "wb") as f:
            f.write(res.content)

        print("successfully downloaded")
    else:
        print(f"{os.path.basename(destination_path)} is already downloaded")


download_file(train_df_url, train_path)
download_file(test_df_url, test_path)

with open(train_path, 'rb') as f:
    corpus_train = pickle.load(f)

with open(test_path, 'rb') as f:
    corpus_test = pickle.load(f)

device = 0 if torch.cuda.is_available() else -1
ner = pipeline(
    "ner",
    aggregation_strategy='simple',
    device=device
)

#creating 2 empty lists
inputs = [] #only the words and sentences
targets = [] #equivalent of the words in NER

for test_sentences in corpus_test: #all sentences in test
  tokens = [] #temporary token of the selected sentence
  target = [] #temporarily selected values NER tag
  for token, tag in test_sentences: #finds tokens and their tags
    tokens.append(token) #adds found tokens to temporary token list
    target.append(tag) #adds found NER tags to temporary target list

  inputs.append(tokens) #adds temporary tokens list to permanent inputs list
  targets.append(target) #adds temporary targets to permanent targets list

detokenizer = TreebankWordDetokenizer()

def compute_prediction(tokens, input_, ner_result):
  # map hugging face ner result to list of tags for later performance assessment
  # tokens is the original tokenized sentence
  # input_ is the detokenized string

  # Clean and simple list to store our final word-level tags
  predicted_tags = []

  # Track the current BIO state (O: Outside, B: Beginning, I: Inside)
  state = 'O'
  # Pointer to track our current character position in the text
  current_index = 0
  # Track the entity type to handle back-to-back different entities correctly
  last_group = None

  for tkn in tokens:
      # Find where the current word starts in the remaining text
      index = input_.find(tkn)
      assert (index >= 0)

      # Sync our global character pointer with the word's position
      current_index += index
      # Default tag is 'O' (Not an entity) unless proven otherwise
      tag = 'O'

      # Loop through the model's predictions to see if our word falls into an entity range
      for entity in ner_result:
          group = entity['entity_group']

          # Check if the word's character position is inside the predicted entity boundaries
          if current_index >= entity['start'] and current_index < entity['end']:
              # State transitions: If it was 'O', it becomes the start ('B') of an entity
              if state == 'O':
                  state = 'B'
              # If the entity type changes immediately, restart with 'B'
              elif last_group != group:
                  state = 'B'
              # If it is the continuation of the same entity type, it is inside ('I')
              else:
                  state = 'I'

              # Combine state and type (e.g., "B-PER" or "I-ORG")
              tag = f"{state}-{group}"
              last_group = group
              break  # Match found for this word, exit the inner loop

      # If the word is not an entity, reset the tracking states
      if tag == 'O':
          state = 'O'
          last_group = None

      # Save the predicted tag for this specific word
      predicted_tags.append(tag)

      # Cut the processed word out of the text to prepare for the next word
      input_ = input_[index + len(tkn):]

      # Advance our global character pointer past the processed word
      current_index += len(tkn)

  # Check if the number of generated tags exactly matches the number of words
  assert (len(predicted_tags) == len(tokens))
  return predicted_tags

detok_inputs = []
for tokens in inputs:
  text = detokenizer.detokenize(tokens)
  detok_inputs.append(text)

ner_results = ner(detok_inputs)

predictions = []
for tokens, text, ner_result in zip(inputs, detok_inputs, ner_results):
  pred = compute_prediction(tokens, text, ner_result)
  predictions.append(pred)

def flatten(list_of_lists):
  flattened = [val for sublist in list_of_lists for val in sublist]
  return flattened

flat_predictions = flatten(predictions)
flat_targets = flatten(targets)

acs = accuracy_score(flat_targets, flat_predictions)
f1 = f1_score(flat_targets, flat_predictions, average='macro')

print (acs)
print (f1)