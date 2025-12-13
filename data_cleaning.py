import pandas as pd
import string
import nltk
import pickle
import warnings
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
nltk.download('stopwords')
nltk.download('wordnet')

#---------
# Reading the Dataset
#---------
msg = pd.read_csv("spam.csv", encoding='latin-1')
msg.drop(['Unnamed: 2','Unnamed: 3','Unnamed: 4'], axis = 1, inplace = True)
msg.rename(columns = {
    "v1" : "label",
    "v2" : "text"}, inplace = True
)

#---------
# Mapping Ham = 0 and Spam = 1
#---------
for i in msg.index:
    if msg['label'][i] == "ham":
        msg['label'][i] = 0
    else:
        msg['label'][i] = 1

#---------
# Dropping Duplicate Rows
#---------
msg = msg.drop_duplicates()

#---------
# Data Cleaning - removing punctuation and digits
#---------
msg['cleaned_text'] = ""
for i in msg.index:
    update_list = []
    for _ in range(len(msg['text'][i])):
        if msg['text'][i][_] not in string.punctuation:
            if msg['text'][i][_].isdigit() == False:
                update_list.append(msg['text'][i][_])
    update_string = "".join(update_list)
    msg['cleaned_text'][i] = update_string
msg.drop(['text'], axis = 1, inplace = True)

#---------
# Tokenization
#---------
msg['token'] = msg['cleaned_text'].apply(lambda x: x.lower().split())

#---------
# Data Cleaning - StopWords
#---------
msg['update_token'] = ""
stopwords = nltk.corpus.stopwords.words('english')
for i in msg.index:
    update_list = []
    for _ in range(len(msg['token'][i])):
        if msg['token'][i][_] not in stopwords:
            update_list.append(msg['token'][i][_])
    msg['update_token'][i] = update_list
msg.drop(['token'], axis = 1, inplace = True)

#---------
# Data Cleaning - Lemmatizing
#---------
msg['lem_text'] = ""
wordlem = nltk.WordNetLemmatizer()
for i in msg.index:
    update_list = []
    for _ in range (len(msg['update_token'][i])):
        update_list.append(wordlem.lemmatize(msg['update_token'][i][_]))
    msg['lem_text'][i] = update_list
msg.drop(['update_token'], axis = 1, inplace = True)

#---------
# Data Cleaning - Merging Tokens
#---------
msg['final_text'] = ""
for i in msg.index:
    update_string = " ".join(msg['lem_text'][i])
    msg['final_text'][i] = update_string
msg.drop(['cleaned_text', 'lem_text'], axis = 1, inplace = True)

#---------
# Save Cleaned Dataset
#---------
msg.to_csv('Cleaned_Dataset.csv')
