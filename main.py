import pandas as pd
import string
import nltk
import pickle
import warnings
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.ensemble import RandomForestClassifier
import sys

warnings.filterwarnings("ignore")

#---------
# Reading the cleaned dataset
#---------
msg = pd.read_csv("Cleaned_Dataset.csv", encoding='latin-1')

msg.drop(['Unnamed: 0'], axis=1, inplace=True)

#---------
# Separating features and labels
#---------

y = msg['label'].astype(int)
x = msg.drop(['label'], axis = 1)

#---------
# Feature extraction: Count Vectorization and TF-IDF
#---------
count = CountVectorizer(max_features = 5000)
temp1 = count.fit_transform(x['final_text'].values.astype('U')).toarray()
tf = TfidfTransformer()
temp1 = tf.fit_transform(temp1)
temp1 = pd.DataFrame(temp1.toarray(), index = x.index)

x = pd.concat([x, temp1], axis = 1, sort = False)

#---------
# Remove original text column
#---------
x.drop(['final_text'], axis = 1, inplace = True)

#---------
# Train Random Forest Classifier
#---------
model = RandomForestClassifier(n_estimators = 100, random_state = 0)
model.fit(x, y)

#---------
# User Input
#---------
text = input("Enter the message to test: ")

#---------
# Data Cleaning - removing punctuation and digits
#---------

updated_text = ""

for i in range(len(text)):
    if text[i] not in string.punctuation:
        if text[i].isdigit() == False:
            updated_text = updated_text + text[i]
text = updated_text

#---------
# Data Cleaning - Tokenization and convert to lower case
#---------

text = re.split(r"\W+", text.lower())

#---------
# Data Cleaning - Stopwords
#---------
updated_list = []
stopwords = nltk.corpus.stopwords.words('english')
for i in range(len(text)):
    if text[i] not in stopwords:
        updated_list.append(text[i])
text = updated_list

#---------
# Data Cleaning - Lemmatizing
#---------
updated_list = []

wordlem = nltk.WordNetLemmatizer()
for i in range(len(text)):
    updated_list.append(wordlem.lemmatize(text[i]))
text = updated_list

#---------
# Data Cleaning - Merging Tokens
#---------

text = " ".join(text)
text = count.transform([text])
text = tf.transform(text).toarray()
pred = model.predict(text)
if pred[0] == 0:
    print("Not SPAM")
else:
    print("SPAM")
