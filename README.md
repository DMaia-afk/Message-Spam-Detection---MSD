# Message-Spam-Detection---MSD

## Description

This project implements a spam detection system for text messages using natural language processing (NLP) techniques and machine learning. The model is trained on a dataset of SMS messages and classifies new messages as "SPAM" or "Not SPAM".

The project uses Python with libraries such as Pandas, NLTK, Scikit-learn for data cleaning, feature extraction, and training a Random Forest classifier.

## Features

- **Data Cleaning**: Removes punctuation, digits, stopwords, and applies lemmatization.
- **Feature Extraction**: Uses CountVectorizer and TF-IDF to transform text into numerical vectors.
- **Classification**: Random Forest model to predict if a message is spam.
- **Single Test**: Script to classify one message via command line.
- **Multiple Test**: Script to classify multiple messages at once.

## Requirements

- Python 3.8+
- Libraries: pandas, nltk, scikit-learn

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/DMaia-afk/Message-Spam-Detection---MSD.git
   cd Message-Spam-Detection---MSD
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Download NLTK data:
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('wordnet')
   ```

## Usage

### Data Preparation

1. Run the data cleaning script:
   ```
   python data_cleaning.py
   ```
   This generates `Cleaned_Dataset.csv` from `spam.csv`.

### Classifying a Single Message

Run the main script with a message as an argument:
```
python main.py "Your message here"
```
Example:
```
python main.py "FreeMsg Hey there darling it's been 3 week's now and no word back!"
```
Output: `SPAM` or `Not SPAM`

### Testing Multiple Messages

Edit `test.py` to include your messages in the `test_texts` list, then run:
```
python test.py
```
Output:
```
text 1: SPAM
text 2: Not SPAM
...
```

## Dataset

- **Source**: The `spam.csv` dataset contains SMS messages labeled as ham (not spam) or spam.
- **Preprocessing**: The `data_cleaning.py` script cleans and prepares the data, generating `Cleaned_Dataset.csv`.

## How It Works

1. **Text Cleaning**:
   - Removes punctuation and digits.
   - Converts to lowercase.
   - Tokenizes, removes stopwords, and applies lemmatization.

2. **Feature Extraction**:
   - CountVectorizer: Counts word frequencies (max 5000 features).
   - TF-IDF: Transforms into TF-IDF vectors.

3. **Model**:
   - Random Forest with 100 estimators.
   - Trained with binary labels (0: ham, 1: spam).

4. **Prediction**:
   - Applies the same preprocessing to the new message.
   - Transforms into features.
   - Predicts using the trained model.

## Model Training

Training the AI model is crucial for maintaining accuracy and adapting to new patterns in spam messages. The current implementation retrains the model each time a script is run, which ensures up-to-date performance but can be time-consuming for large datasets.

### Importance of Training Features:
- **Adaptability**: Spam tactics evolve; retraining with new data helps the model recognize emerging patterns.
- **Accuracy**: Regular updates improve detection rates and reduce false positives/negatives.
- **Scalability**: For production use, consider saving the trained model (e.g., using `pickle`) to avoid retraining on every run.
- **Continuous Learning**: Adding a feedback loop where users can label new messages and retrain the model enhances long-term effectiveness.

To implement model saving, modify the scripts to save/load the model using `pickle.dump()` and `pickle.load()`.

## Project Structure

- `data_cleaning.py`: Script for data cleaning and preparation.
- `main.py`: Script for classifying a single message.
- `test.py`: Script for classifying multiple messages.
- `spam.csv`: Raw dataset.
- `Cleaned_Dataset.csv`: Cleaned dataset (generated).
- `requirements.txt`: Python dependencies.
- `README.md`: This file.

## Contribution

Feel free to contribute! Open issues or pull requests in the repository.

## License

This project is open source. Use at your own risk.

## Author

- DMaia-afk