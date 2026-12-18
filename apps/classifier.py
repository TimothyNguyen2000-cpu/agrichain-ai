import csv
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
import os
import nltk
import re
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.corpus import wordnet
import string
from nltk.stem import WordNetLemmatizer
import streamlit as st


# Disable oneDNN optimizations to avoid potential minor numerical differences caused by floating-point round-off errors.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Define hyperparameters
vocab_size = 5000 #size of vocabulary
embedding_dim = 64 #dimension of word embeddings
max_length = 200 #max length of input sequences
padding_type = 'post'#padding applies to end of sequences
trunc_type = 'post' #truncation applies to end of sequences
oov_tok = '<OOV>' #representing token for out-of-vocabulary words
training_portion = .8 #portion of dataset (80%) used for training

def plot_graphs(history, string):
    plt.plot(history.history[string])
    plt.plot(history.history['val_'+string])
    plt.title("Performance plot on "+string+" v/s Epoch")
    plt.xlabel("Epochs")
    plt.ylabel(string)
    plt.legend(['training_'+string, 'validation_'+string])
    plt.show()   

RE_EMOJI = re.compile('[\U00010000-\U0010ffff]', flags=re.UNICODE)
def strip_emoji(text):
    return RE_EMOJI.sub(r'', text)

def preprocessing(text):
    # Convert text to lowercase
    word_tokens = str(text).lower().split()
    # Create lemmatizer object
    lemmatizer = nltk.stem.WordNetLemmatizer()
    # Lemmatize each token
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in word_tokens]
    #print(lemmatized_tokens)
    # Obtain the list of stopwords from the corpus
    stp_wrds_eng = stopwords.words('english')
    # Removing stopwords
    text_clean = [w for w in lemmatized_tokens if w not in stp_wrds_eng]
    #print(f"Lemmatized : \n{' '.join(lemmatized_tokens)}")
    #print(f"Stop Words removed  : \n{' '.join(text_clean)}")
    # Use function to remove emoticons from text
    emo_clean = strip_emoji(' '.join(text_clean))
    #print("Emojis removed : \n" + emo_clean)
    # Remove Punctuation
    punc_clean = [w for w in emo_clean if w not in string.punctuation]
    #print(f"Punctuation Removed  : \n{''.join(punc_clean)}")
    return (''.join(punc_clean))

def train():
    df = pd.read_csv("complaints_train.csv")
    # df.groupby(['category']).size().plot.bar()

    no_duplicate_df = df.drop_duplicates()

    #Convert Date columns to Date format and extract day, month, day of week, and weekdays/weekend from date column.
    no_duplicate_df["timestamp"] = pd.to_datetime(no_duplicate_df["timestamp"],dayfirst=True,format="%Y-%m-%d %H:%M:%S")

    num_empty_columns = no_duplicate_df.isnull().sum()
    print("Number of empty columns: \n", num_empty_columns)

    print("Datatypes: \n",  no_duplicate_df.dtypes)

    # preprocessing
    no_duplicate_df["complaint_text"] = no_duplicate_df["complaint_text"].apply(preprocessing)

    articles = df["complaint_text"].to_list()
    labels = df["category"].to_list()
    print(len(articles))
    print(len(labels))

    # Print set of unique labels
    # print(set(labels))

    # Convert labels to integers using LabelEncoder which automatically makes them 0-indexed
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)

    # Check unique labels and adjust the model's last Dense layer
    num_classes = len(np.unique(labels_encoded))
    print("Number of unique labels:", num_classes)

    # Split the data
    train_size = int(len(articles) * training_portion)
    train_articles = articles[:train_size]
    training_label_seq = labels_encoded[:train_size]

    validation_articles = articles[train_size:]
    validation_label_seq = labels_encoded[train_size:]

    # Initialize and fit tokenizer on training data only
    tokenizer = Tokenizer(num_words = vocab_size, oov_token=oov_tok)
    tokenizer.fit_on_texts(train_articles)
    word_index = tokenizer.word_index #word to index dictionionary mapping

    # Converts training complaints into sequences of numbers
    train_sequences  = tokenizer.texts_to_sequences(train_articles)
    # train_sequences is a list of lists
    # print the sequence representation of 11th complaint
    # each int in the list represents an index of a word in the tokenizers word index vocab
    # print(train_sequences[10])

    # pads the sequences to ensure they have same length using max_length param
    # 0 index in the word index represents padding
    train_padded = pad_sequences(train_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    # print(train_padded[10])

    # turn validation complaints to sequences and pad them
    validation_sequences = tokenizer.texts_to_sequences(validation_articles)
    validation_padded = pad_sequences(validation_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

    # print(len(validation_sequences))
    # print(validation_padded.shape)

    # Get the index of each unique label
    # print("Unique training labels:", np.unique(training_label_seq))
    # print("Unique validation labels:", np.unique(validation_label_seq))

    model_dropout = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, embedding_dim),
    tf.keras.layers.Bidirectional(tf.keras.layers.SimpleRNN(embedding_dim)),
    tf.keras.layers.Dropout(0.5),  # Add dropout
    tf.keras.layers.Dense(embedding_dim, activation='relu'),
    tf.keras.layers.Dropout(0.5),  # Add another dropout layer
    tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model_dropout.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Configure early stopping
    early_stopping = EarlyStopping(
        monitor='val_loss',  # Monitor validation loss
        patience=3,  # Number of epochs with no improvement after which training will be stopped
        restore_best_weights=True  # Restores model weights from the epoch with the best value of the monitored quantity
    )

    # Fit the model with dropout layer, with early stopping
    num_epochs = 20
    history = model_dropout.fit(
        train_padded,
        training_label_seq,
        epochs=num_epochs,
        validation_data=(validation_padded, validation_label_seq),
        verbose=2,
        callbacks=[early_stopping]  # Add early stopping to callbacks
    )

    # Display the generated plots showing the training and validation values of the accuracy and loss metrics over the epochs.
    # plot_graphs(history, "accuracy")
    # plot_graphs(history, "loss")

    # Evaluate model performance
    val_loss, val_accuracy = model_dropout.evaluate(validation_padded, validation_label_seq, verbose=2)
    print(f"Validation loss: {val_loss}")
    print(f"Validation accuracy: {val_accuracy}")

    # Evaluate the model on the training set
    train_loss, train_accuracy = model_dropout.evaluate(train_padded, training_label_seq, verbose=2)
    print(f"Training loss: {train_loss}")
    print(f"Training accuracy: {train_accuracy}")


    # Test the validation portion
    # predictions = model_dropout.predict(validation_padded, verbose=0)
    # Get index of highest probabilty and decode it back to text
    # predicted_indeces = np.argmax(predictions, axis=1)
    # predicted_labels = label_encoder.inverse_transform(predicted_indeces)
    # Print classification report
    # print(classification_report(labels[train_size:], predicted_labels))
    # Print confusion matrix
    # conf_matrix = confusion_matrix(labels[train_size:], predicted_labels)
    # Heatmap visualization for confusion matrix
    # cm_display = ConfusionMatrixDisplay(confusion_matrix = conf_matrix, display_labels = label_encoder.classes_.tolist())
    # display matrix
    # cm_display.plot()
    # plt.show()

    # Test the test dataset
    test_df = pd.read_csv("complaints_test.csv")
    no_duplicate_test_df = test_df.drop_duplicates()
    no_duplicate_test_df["complaint_text"] = no_duplicate_test_df["complaint_text"].apply(preprocessing)
    no_duplicate_test_df["timestamp"] = pd.to_datetime(no_duplicate_test_df["timestamp"],dayfirst=True,format="%Y-%m-%d %H:%M:%S")
    num_empty_columns = no_duplicate_test_df.isnull().sum()
    print("Number of empty columns: \n", num_empty_columns)
    complaints = test_df["complaint_text"].tolist()
    test_labels = test_df["category"].tolist()
    test_label_encoder = LabelEncoder()
    labels_encoded = test_label_encoder.fit_transform(test_labels)
    complaints_sequences = tokenizer.texts_to_sequences(complaints)
    complaints_padded = pad_sequences(complaints_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

    predictions = model_dropout.predict(complaints_padded, verbose=0)
    # Get index of highest probabilty and decode it back to text
    predicted_indeces = np.argmax(predictions, axis=1)
    predicted_labels = test_label_encoder.inverse_transform(predicted_indeces)
    # Print classification report
    print(classification_report(test_labels, predicted_labels))
    # Print confusion matrix
    conf_matrix = confusion_matrix(test_labels, predicted_labels)
    # Heatmap visualization for confusion matrix
    cm_display = ConfusionMatrixDisplay(confusion_matrix = conf_matrix, display_labels = label_encoder.classes_.tolist())
    # display matrix
    cm_display.plot()
    plt.show()

    st.title("Complaint Classifier")
    text = st.text_input("What is the complaint? :")
    processed_text = preprocessing(text)
    text_seq  = tokenizer.texts_to_sequences([processed_text])
    validation_padded = pad_sequences(text_seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    #Predict class probabilities
    prediction = model_dropout.predict(validation_padded, verbose=0)
    print("Prediction: ", prediction)
    # Get index of highest probabilty and decode it back to text
    predicted_index = np.argmax(prediction, axis=1)
    print("Predicted Index: ", predicted_index)
    print("Classes: ", label_encoder.classes_)
    predicted_label = label_encoder.inverse_transform(predicted_index)[0]
    confidence = prediction[0][predicted_index[0]] * 100
    print(f"Predicted Category: {predicted_label} ({confidence:.2f}% confidence)")
    st.write(f"Category: {predicted_label}")

if __name__ == "__main__":
    train()