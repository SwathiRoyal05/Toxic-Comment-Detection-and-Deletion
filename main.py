from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
from tkinter import ttk
from tkinter import filedialog
import pandas as pd
from sklearn.model_selection import train_test_split
from string import punctuation
from nltk.corpus import stopwords
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn import svm
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import hamming_loss

nltk.download('stopwords')
nltk.download('wordnet')

main = Tk()
main.title("Classification of Online Toxic Comments Using Machine Learning Algorithms")
main.geometry("1300x1200")

global filename
global X, Y1, Y2, Y3, Y4, Y5, Y6
accuracy = []
loss = []
global X_train, X_test, y_train, y_test
global textdata_test

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

textdata = []
textdata_test = []
global classifier1, classifier2, classifier3, classifier4, classifier5, classifier6
global tfidf_vectorizer

def cleanPost(doc):
    tokens = doc.split()
    table = str.maketrans('', '', punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word is not None and word.isalpha()]
    tokens = [w for w in tokens if not w in stop_words]
    tokens = [word for word in tokens if len(word) > 1]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    tokens = ' '.join(tokens)
    return tokens

def uploadDataset():    
    global filename
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.insert(END, filename + " loaded\n")
    
def preprocess():
    textdata.clear()
    global X, Y1, Y2, Y3, Y4, Y5, Y6
    Y1 = []
    Y2 = []
    Y3 = []
    Y4 = []
    Y5 = []
    Y6 = []
    text.delete('1.0', END)
    dataset = pd.read_csv(filename, encoding='iso-8859-1', nrows=300)

    # Print column names to debug
    text.insert(END, "Columns in dataset: " + str(dataset.columns) + "\n")
    
    # Use the actual column names from the dataset
    comment_col = 'comment_text' if 'comment_text' in dataset.columns else 'comment'
    toxic_col = 'toxic'
    severe_toxic_col = 'severe_toxic'
    obscene_col = 'obscene'
    threat_col = 'threat'
    insult_col = 'insult'
    identity_hate_col = 'identity_hate'
    
    for i in range(len(dataset)):
        msg = dataset.at[i, comment_col]
        toxic = dataset.at[i, toxic_col]
        severe_toxic = dataset.at[i, severe_toxic_col]
        obscene = dataset.at[i, obscene_col]
        threat = dataset.at[i, threat_col]
        insult = dataset.at[i, insult_col]
        identity_hate = dataset.at[i, identity_hate_col]
        
        msg = str(msg)
        msg = msg.strip().lower()
        Y1.append(int(toxic))
        Y2.append(int(severe_toxic))
        Y3.append(int(obscene))
        Y4.append(int(threat))
        Y5.append(int(insult))
        Y6.append(int(identity_hate))
        clean = cleanPost(msg)
        textdata.append(clean)
        text.insert(END, clean + "\n")
        
    Y1 = np.asarray(Y1, dtype=np.int32)        
    Y2 = np.asarray(Y2, dtype=np.int32)
    Y3 = np.asarray(Y3, dtype=np.int32)
    Y4 = np.asarray(Y4, dtype=np.int32)
    Y5 = np.asarray(Y5, dtype=np.int32)
    Y6 = np.asarray(Y6, dtype=np.int32)

def countVector():
    global X, Y1, Y2, Y3, Y4, Y5, Y6
    global tfidf_vectorizer
    global X_train, X_test, y_train, y_test
    global textdata_test
    text.delete('1.0', END)
    stopwords = nltk.corpus.stopwords.words("english")
    tfidf_vectorizer = TfidfVectorizer(stop_words=stopwords, use_idf=True, smooth_idf=False, norm=None, decode_error='replace')
    tfidf = tfidf_vectorizer.fit_transform(textdata).toarray()        
    df = pd.DataFrame(tfidf, columns=tfidf_vectorizer.get_feature_names_out())
    text.insert(END, str(df))
    print(df.shape)
    df = df.values
    X = df[:, 0:df.shape[1]].astype(np.float32)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y1 = Y1[indices]
    Y2 = Y2[indices]
    Y3 = Y3[indices]
    Y4 = Y4[indices]
    Y5 = Y5[indices]
    Y6 = Y6[indices]
    X_train, X_test, y_train, y_test = train_test_split(X, Y1, test_size=0.2, random_state=0)
    textdata_test = [textdata[i] for i in indices[len(X_train):]]
    text.insert(END, "\n\nTotal Comments found in dataset : " + str(len(X)) + "\n")
    text.insert(END, "Total records used to train machine learning algorithms : " + str(len(X_train)) + "\n")
    text.insert(END, "Total records used to test machine learning algorithms  : " + str(len(X_test)) + "\n")

def train(Xdata, Ydata, cls):
    X_train, X_test, y_train, y_test = train_test_split(Xdata, Ydata, test_size=0.2, random_state=0)
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test)
    acc = accuracy_score(y_test, predict) * 100
    loss = hamming_loss(y_test, predict) * 100
    return acc, loss

def runSVM():
    global X, Y1, classifier1
    text.delete('1.0', END)
    accuracy.clear()
    loss.clear()
    classifier1 = svm.SVC()
    acc1, loss1 = train(X, Y1, classifier1)
    accuracy.append(acc1)
    loss.append(loss1)
    text.insert(END, "SVM Accuracy : " + str(acc1) + "\n")
    text.insert(END, "SVM Hamming Loss : " + str(loss1) + "\n\n")

def runLR():
    global X, Y1, classifier2
    classifier2 = LogisticRegression()
    acc2, loss2 = train(X, Y1, classifier2)
    accuracy.append(acc2)
    loss.append(loss2)
    text.insert(END, "Logistic Regression Accuracy : " + str(acc2) + "\n")
    text.insert(END, "Logistic Regression Hamming Loss : " + str(loss2) + "\n\n")

def runNB():
    global X, Y1, classifier3
    classifier3 = GaussianNB()
    acc3, loss3 = train(X, Y1, classifier3)
    accuracy.append(acc3)
    loss.append(loss3)
    text.insert(END, "Naive Bayes Accuracy : " + str(acc3) + "\n")
    text.insert(END, "Naive Bayes Hamming Loss : " + str(loss3) + "\n\n")

def runRF():
    global X, Y1, classifier4
    classifier4 = RandomForestClassifier()
    acc4, loss4 = train(X, Y1, classifier4)
    accuracy.append(acc4)
    loss.append(loss4)
    text.insert(END, "Random Forest Accuracy : " + str(acc4) + "\n")
    text.insert(END, "Random Forest Hamming Loss : " + str(loss4) + "\n\n")

def runKNN():
    global X, Y1, classifier5
    classifier5 = KNeighborsClassifier()
    acc5, loss5 = train(X, Y1, classifier5)
    accuracy.append(acc5)
    loss.append(loss5)
    text.insert(END, "K-Nearest Neighbors Accuracy : " + str(acc5) + "\n")
    text.insert(END, "K-Nearest Neighbors Hamming Loss : " + str(loss5) + "\n\n")

def runDT():
    global X, Y1, classifier6
    classifier6 = DecisionTreeClassifier()
    acc6, loss6 = train(X, Y1, classifier6)
    accuracy.append(acc6)
    loss.append(loss6)
    text.insert(END, "Decision Tree Accuracy : " + str(acc6) + "\n")
    text.insert(END, "Decision Tree Hamming Loss : " + str(loss6) + "\n\n")

def plotAccuracyGraph():
    algorithms = ['SVM', 'Logistic Regression', 'Naive Bayes', 'Random Forest', 'KNN', 'Decision Tree']
    plt.figure(figsize=(10, 5))
    plt.bar(algorithms, accuracy, color=['blue', 'green', 'red', 'cyan', 'magenta', 'yellow'])
    plt.xlabel('Algorithms')
    plt.ylabel('Accuracy')
    plt.title('Accuracy of Different Algorithms')
    plt.show()

def predictToxicComments():
    global X_test
    global classifier1
    predictions = classifier1.predict(X_test)
    text.delete('1.0', END)
    for i in range(len(predictions)):
        if predictions[i] == 1:
            text.insert(END, f"Comment {i + 1}: {textdata_test[i]} is toxic\n")

def deleteToxicComments():
    global X_test
    global classifier1
    predictions = classifier1.predict(X_test)
    text.delete('1.0', END)
    non_toxic_comments = []
    for i in range(len(predictions)):
        if predictions[i] == 0:
            non_toxic_comments.append(f"Comment {i + 1}: {textdata_test[i]} is non-toxic")
    for comment in non_toxic_comments:
        text.insert(END, comment + "\n")

font = ('times', 16, 'bold')
title = Label(main, text='Classification of Online Toxic Comments Using Machine Learning Algorithms', bg='black', fg='white', font=font, height=3, width=120)
title.place(x=0, y=5)

font1 = ('times', 14, 'bold')
uploadButton = Button(main, text="Upload Toxic Comments Dataset", command=uploadDataset, font=font1)
uploadButton.place(x=50, y=100)

preprocessButton = Button(main, text="Preprocess Dataset", command=preprocess, font=font1)
preprocessButton.place(x=50, y=150)

tfidfButton = Button(main, text="Generate TF-IDF Model", command=countVector, font=font1)
tfidfButton.place(x=50, y=200)

svmButton = Button(main, text="Run SVM Algorithm", command=runSVM, font=font1)
svmButton.place(x=50, y=250)

lrButton = Button(main, text="Run Logistic Regression Algorithm", command=runLR, font=font1)
lrButton.place(x=50, y=300)

nbButton = Button(main, text="Run Naive Bayes Algorithm", command=runNB, font=font1)
nbButton.place(x=50, y=350)

rfButton = Button(main, text="Run Random Forest Algorithm", command=runRF, font=font1)
rfButton.place(x=50, y=400)

knnButton = Button(main, text="Run K-Nearest Neighbors Algorithm", command=runKNN, font=font1)
knnButton.place(x=50, y=450)

dtButton = Button(main, text="Run Decision Tree Algorithm", command=runDT, font=font1)
dtButton.place(x=50, y=500)

accuracyGraphButton = Button(main, text="Plot Accuracy Graph", command=plotAccuracyGraph, font=font1)
accuracyGraphButton.place(x=50, y=550)

predictButton = Button(main, text="Predict Toxic Comments", command=predictToxicComments, font=font1)
predictButton.place(x=50, y=600)

deleteButton = Button(main, text="Delete Toxic Comments", command=deleteToxicComments, font=font1)
deleteButton.place(x=50, y=650)

text = Text(main, height=30, width=100, font=('times', 12, 'bold'))
text.place(x=500, y=100)

main.config(bg='light steel blue')
main.mainloop()
