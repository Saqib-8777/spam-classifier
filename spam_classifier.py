import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_spam_classifier(data_path="spam.csv"):
    df = pd.read_csv('spam.csv',encoding='latin-1')
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label_num"], test_size=0.2, random_state=42
    )

    vectorizer = CountVectorizer(stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    custom_messages = [
        "Congratulations! You have won a free lottery of $1000. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been suspended. Verify now to avoid loss.",
        "Can you send me the notes from today's class?",
    ]

    custom_vec = vectorizer.transform(custom_messages)
    predictions = model.predict(custom_vec)

    print("\n" + "=" * 40)
    print("TESTING CUSTOM MESSAGES")
    print("=" * 40)
    for msg, pred in zip(custom_messages, predictions):
        label = "SPAM" if pred == 1 else "HAM"
        print(f"[{label}] {msg}")


if __name__ == "__main__":
    run_spam_classifier()