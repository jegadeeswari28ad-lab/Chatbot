from flask import Flask, render_template, request, jsonify
import json
import random
import webbrowser

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# load dataset
with open("intents.json") as file:
    data = json.load(file)

sentences = []
labels = []
responses = {}

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(sentences)

model = LogisticRegression()
model.fit(X, labels)


@app.route("/")
def home():
    return render_template("chatbot.html")


@app.route("/get", methods=["POST"])
def chatbot_response():
    user_text = request.json["message"]

    vector = vectorizer.transform([user_text])
    tag = model.predict(vector)[0]

    reply = random.choice(responses[tag])

    return jsonify({"reply": reply})

@app.route("/test")
def test():
    return "Flask is working!"

if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)