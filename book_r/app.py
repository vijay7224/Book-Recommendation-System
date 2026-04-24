from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# =========================
data = pd.read_csv("Books.csv")

# Clean data
data = data.dropna()

# Reduce size (important)
data=data.iloc[:10000,:]

# Lowercase for fast search
data['Book-Title'] = data['Book-Title'].str.lower()

# Combine features
data['tags'] = data["Book-Title"] + " " + data["Book-Author"] + " " + data["Publisher"]

# Convert text → vectors
tfidf = TfidfVectorizer(stop_words='english')
vectors = tfidf.fit_transform(data['tags'])

# Similarity matrix
similarity = cosine_similarity(vectors)

def recommend(movie):
    movie = movie.lower()

    if movie not in data['Book-Title'].str.lower().values:
        return []

    index = data[data['Book-Title'].str.lower() == movie].index[0]

    distances = list(enumerate(similarity[index]))

    # Sort by similarity score
    distances = sorted(distances, key=lambda x: x[1], reverse=True)

    recommended_movies = []
    
    for i in distances[1:9]:  # Top 5
        movie_data = data.iloc[i[0]]
        recommended_movies.append({
            "title": movie_data['Book-Title'],
            "poster": movie_data["Image-URL-L"],
            "year": movie_data["Year-Of-Publication"],
            "Publisher": movie_data["Publisher"]
        })

    return recommended_movies

@app.route("/", methods=["GET", "POST"])
def home():
    recs = []
    if request.method == "POST":
        movie = request.form["book"]
        recs = recommend(movie)
    return render_template("index.html", recs=recs)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)