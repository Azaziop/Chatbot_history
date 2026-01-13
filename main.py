# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

import nltk
import string
import streamlit as st
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Téléchargements nécessaires
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')


# 1. Chargement et Prétraitement
def load_data(filepath):
    with open('/Users/anass/PycharmProjects/PythonProject3/ai_history.txt', 'r', encoding='utf-8') as f:
        data = f.read().replace('\n', ' ')
    return sent_tokenize(data)


def preprocess(text):
    # Tokenisation
    tokens = word_tokenize(text.lower())
    # Suppression de la ponctuation et des stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation]
    # Lemmatisation (ramener les mots à leur racine)
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens


# 2. Calcul de similarité (Jaccard optimisé)
def get_most_relevant_sentence(query, sentences, processed_corpus):
    query_tokens = set(preprocess(query))
    if not query_tokens:
        return "I'm sorry, I didn't understand your question."

    max_similarity = -1
    best_sentence_idx = -1

    for idx, sentence_tokens in enumerate(processed_corpus):
        sentence_tokens_set = set(sentence_tokens)

        # Calcul de l'intersection (mots communs)
        intersection = query_tokens.intersection(sentence_tokens_set)
        # Calcul de l'union (total des mots uniques)
        union = query_tokens.union(sentence_tokens_set)

        similarity = len(intersection) / float(len(union)) if len(union) > 0 else 0

        if similarity > max_similarity:
            max_similarity = similarity
            best_sentence_idx = idx

    # Seuil de confiance : si la similarité est trop faible, on ne répond pas au hasard
    if max_similarity > 0.1:
        return sentences[best_sentence_idx]
    else:
        return "I couldn't find a specific answer in my database. Could you rephrase?"


# 3. Interface Streamlit
def main():
    st.set_page_config(page_title="AI Historian Bot", page_icon="🤖")
    st.title("History ai bot")
    st.markdown("---")

    # Charger le fichier (assurez-vous que le fichier est au bon endroit)
    try:
        sentences = load_data('ai_history.txt')
        processed_corpus = [preprocess(s) for s in sentences]

        st.write("Give me a question: !")

        # Champ de saisie
        user_input = st.text_input("Your question:", placeholder="Ex: Who is Alan Turing?")

        if st.button("Send"):
            if user_input:
                with st.spinner('Searching...'):
                    response = get_most_relevant_sentence(user_input, sentences, processed_corpus)
                    st.info(f"**Bot:** {response}")
            else:
                st.warning("Please enter a valid question .")

    except FileNotFoundError:
        st.error(
            "Error this file .txt not found")


if __name__ == "__main__":
    main()