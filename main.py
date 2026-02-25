import os
import json
import requests
import numpy as np
import faiss
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# ----------------------------
# CONFIG
# ----------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")

if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found in .env")

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel(MODEL_NAME)

EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

DATA_PATH = "data"
RAW_AUDIO_PATH = os.path.join(DATA_PATH, "raw_audio")
METADATA_FILE = os.path.join(DATA_PATH, "metadata.json")
VECTOR_INDEX_FILE = os.path.join(DATA_PATH, "vector.index")

os.makedirs(RAW_AUDIO_PATH, exist_ok=True)
os.makedirs(DATA_PATH, exist_ok=True)

# ----------------------------
# DOWNLOAD AUDIO
# ----------------------------

def download_audio(url, song_id):
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        file_path = os.path.join(RAW_AUDIO_PATH, f"{song_id}.mp3")

        with open(file_path, "wb") as f:
            f.write(response.content)

        return file_path

    except Exception as e:
        print(f"⚠ Download failed for {song_id}: {e}")
        return None


# ----------------------------
# MOCK TRANSCRIPTION
# ----------------------------

def transcribe_audio(file_path):
    # Replace with Whisper later
    return "This is a romantic emotional song about love and memories."


# ----------------------------
# GEMINI MOOD EXTRACTION
# ----------------------------

def extract_mood_with_gemini(lyrics):

    prompt = f"""
    Analyze the lyrics and return valid JSON only:
    {{
      "mood": "...",
      "emotion": "...",
      "song_type": "...",
      "summary": "..."
    }}

    Lyrics:
    {lyrics}
    """

    try:
        response = gemini_model.generate_content(prompt)
        text = response.text.strip()

        json_start = text.find("{")
        json_end = text.rfind("}") + 1

        if json_start == -1:
            raise ValueError("No JSON found in Gemini response")

        return json.loads(text[json_start:json_end])

    except Exception as e:
        print("⚠ Gemini parsing error:", e)

        return {
            "mood": "unknown",
            "emotion": "unknown",
            "song_type": "unknown",
            "summary": lyrics[:150]
        }


# ----------------------------
# EMBEDDING + VECTOR STORE
# ----------------------------

def create_embedding(text):
    embedding = EMBED_MODEL.encode(text)
    return np.array(embedding).astype("float32")


def build_vector_store(metadata_list):

    if not metadata_list:
        print("⚠ No songs to index.")
        return

    vectors = []

    for song in metadata_list:
        combined_text = (
            song["summary"] + " "
            + song["mood"] + " "
            + song["emotion"]
        )

        vectors.append(create_embedding(combined_text))

    vectors = np.array(vectors).astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    faiss.write_index(index, VECTOR_INDEX_FILE)

    print("✅ FAISS index built successfully.")


# ----------------------------
# PROCESS CSV
# ----------------------------

def process_csv(csv_file):

    df = pd.read_csv(csv_file)

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    if "audio_url" not in df.columns:
        raise ValueError("CSV must contain 'audio_url' column")

    if "song_id" not in df.columns:
        raise ValueError("CSV must contain 'song_id' column")

    metadata_list = []

    for _, row in df.iterrows():

        song_id = str(row["song_id"])  # Your CSV column
        url = row["audio_url"]

        file_path = download_audio(url, song_id)
        if not file_path:
            continue

        lyrics = transcribe_audio(file_path)

        mood_data = extract_mood_with_gemini(lyrics)

        song_data = {
            "id": song_id,
            "file": file_path,
            "mood": mood_data.get("mood", "unknown"),
            "emotion": mood_data.get("emotion", "unknown"),
            "song_type": mood_data.get("song_type", "unknown"),
            "summary": mood_data.get("summary", "")
        }

        metadata_list.append(song_data)

    with open(METADATA_FILE, "w") as f:
        json.dump(metadata_list, f, indent=4)

    build_vector_store(metadata_list)

    print("✅ CSV processing completed.")


# ----------------------------
# RAG RETRIEVAL
# ----------------------------

def retrieve_songs(user_query, top_k=3):

    if not os.path.exists(METADATA_FILE):
        return []

    if not os.path.exists(VECTOR_INDEX_FILE):
        return []

    with open(METADATA_FILE, "r") as f:
        metadata_list = json.load(f)

    if len(metadata_list) == 0:
        return []

    index = faiss.read_index(VECTOR_INDEX_FILE)

    query_embedding = create_embedding(user_query)
    query_embedding = np.array([query_embedding]).astype("float32")

    top_k = min(top_k, len(metadata_list))

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx in indices[0]:
        if idx < len(metadata_list):
            results.append(metadata_list[idx])

    return results


# ----------------------------
# FINAL GENERATION
# ----------------------------

def generate_recommendation(user_query):

    retrieved = retrieve_songs(user_query)

    if not retrieved:
        return "❌ No matching songs found."

    context = ""

    for song in retrieved:
        context += f"""
        Song ID: {song['id']}
        Mood: {song['mood']}
        Emotion: {song['emotion']}
        Summary: {song['summary']}
        """

    prompt = f"""
    User mood/query: {user_query}

    Based on these songs, recommend the best matches.
    Clearly mention the Song IDs in your answer.

    {context}
    """

    response = gemini_model.generate_content(prompt)

    return response.text