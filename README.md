# 🎵 Real-Time Audio Intelligence & Conversational Analytics Platform

An AI-powered music recommendation system built using **RAG (Retrieval-Augmented Generation)**, **Gemini 2.5 Flash**, **FAISS**, and **Streamlit**.

This system processes song audio data from a CSV file, extracts mood and emotional intelligence using an LLM, generates embeddings, stores them in a vector database, and recommends songs based on user mood queries.

---

## 🚀 Features

- 📂 Upload CSV containing song audio URLs
- 🎧 Download and process audio files
- 🧠 Extract mood, emotion, and song type using Gemini 2.5 Flash
- 🔎 Generate embeddings using SentenceTransformers
- ⚡ Store embeddings in FAISS vector index
- 🧩 Implement Retrieval-Augmented Generation (RAG)
- 🎯 Recommend songs based on semantic similarity
- 💬 Natural language mood-based querying
- 🖥️ Interactive Streamlit UI

---

## 🧠 System Architecture
CSV Upload (Streamlit)
↓
Audio Download
↓
Mock Transcription
↓
Gemini Mood & Emotion Extraction
↓
Embedding Generation
↓
FAISS Vector Store
↓
User Mood Query
↓
Query Embedding
↓
Vector Similarity Search
↓
Context Construction
↓
Gemini Response Generation
↓
Streamlit Display


---

## 🧩 What is RAG in This Project?

This project implements **Retrieval-Augmented Generation (RAG)**:

1. **Retrieval**  
   - User query is converted into an embedding  
   - FAISS retrieves top-K similar songs  

2. **Generation**  
   - Retrieved songs are passed as context to Gemini  
   - Gemini generates a grounded recommendation  

This prevents hallucination and ensures results are based on actual processed song data.

---

## 🛠 Tech Stack

| Technology | Purpose |
|------------|----------|
| Python | Core programming language |
| Streamlit | Frontend UI |
| Gemini 2.5 Flash | LLM for mood extraction & recommendation |
| SentenceTransformers | Embedding generation |
| FAISS | Vector similarity search |
| Pandas | CSV processing |
| NumPy | Numerical vector handling |
| dotenv | Secure API key management |

---

## 📁 Project Structure


song_p/
│
├── app.py # Streamlit UI
├── main.py # Core AI + RAG logic
├── requirements.txt
├── .env # API key (not pushed to GitHub)
└── data/
├── raw_audio/
├── metadata.json
└── vector.index


---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/ranjithjunnu09/Real-Time-Audio-Intelligence-Conversational-Analytics-Platform.git
cd Real-Time-Audio-Intelligence-Conversational-Analytics-Platform
2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Create .env File

Create a file named .env and add:

GEMINI_API_KEY=your_api_key_here
MODEL_NAME=gemini-2.5-flash
5️⃣ Run the Application
streamlit run app.py
📊 How It Works

Upload a CSV file containing:

song_id,audio_url

The system:

Downloads audio

Extracts mood using Gemini

Generates embeddings

Builds FAISS index

Enter your mood:

sad
romantic
nostalgic
energetic

The system retrieves semantically similar songs and generates recommendations.

🧠 AI Concepts Implemented

Retrieval-Augmented Generation (RAG)

Vector Embeddings

Semantic Similarity Search

Prompt Engineering

LLM-based Classification

Context Grounding

Secure API Management
