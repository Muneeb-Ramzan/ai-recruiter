import os
import json
import numpy as np
from pypdf import PdfReader
from google import genai
from google.genai.errors import APIError

def get_gemini_client(api_key=None):
    """
    Returns a GenAI client. Checks parameter first, then environment variable.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)

def get_embedding(text: str, api_key: str = None) -> list:
    """
    Generates embedding for a given text chunk using text-embedding-004.
    """
    client = get_gemini_client(api_key)
    if not client:
        raise ValueError("Gemini API Key is required to generate embeddings.")
    
    try:
        response = client.models.embed_content(
            model="text-embedding-004",
            contents=text
        )
        return response.embeddings[0].values
    except APIError as e:
        # Fallback/reraise
        raise RuntimeError(f"Gemini API call failed: {str(e)}")

class VectorStore:
    def __init__(self, db_path: str = "db/vector_store.json"):
        self.db_path = db_path
        self.documents = []  # list of dicts: {"text": str, "source": str, "embedding": list}
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.load()

    def load(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
            except Exception as e:
                print(f"Error loading vector store: {e}")
                self.documents = []

    def save(self):
        try:
            with open(self.db_path, "w", encoding="utf-8") as f:
                json.dump(self.documents, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving vector store: {e}")

    def add_document(self, text: str, source: str, api_key: str = None):
        """
        Embeds a single document chunk and adds it to the store.
        """
        embedding = get_embedding(text, api_key)
        self.documents.append({
            "text": text,
            "source": source,
            "embedding": embedding
        })
        self.save()

    def add_documents_batch(self, docs_with_sources: list, api_key: str = None):
        """
        Adds multiple documents in a batch. docs_with_sources: list of (text, source) tuples.
        """
        for text, source in docs_with_sources:
            try:
                embedding = get_embedding(text, api_key)
                self.documents.append({
                    "text": text,
                    "source": source,
                    "embedding": embedding
                })
            except Exception as e:
                print(f"Failed to embed chunk from {source}: {e}")
        self.save()

    def search(self, query: str, k: int = 3, api_key: str = None) -> list:
        """
        Searches the vector store using cosine similarity.
        Returns top k matching documents with similarity scores.
        """
        if not self.documents:
            return []
        
        query_vector = get_embedding(query, api_key)
        query_np = np.array(query_vector)

        results = []
        for doc in self.documents:
            doc_vector = np.array(doc["embedding"])
            # Cosine similarity
            dot = np.dot(query_np, doc_vector)
            norm_q = np.linalg.norm(query_np)
            norm_d = np.linalg.norm(doc_vector)
            if norm_q == 0 or norm_d == 0:
                score = 0.0
            else:
                score = float(dot / (norm_q * norm_d))
            
            results.append({
                "text": doc["text"],
                "source": doc["source"],
                "score": score
            })
        
        # Sort descending by score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:k]

def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list:
    """
    Splits text into chunks of specified size with overlap.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

def extract_text(file_path: str) -> str:
    """
    Extracts text from txt and pdf files.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == ".pdf":
        try:
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
        except Exception as e:
            print(f"Error parsing PDF {file_path}: {e}")
            return ""
    else:
        return ""

def index_rag_directory(store: VectorStore, directory_path: str, api_key: str = None):
    """
    Reads all PDF and TXT documents in the directory, chunks them, embeds them,
    and indexes them in the provided VectorStore if not already indexed.
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)
        return
    
    indexed_sources = {doc["source"] for doc in store.documents}
    
    new_chunks = []
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if not os.path.isfile(file_path):
            continue
        
        # Avoid indexing the same file multiple times
        if filename in indexed_sources:
            continue
            
        print(f"Indexing new document: {filename}...")
        raw_text = extract_text(file_path)
        if not raw_text.strip():
            continue
            
        chunks = chunk_text(raw_text)
        for chunk in chunks:
            new_chunks.append((chunk, filename))
            
    if new_chunks:
        store.add_documents_batch(new_chunks, api_key=api_key)
