"""
Configuration settings for Medical CDSS with MongoDB Atlas Support
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv
load_dotenv()

@dataclass
class Config:
    # API Keys
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY")
    
    # Model Settings
    MEDICAL_NER_MODEL: str = "blaze999/Medical-NER"
    EMBEDDING_MODEL: str = "abhinand/MedEmbed-base-v0.1"
    GEMINI_MODEL: str = "gemini-2.5-flash"
    
    # Chunking Parameters (Semantic Chunking Always Enabled)
    MIN_CHUNK_SIZE: int = 50  # Reduced to support small test PDFs
    MAX_CHUNK_SIZE: int = 1000
    
    # Semantic Chunking Configuration
    SEMANTIC_SIMILARITY_THRESHOLD: float = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.75"))
    ENTITY_COHERENCE_WEIGHT: float = float(os.getenv("ENTITY_COHERENCE_WEIGHT", "0.3"))
    
    # Retrieval Parameters
    TOP_K_CHUNKS: int = 5
    
    # Vector Store Configuration
    USE_MONGODB: bool = os.getenv("USE_MONGODB", "true").lower() == "true"
    
    # MongoDB Atlas Configuration
    MONGODB_CONNECTION_STRING: str = os.getenv("MONGODB_CONNECTION_STRING")
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE")
    MONGODB_COLLECTION: str = os.getenv("MONGODB_COLLECTION")
    MONGODB_INDEX_NAME: str = os.getenv("MONGODB_INDEX_NAME")
    
    # Fallback FAISS Vector Store (if MongoDB not available)
    VECTOR_STORE_PATH: str = "data/medical_vectorstore"
    
    # Paths
    PDF_INPUT_DIR: str = "data/pdfs"
    OUTPUT_DIR: str = "output"