"""
Recursive Chunking for Medical Documents using LangChain
Uses RecursiveCharacterTextSplitter with token-based splitting
"""

import re
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tiktoken


class MedicalSemanticChunker:
    """
    Recursive chunking optimized for medical documents
    Uses LangChain's RecursiveCharacterTextSplitter with token-based splitting
    
    Strategy:
    - Token-based splitting (512 tokens per chunk, 100 token overlap)
    - Recursive splitting at natural boundaries (paragraphs, sentences, words)
    - Fast and memory-efficient
    - No embedding model needed for chunking
    
    Features:
    - Token-aware chunking (prevents token overflow in LLMs)
    - Respects document structure (paragraphs, sentences)
    - Configurable overlap for context preservation
    - Fast processing for large documents
    """
    
    def __init__(
        self,
        min_chunk_size: int = 200,
        max_chunk_size: int = 1000,
        chunk_size_tokens: int = 512,
        chunk_overlap_tokens: int = 100,
        encoding_name: str = "cl100k_base"
    ):
        """
        Args:
            min_chunk_size: Minimum characters per chunk (legacy, not used in token mode)
            max_chunk_size: Maximum characters per chunk (legacy, not used in token mode)
            chunk_size_tokens: Target chunk size in tokens (default: 512)
            chunk_overlap_tokens: Overlap between chunks in tokens (default: 100)
            encoding_name: Tokenizer encoding (default: cl100k_base for GPT-4)
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        
        # Initialize tokenizer
        print(f"✓ Initializing recursive chunker with {chunk_size_tokens} tokens, {chunk_overlap_tokens} overlap")
        try:
            self.tokenizer = tiktoken.get_encoding(encoding_name)
        except:
            print(f"   ⚠️ Could not load {encoding_name}, using cl100k_base")
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Initialize LangChain's RecursiveCharacterTextSplitter
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=encoding_name,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        print(f"✓ Recursive chunker ready (token-based, fast, no embeddings needed)")
    
    def chunk_text(self, text_blocks: List[Dict], tables: List[Dict]) -> List[Dict]:
        """
        Create recursive chunks from text blocks and tables using token-based splitting
        
        Args:
            text_blocks: List of text blocks with page info
            tables: List of table data
            
        Returns:
            List of chunk dictionaries
        """
        print(f"   🧠 Recursive chunking: {len(text_blocks)} blocks, {len(tables)} tables")
        
        chunks = []
        chunk_id = 0
        
        # Combine all text blocks into a single document with page markers
        full_text = ""
        page_markers = []  # Track where each page starts
        
        for block in text_blocks:
            page_start = len(full_text)
            page_markers.append({
                'page': block['page'],
                'start': page_start,
                'end': page_start + len(block['text'])
            })
            full_text += block['text'] + "\n\n"
        
        if not full_text.strip():
            print("   ⚠️ No text extracted")
            return chunks
        
        total_chars = len(full_text)
        print(f"   📝 Processing {total_chars} characters with RecursiveCharacterTextSplitter...")
        
        # Use LangChain's RecursiveCharacterTextSplitter
        langchain_chunks = self.text_splitter.split_text(full_text)
        print(f"   🔍 Created {len(langchain_chunks)} chunks ({self.chunk_size_tokens} tokens each, {self.chunk_overlap_tokens} overlap)")
        
        # Convert LangChain chunks to our format with page info
        for chunk_text in langchain_chunks:
            if not chunk_text.strip():
                continue
            
            # Find which page this chunk belongs to
            chunk_start = full_text.find(chunk_text)
            chunk_page = 1  # Default
            
            for marker in page_markers:
                if marker['start'] <= chunk_start < marker['end']:
                    chunk_page = marker['page']
                    break
            
            # Add chunk (RecursiveCharacterTextSplitter handles size automatically)
            chunks.append({
                'chunk_id': chunk_id,
                'text': chunk_text.strip(),
                'page': chunk_page,
                'type': 'text'
            })
            chunk_id += 1
        
        # Add tables as separate chunks
        for table in tables:
            chunks.append({
                'chunk_id': chunk_id,
                'text': table['text'],
                'page': table['page'],
                'type': 'table'
            })
            chunk_id += 1
        
        print(f"   ✅ Created {len(chunks)} recursive chunks")
        return chunks


# Alias for backward compatibility
HybridSemanticChunker = MedicalSemanticChunker
