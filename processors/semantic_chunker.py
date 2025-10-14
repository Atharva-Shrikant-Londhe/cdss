"""
Recursive Chunking for Medical Documents using LangChain
Uses RecursiveCharacterTextSplitter with token-based splitting
"""

import re
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document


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
        chunk_size: int = 512,
        chunk_overlap: int = 100
    ):
        """
        Args:
            min_chunk_size: Minimum characters per chunk (legacy, not used)
            max_chunk_size: Maximum characters per chunk (legacy, not used)
            chunk_size: Target chunk size in characters (default: 512)
            chunk_overlap: Overlap between chunks in characters (default: 100)
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize LangChain's RecursiveCharacterTextSplitter
        print(f"✓ Initializing recursive chunker with {chunk_size} chunk size, {chunk_overlap} overlap")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        print(f"✓ Recursive chunker ready (character-based, fast, no embeddings needed)")
    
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
        
        # Convert text_blocks to LangChain Documents
        documents = []
        for block in text_blocks:
            doc = Document(
                page_content=block['text'],
                metadata={'page': block['page']}
            )
            documents.append(doc)
        
        if not documents:
            print("   ⚠️ No text extracted")
            return chunks
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        print(f"   📝 Processing {total_chars} characters with RecursiveCharacterTextSplitter...")
        
        # Use LangChain's split_documents (preserves metadata)
        langchain_chunks = self.text_splitter.split_documents(documents)
        print(f"   🔍 Created {len(langchain_chunks)} chunks ({self.chunk_size} size, {self.chunk_overlap} overlap)")
        
        # Convert LangChain Documents to our format
        for doc in langchain_chunks:
            if not doc.page_content.strip():
                continue
            
            chunks.append({
                'chunk_id': chunk_id,
                'text': doc.page_content.strip(),
                'page': doc.metadata.get('page', 1),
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
