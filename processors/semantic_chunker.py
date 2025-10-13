"""
Semantic Chunking for Medical Documents using LangChain
Uses Bio_ClinicalBERT for medical-optimized chunking, MedEmbed for final embeddings
"""

import re
from typing import List, Dict
from langchain_experimental.text_splitter import SemanticChunker as LangChainSemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings


class MedicalSemanticChunker:
    """
    Semantic chunking optimized for medical documents
    Uses LangChain's SemanticChunker with Bio_ClinicalBERT
    
    Strategy:
    - Bio_ClinicalBERT (384-dim) for finding semantic boundaries
      * Trained on MIMIC-III clinical notes
      * Better medical context understanding than generic models
      * Fast and CPU-friendly
    - MedEmbed (768-dim) used later for final chunk embeddings (retrieval)
    - Optimal balance of speed and medical accuracy
    
    Features:
    - Semantic similarity-based boundaries
    - Respects medical document structure
    - LangChain integration for robustness
    """
    
    def __init__(
        self,
        min_chunk_size: int = 200,
        max_chunk_size: int = 1000,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 75
    ):
        """
        Args:
            min_chunk_size: Minimum characters per chunk
            max_chunk_size: Maximum characters per chunk
            breakpoint_threshold_type: "percentile", "standard_deviation", or "interquartile"
            breakpoint_threshold_amount: Threshold value (e.g., 75 for 75th percentile)
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        # Use medical-specific embeddings for chunking (Bio_ClinicalBERT)
        print("✓ Initializing semantic chunker with Bio_ClinicalBERT (medical-optimized)")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="emilyalsentzer/Bio_ClinicalBERT",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize LangChain's SemanticChunker
        self.langchain_chunker = LangChainSemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
            breakpoint_threshold_amount=breakpoint_threshold_amount
        )
        print("✓ Semantic chunker ready with Bio_ClinicalBERT (384-dim, CPU-optimized)")
    
    def chunk_text(self, text_blocks: List[Dict], tables: List[Dict]) -> List[Dict]:
        """
        Create semantic chunks from text blocks and tables using LangChain
        
        Args:
            text_blocks: List of text blocks with page info
            tables: List of table data
            
        Returns:
            List of chunk dictionaries
        """
        print(f"   🧠 Semantic chunking: {len(text_blocks)} blocks, {len(tables)} tables")
        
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
        
        # Use LangChain's SemanticChunker to split the text
        print(f"   📝 Processing {len(full_text)} characters with LangChain SemanticChunker...")
        langchain_chunks = self.langchain_chunker.split_text(full_text)
        print(f"   🔍 LangChain created {len(langchain_chunks)} initial chunks")
        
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
            
            # Enforce size limits
            if len(chunk_text) > self.max_chunk_size:
                # Split large chunks
                sub_chunks = self._split_large_chunk(chunk_text, self.max_chunk_size)
                for sub_chunk in sub_chunks:
                    if len(sub_chunk.strip()) >= self.min_chunk_size or len(chunks) == 0:
                        chunks.append({
                            'chunk_id': chunk_id,
                            'text': sub_chunk.strip(),
                            'page': chunk_page,
                            'type': 'text'
                        })
                        chunk_id += 1
            else:
                # Add chunk if it meets minimum size
                if len(chunk_text.strip()) >= self.min_chunk_size or len(chunks) == 0:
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
        
        print(f"   ✅ Created {len(chunks)} semantic chunks")
        return chunks
    
    def _split_large_chunk(self, text: str, max_size: int) -> List[str]:
        """Split a large chunk into smaller pieces at sentence boundaries"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sub_chunks = []
        current = ""
        
        for sentence in sentences:
            if len(current) + len(sentence) > max_size and current:
                sub_chunks.append(current)
                current = sentence
            else:
                current += " " + sentence if current else sentence
        
        if current:
            sub_chunks.append(current)
        
        return sub_chunks


# Alias for backward compatibility
HybridSemanticChunker = MedicalSemanticChunker
