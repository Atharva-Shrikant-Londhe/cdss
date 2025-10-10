"""
Dynamic text chunking
"""

import re
from typing import List, Dict

class DynamicChunker:
    """Creates dynamic chunks based on content structure"""
    
    def __init__(self, min_chunk_size: int = 200, max_chunk_size: int = 1000):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
    
    def chunk_text(self, text_blocks: List[Dict], tables: List[Dict]) -> List[Dict]:
        """Create dynamic chunks from text blocks and tables"""
        chunks = []
        chunk_id = 0
        
        # Debug logging
        print(f"   📄 Received {len(text_blocks)} text blocks and {len(tables)} tables")
        if len(text_blocks) > 0:
            total_chars = sum(len(block.get('text', '')) for block in text_blocks)
            print(f"   📝 Total characters in text blocks: {total_chars}")
        
        # Process text blocks
        current_chunk = ""
        current_page = 1
        
        for block in text_blocks:
            text = block['text']
            page = block['page']
            
            # Check for natural boundaries (paragraphs, sections)
            if self._is_section_boundary(text) and current_chunk:
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append({
                        'chunk_id': chunk_id,
                        'text': current_chunk.strip(),
                        'page': current_page,
                        'type': 'text'
                    })
                    chunk_id += 1
                    current_chunk = ""
            
            current_chunk += " " + text
            current_page = page
            
            # Force split if chunk too large
            if len(current_chunk) >= self.max_chunk_size:
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': current_chunk.strip(),
                    'page': current_page,
                    'type': 'text'
                })
                chunk_id += 1
                current_chunk = ""
        
        # Add remaining chunk
        # IMPORTANT: For small PDFs, always add the chunk even if below min_chunk_size
        if current_chunk.strip():
            # Only enforce min_chunk_size if we already have chunks
            if len(chunks) > 0 or len(current_chunk) >= self.min_chunk_size:
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': current_chunk.strip(),
                    'page': current_page,
                    'type': 'text'
                })
                chunk_id += 1
            # For very small documents, create at least one chunk
            elif len(current_chunk) >= 50:  # Absolute minimum: 50 chars
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': current_chunk.strip(),
                    'page': current_page,
                    'type': 'text'
                })
                chunk_id += 1
        
        # Process tables as separate chunks
        for table in tables:
            chunks.append({
                'chunk_id': chunk_id,
                'text': table['text'],
                'page': table['page'],
                'type': 'table'
            })
            chunk_id += 1
        
        # FALLBACK: If no chunks created but we have text, create one chunk with all text
        if len(chunks) == 0 and current_chunk.strip():
            chunks.append({
                'chunk_id': 0,
                'text': current_chunk.strip(),
                'page': current_page,
                'type': 'text'
            })
        
        return chunks
    
    def _is_section_boundary(self, text: str) -> bool:
        """Detect section boundaries"""
        patterns = [
            r'^[A-Z][A-Z\s]+:',  # ALL CAPS headers
            r'^\d+\.',  # Numbered sections
            r'^[IVX]+\.',  # Roman numeral sections
            r'^(Introduction|Methods|Results|Discussion|Conclusion)',
        ]
        return any(re.match(pattern, text.strip()) for pattern in patterns)
