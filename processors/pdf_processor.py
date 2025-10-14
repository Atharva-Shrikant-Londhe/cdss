"""
PDF text and table extraction with OCR support for scanned PDFs
Uses multi-column aware extraction for better text ordering
LangChain-based document loading
"""

import fitz  # PyMuPDF
from typing import List, Dict, Tuple, Iterator
from PIL import Image
import io
from langchain.document_loaders.base import BaseLoader
from langchain.schema import Document

# Try to import OCR library (EasyOCR - pure Python, no external dependencies)
try:
    import easyocr
    OCR_AVAILABLE = True
    OCR_READER = None  # Will be initialized on first use
    print("✓ EasyOCR available for scanned PDF processing")
except ImportError:
    OCR_AVAILABLE = False
    OCR_READER = None
    print("⚠️ EasyOCR not available. Install with: pip install easyocr")

class PDFProcessor(BaseLoader):
    """Handles PDF text and table extraction with multi-column awareness and LangChain integration"""
    
    def __init__(self, file_path: str = None):
        self.file_path = file_path
    
    def extract_text_and_tables(self, pdf_path: str) -> Tuple[List[Dict], List[dict]]:
        """Extract text and tables from PDF with proper column handling"""
        doc = fitz.open(pdf_path)
        text_blocks = []
        tables = []
        
        total_pages = len(doc)
        print(f"   📖 PDF has {total_pages} pages")
        
        for page_num, page in enumerate(doc):
            # Extract text with column awareness
            page_text = self._extract_page_with_columns(page)
            
            # Progress logging every 100 pages or at the end
            if (page_num + 1) % 100 == 0 or (page_num + 1) == total_pages:
                print(f"   📄 Processed {page_num + 1}/{total_pages} pages")
            
            page_text_count = 0
            if page_text.strip():
                text_blocks.append({
                    'page': page_num + 1,
                    'text': page_text,
                    'bbox': (0, 0, page.rect.width, page.rect.height)
                })
                page_text_count = 1
            
            # If no text found, try OCR (for scanned/image PDFs)
            if page_text_count == 0 and OCR_AVAILABLE:
                print(f"      🔍 No text found, attempting OCR on page {page_num + 1}...")
                try:
                    global OCR_READER
                    # Initialize EasyOCR reader on first use (lazy loading)
                    if OCR_READER is None:
                        print(f"      📥 Initializing EasyOCR (first time only)...")
                        OCR_READER = easyocr.Reader(['en'], gpu=False)
                    
                    # Convert page to image
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
                    img_bytes = pix.tobytes("png")
                    
                    # Perform OCR with EasyOCR
                    import numpy as np
                    img = Image.open(io.BytesIO(img_bytes))
                    img_array = np.array(img)
                    
                    results = OCR_READER.readtext(img_array)
                    
                    # Combine all detected text
                    ocr_text = " ".join([text for (bbox, text, prob) in results])
                    
                    if ocr_text.strip():
                        text_blocks.append({
                            'page': page_num + 1,
                            'text': ocr_text.strip(),
                            'bbox': (0, 0, page.rect.width, page.rect.height)
                        })
                        page_text_count = 1
                        print(f"      ✓ OCR extracted {len(ocr_text)} characters from page {page_num + 1}")
                except Exception as e:
                    print(f"      ⚠️ OCR failed on page {page_num + 1}: {e}")
            
            # Extract tables (with error handling for textpage issues)
            try:
                tabs = page.find_tables()
                for table in tabs:
                    try:
                        df = table.to_pandas()
                        tables.append({
                            'page': page_num + 1,
                            'data': df,
                            'text': df.to_string()
                        })
                    except:
                        pass
            except ValueError as e:
                # Skip table extraction if textpage error occurs
                if "not a textpage" in str(e):
                    pass  # Silently skip - this is common with certain PDF structures
                else:
                    print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
            except Exception as e:
                print(f"      ⚠️ Table extraction failed on page {page_num + 1}: {e}")
        
        doc.close()
        print(f"   ✅ Extracted {len(text_blocks)} text blocks and {len(tables)} tables")
        return text_blocks, tables
    
    def _extract_page_with_columns(self, page) -> str:
        """Extract text from page with proper column detection and OCR fallback"""
        # Get text blocks with position information
        blocks = page.get_text("dict")
        
        text_blocks = []
        for block in blocks["blocks"]:
            if "lines" in block:  # Text block (not image)
                block_text = ""
                block_bbox = block["bbox"]
                
                for line in block["lines"]:
                    line_text = ""
                    for span in line["spans"]:
                        line_text += span["text"]
                    if line_text.strip():
                        block_text += line_text.strip() + " "
                
                if block_text.strip():
                    text_blocks.append({
                        "text": block_text.strip(),
                        "x": block_bbox[0],
                        "y": block_bbox[1],
                        "bbox": block_bbox
                    })
        
        # If no text found, try OCR (for scanned/image PDFs)
        if not text_blocks and OCR_AVAILABLE:
            page_num = page.number
            print(f"      🔍 No text found, attempting OCR on page {page_num + 1}...")
            try:
                global OCR_READER
                # Initialize EasyOCR reader on first use (lazy loading)
                if OCR_READER is None:
                    print(f"      📥 Initializing EasyOCR (first time only)...")
                    OCR_READER = easyocr.Reader(['en'], gpu=False)
                
                # Convert page to image
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
                img_bytes = pix.tobytes("png")
                
                # Perform OCR with EasyOCR
                import numpy as np
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(img_bytes))
                img_array = np.array(img)
                
                results = OCR_READER.readtext(img_array)
                
                # Combine all detected text
                ocr_text = " ".join([text for (bbox, text, prob) in results])
                
                if ocr_text.strip():
                    print(f"      ✓ OCR extracted {len(ocr_text)} characters from page {page_num + 1}")
                    return ocr_text
            except Exception as e:
                print(f"      ⚠️ OCR failed on page {page_num + 1}: {e}")
        
        # Sort blocks by reading order (columns, then top-to-bottom)
        sorted_blocks = self._sort_by_reading_order(text_blocks)
        
        # Combine text with proper line breaks
        return "\n".join(block["text"] for block in sorted_blocks)
    
    def _sort_by_reading_order(self, blocks: List[dict]) -> List[dict]:
        """Sort blocks in proper reading order: left column first, then right column"""
        if not blocks:
            return blocks
        
        # Detect columns by X position clustering
        page_width = max(block["bbox"][2] for block in blocks) if blocks else 0
        x_positions = sorted(set(block["x"] for block in blocks))
        
        # Find column boundaries by detecting significant gaps
        columns = []
        if len(x_positions) > 1:
            current_start = x_positions[0]
            for i in range(1, len(x_positions)):
                gap = x_positions[i] - x_positions[i-1]
                if gap > page_width * 0.08:  # 8% of page width indicates column break
                    columns.append((current_start, x_positions[i-1]))
                    current_start = x_positions[i]
            columns.append((current_start, x_positions[-1]))
        else:
            columns = [(x_positions[0], x_positions[0]) if x_positions else (0, 0)]
        
        # Sort by column first, then by Y position within column
        def sort_key(block):
            x, y = block["x"], block["y"]
            
            # Determine which column this block belongs to
            column_idx = 0
            for i, (col_start, col_end) in enumerate(columns):
                if x >= col_start - 10:  # Small tolerance for alignment
                    column_idx = i
            
            return (column_idx, y)  # Sort by column, then by vertical position
        
        return sorted(blocks, key=sort_key)
    
    def load(self) -> List[Document]:
        """Load PDF and return LangChain Documents with proper column handling"""
        if not self.file_path:
            raise ValueError("file_path must be set in __init__ to use load()")
        
        documents = []
        
        print("🔄 Starting LangChain PDF loading...")
        doc = fitz.open(self.file_path)
        total_pages = len(doc)
        print(f"📖 PDF loaded: {total_pages} pages")
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text with column awareness
            page_text = self._extract_page_with_columns(page)
            
            if page_text.strip():
                # Create LangChain Document
                langchain_doc = Document(
                    page_content=page_text,
                    metadata={
                        "source": self.file_path,
                        "page": page_num + 1,
                        "total_pages": len(doc)
                    }
                )
                documents.append(langchain_doc)
            
            # Progress logging every 100 pages or at the end
            if (page_num + 1) % 100 == 0 or (page_num + 1) == total_pages:
                print(f"📄 LangChain loading: Processed {page_num + 1}/{total_pages} pages")
        
        doc.close()
        print(f"✅ Completed loading {len(documents)} LangChain documents from PDF")
        return documents
    
    def lazy_load(self) -> Iterator[Document]:
        """Lazy loading implementation for memory efficiency"""
        if not self.file_path:
            raise ValueError("file_path must be set in __init__ to use lazy_load()")
        
        print("🔄 Starting lazy LangChain PDF loading...")
        doc = fitz.open(self.file_path)
        total_pages = len(doc)
        print(f"📖 PDF loaded: {total_pages} pages")
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = self._extract_page_with_columns(page)
            
            if page_text.strip():
                # Progress logging every 100 pages or at the end
                if (page_num + 1) % 100 == 0 or (page_num + 1) == total_pages:
                    print(f"📄 Lazy loading: Processed {page_num + 1}/{total_pages} pages")
                
                yield Document(
                    page_content=page_text,
                    metadata={
                        "source": self.file_path,
                        "page": page_num + 1,
                        "total_pages": len(doc)
                    }
                )
        
        doc.close()
        print(f"✅ Completed lazy loading from PDF")
