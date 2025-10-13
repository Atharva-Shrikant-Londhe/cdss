"""
PDF text and table extraction with OCR support for scanned PDFs
"""

import fitz  # PyMuPDF
from typing import List, Dict, Tuple
from PIL import Image
import io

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

class PDFProcessor:
    """Handles PDF text and table extraction"""
    
    def __init__(self):
        pass
    
    def extract_text_and_tables(self, pdf_path: str) -> Tuple[List[Dict], List[dict]]:
        """Extract text and tables from PDF"""
        doc = fitz.open(pdf_path)
        text_blocks = []
        tables = []
        
        print(f"   📖 PDF has {len(doc)} pages")
        
        for page_num, page in enumerate(doc):
            # Extract text blocks
            blocks = page.get_text("blocks")
            print(f"   📄 Page {page_num + 1}: Found {len(blocks)} blocks")
            
            page_text_count = 0
            for block in blocks:
                if block[6] == 0:  # text block
                    text_content = block[4].strip()
                    if text_content:  # Only add non-empty blocks
                        text_blocks.append({
                            'page': page_num + 1,
                            'text': text_content,
                            'bbox': block[:4]
                        })
                        page_text_count += 1
            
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
            
            if page_text_count == 0:
                print(f"      ⚠️ No text extracted from page {page_num + 1}")
            else:
                print(f"      ✓ Extracted {page_text_count} text blocks from page {page_num + 1}")
            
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
        return text_blocks, tables
