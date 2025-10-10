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
            # Extract text blocks using multiple methods
            blocks = page.get_text("blocks")
            print(f"   📄 Page {page_num + 1}: Found {len(blocks)} blocks")

            page_text_count = 0
            page_text_content = ""

            # Method 1: Extract using blocks
            for block in blocks:
                if block[6] == 0:  # text block
                    text_content = block[4].strip()
                    if text_content:
                        text_blocks.append({
                            'page': page_num + 1,
                            'text': text_content,
                            'bbox': block[:4]
                        })
                        page_text_count += 1
                        page_text_content += " " + text_content

            # Method 2: Try dict method if blocks didn't find much text
            if page_text_count == 0:
                try:
                    dict_text = page.get_text("dict")
                    if dict_text and 'blocks' in dict_text:
                        for block in dict_text['blocks']:
                            if 'lines' in block:
                                for line in block['lines']:
                                    if 'spans' in line:
                                        line_text = ""
                                        for span in line['spans']:
                                            if 'text' in span:
                                                line_text += span['text']
                                        if line_text.strip():
                                            text_blocks.append({
                                                'page': page_num + 1,
                                                'text': line_text.strip(),
                                                'bbox': (0, 0, 0, 0)  # Dict method doesn't provide bbox easily
                                            })
                                            page_text_count += 1
                                            page_text_content += " " + line_text.strip()
                except Exception as e:
                    print(f"      ⚠️ Dict extraction failed: {e}")

            # Method 3: Try simple text extraction
            if page_text_count == 0:
                try:
                    simple_text = page.get_text().strip()
                    if simple_text and len(simple_text) > 10:  # Only if substantial text
                        text_blocks.append({
                            'page': page_num + 1,
                            'text': simple_text,
                            'bbox': (0, 0, page.rect.width, page.rect.height)
                        })
                        page_text_count = 1
                        page_text_content = simple_text
                        print(f"      ✓ Simple text extraction found {len(simple_text)} characters")
                except Exception as e:
                    print(f"      ⚠️ Simple text extraction failed: {e}")

            # Method 4: Check if page has actual content before OCR
            should_try_ocr = False
            if page_text_count == 0:
                # Check if page has any content at all
                try:
                    # Check if page has images or other elements
                    images = page.get_images()
                    drawings = page.get_drawings()

                    # If page has images or drawings, it might need OCR
                    if images or drawings:
                        should_try_ocr = True
                        print(f"      🔍 Page has {len(images)} images and {len(drawings)} drawings, attempting OCR...")
                    else:
                        # Check page dimensions and see if it's likely blank
                        pix = page.get_pixmap(matrix=fitz.Matrix(0.1, 0.1))  # Low res for quick check
                        if pix.width * pix.height > 1000:  # Page has reasonable size
                            should_try_ocr = True
                            print(f"      🔍 Page appears non-blank (size: {pix.width}x{pix.height}), attempting OCR...")
                        else:
                            print(f"      ⚠️ Page appears blank or too small, skipping OCR")
                except Exception as e:
                    print(f"      ⚠️ Content check failed: {e}")
                    should_try_ocr = False

            # Method 5: OCR as last resort for pages that seem to have content
            if page_text_count == 0 and OCR_AVAILABLE and should_try_ocr:
                print(f"      🔍 No text found with extraction methods, attempting OCR on page {page_num + 1}...")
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

                    if ocr_text.strip() and len(ocr_text.strip()) > 20:  # Only meaningful text
                        text_blocks.append({
                            'page': page_num + 1,
                            'text': ocr_text.strip(),
                            'bbox': (0, 0, page.rect.width, page.rect.height)
                        })
                        page_text_count = 1
                        print(f"      ✓ OCR extracted {len(ocr_text)} characters from page {page_num + 1}")
                    else:
                        print(f"      ⚠️ OCR found minimal text ({len(ocr_text)} chars), likely blank page")
                except Exception as e:
                    print(f"      ⚠️ OCR failed on page {page_num + 1}: {e}")

            if page_text_count == 0:
                print(f"      ⚠️ No text extracted from page {page_num + 1}")
            else:
                print(f"      ✓ Extracted {page_text_count} text blocks from page {page_num + 1}")

            # Extract tables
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

        doc.close()
        return text_blocks, tables
