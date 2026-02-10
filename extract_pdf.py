import fitz
import sys
import os

def extract_text(pdf_path, output_path):
    try:
        # Check if file exists
        if not os.path.exists(pdf_path):
            print(f"Error: File {pdf_path} not found.")
            return

        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Successfully extracted text to {output_path}")
    except Exception as e:
        print(f"Error extraction: {e}")

if __name__ == "__main__":
    pdf_path = "s10586-025-05913-w.pdf"
    output_path = "paper_content.txt"
    extract_text(pdf_path, output_path)
