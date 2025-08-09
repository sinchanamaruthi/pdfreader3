# Financial Stock PDF Assistant

This project is a FastAPI backend that allows users to upload PDF files (including financial reports), extracts both text and images, and prepares the content for question answering using an LLM (e.g., GPT-4).

## Features
- Upload PDF files via API
- Extracts all text and images from the PDF
- OCR on images to extract text
- Ask questions about the PDF using OpenAI GPT

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Install Tesseract OCR (for image-to-text):
   - Windows: Download from https://github.com/tesseract-ocr/tesseract
   - macOS: `brew install tesseract`
   - Linux: `sudo apt-get install tesseract-ocr`

3. Set your OpenAI API key as an environment variable:
   ```bash
   set OPENAI_API_KEY=your_openai_api_key_here  # Windows
   export OPENAI_API_KEY=your_openai_api_key_here  # macOS/Linux
   ```

4. Start the FastAPI server:
   ```bash
   uvicorn main:app --reload
   ```

## Usage
- POST `/upload_pdf/` with a PDF file to extract its text and images.
- POST `/ask/` with a `question` (form field) to get an answer based on the last uploaded PDF.
- The API will return the extracted text, OCR results, and answers to your questions.

## Next Steps
- (Optional) Build a frontend for easier interaction.
