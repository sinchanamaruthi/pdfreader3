from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
import fitz  # PyMuPDF
import os
from typing import List
from PIL import Image
import io
import pytesseract
import openai

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Store last uploaded content in memory for Q&A
doc_content = {"text": "", "ocr_texts": []}

@app.get("/")
def serve_frontend():
    return FileResponse("frontend.html")

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return JSONResponse({"error": "Only PDF files are supported."}, status_code=400)
    file_location = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_location, "wb") as f:
        f.write(await file.read())
    # Extract text and images
    text, images = extract_pdf_content(file_location)
    # OCR on images
    ocr_texts = [ocr_image(img_path) for img_path in images]
    # Store for Q&A
    doc_content["text"] = text
    doc_content["ocr_texts"] = ocr_texts
    return {
        "text": text,
        "images": [os.path.basename(img) for img in images],
        "ocr_texts": ocr_texts
    }

@app.post("/ask/")
async def ask_question(question: str = Form(...)):
    # Combine all extracted text
    context = doc_content["text"] + "\n" + "\n".join(doc_content["ocr_texts"])
    if not context.strip():
        return JSONResponse({"error": "No PDF content uploaded yet."}, status_code=400)
    # Call OpenAI LLM using new API
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt = f"Context from PDF:\n{context}\n\nQuestion: {question}\nAnswer:"
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful financial assistant. Answer questions using only the provided context."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.2
        )
        answer = response.choices[0].message.content.strip()
        return {"answer": answer}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

def extract_pdf_content(pdf_path: str):
    doc = fitz.open(pdf_path)
    full_text = ""
    images = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        full_text += page.get_text()
        image_list = page.get_images(full=True)
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image = Image.open(io.BytesIO(image_bytes))
            image_path = os.path.join(UPLOAD_DIR, f"{os.path.basename(pdf_path)}_page{page_num}_img{img_index}.png")
            image.save(image_path)
            images.append(image_path)
    return full_text, images

def ocr_image(image_path: str) -> str:
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        return f"OCR failed for {image_path}: {e}"
