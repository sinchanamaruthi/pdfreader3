import os
from typing import Optional

import streamlit as st

try:
    import fitz  # PyMuPDF
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyMuPDF (fitz) is required. Ensure it is in requirements.txt.") from e


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Return concatenated text from all pages using PyMuPDF."""
    document = fitz.open(stream=file_bytes, filetype="pdf")
    all_pages_text: list[str] = []
    for page in document:
        all_pages_text.append(page.get_text())
    document.close()
    return "\n".join(all_pages_text).strip()


def ocr_pdf(
    file_bytes: bytes,
    dpi: int = 300,
    lang: str = "eng",
    poppler_path: Optional[str] = None,
    tesseract_cmd: Optional[str] = None,
    max_pages: Optional[int] = None,
    first_n_pages_only: bool = False,
) -> str:
    """Extract text from a PDF via OCR.

    Priority:
    1) Use PyMuPDF rendering (no Poppler dependency)
    2) Fallback to pdf2image + Poppler if available

    Env vars used when available:
    - POPPLER_PATH: path to Poppler binaries (Windows)
    - TESSERACT_CMD: full path to tesseract executable (Windows)
    """
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore

    if tesseract_cmd is None:
        tesseract_cmd = os.getenv("TESSERACT_CMD")
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # 1) Try OCR using PyMuPDF rendering
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        page_indices = range(len(doc))
        if first_n_pages_only and max_pages is not None:
            page_indices = range(min(max_pages, len(doc)))

        text_parts: list[str] = []
        for i in page_indices:
            page = doc[i]
            pix = page.get_pixmap(matrix=matrix)
            mode = "RGBA" if pix.alpha else "RGB"
            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
            if mode == "RGBA":
                img = img.convert("RGB")
            page_text = pytesseract.image_to_string(img, lang=lang)
            text_parts.append(page_text)
        doc.close()
        combined = "\n".join(t for t in text_parts if t).strip()
        if combined:
            return combined
    except Exception:
        # Fall through to pdf2image
        pass

    # 2) Fallback to pdf2image + Poppler
    try:
        from pdf2image import convert_from_bytes  # type: ignore

        if poppler_path is None:
            poppler_path = os.getenv("POPPLER_PATH")

        images = convert_from_bytes(file_bytes, dpi=dpi, poppler_path=poppler_path)
        if first_n_pages_only and max_pages:
            images = images[:max_pages]

        ocr_text_parts: list[str] = []
        for img in images:
            try:
                page_text = pytesseract.image_to_string(img, lang=lang)
            finally:
                img.close()
            if page_text:
                ocr_text_parts.append(page_text)
        return "\n".join(ocr_text_parts).strip()
    except Exception as e:
        raise RuntimeError(
            "OCR failed. If this is a Windows machine and the fallback path was used, ensure Poppler is installed and `POPPLER_PATH` points to its `bin` folder."
        ) from e


def trim_context(text: str, max_chars: int = 12000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n\n…\n\n" + tail


def _ask_openai_v1(question: str, context: str) -> str:
    from openai import OpenAI  # type: ignore

    client = OpenAI()
    messages = [
        {
            "role": "system",
            "content": (
                "You are a financial document Q&A assistant. Answer using only the provided context. "
                "If the answer is not present, say you don't know. Be concise and include figures and dates when relevant."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def _ask_openai_v0(question: str, context: str) -> str:
    import openai  # type: ignore

    openai.api_key = os.getenv("OPENAI_API_KEY")
    messages = [
        {
            "role": "system",
            "content": (
                "You are a financial document Q&A assistant. Answer using only the provided context. "
                "If the answer is not present, say you don't know. Be concise and include figures and dates when relevant."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]

    # Old SDK models; choose one commonly available in older accounts
    model_name = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-3.5-turbo")
    response = openai.ChatCompletion.create(model=model_name, messages=messages, temperature=0.2)
    return response.choices[0].message["content"]


def ask_model(question: str, context: str) -> str:
    try:
        return _ask_openai_v1(question, context)
    except Exception:
        return _ask_openai_v0(question, context)


def ensure_api_key_present() -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return api_key


st.set_page_config(page_title="Financial PDF Assistant", page_icon="📄", layout="centered")
st.title("Financial PDF Assistant")

api_key = ensure_api_key_present()
if not api_key:
    st.info(
        "Set your OpenAI API key as environment variable `OPENAI_API_KEY` (Streamlit Cloud: Secrets → add `OPENAI_API_KEY`)."
    )

with st.sidebar:
    st.header("Instructions")
    st.markdown(
        "- Upload a PDF.\n"
        "- Choose OCR if the PDF is scanned (images).\n"
        "- Ask questions grounded in the document."
    )
    use_ocr = st.checkbox("Use OCR (for scanned PDFs)")
    ocr_lang = st.selectbox("OCR language", ["eng", "deu", "fra", "spa", "ita", "por"], index=0)
    ocr_dpi = st.slider("OCR resolution (DPI)", min_value=150, max_value=400, value=300, step=50)
    limit_pages = st.checkbox("OCR only first N pages (faster)")
    num_pages = 1
    if limit_pages:
        num_pages = st.number_input("Number of pages", min_value=1, max_value=100, value=3, step=1)

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded_pdf is not None:
    if st.button("Process PDF"):
        file_bytes = uploaded_pdf.read()
        extracted_text = ""

        if not use_ocr:
            with st.spinner("Extracting text from PDF…"):
                extracted_text = extract_text_from_pdf(file_bytes)
        # Fallback to OCR if requested or no text extracted
        if use_ocr or not extracted_text.strip():
            with st.spinner("Running OCR (this may take a while)…"):
                try:
                    extracted_text = ocr_pdf(
                        file_bytes=file_bytes,
                        dpi=int(ocr_dpi),
                        lang=ocr_lang,
                        first_n_pages_only=bool(limit_pages),
                        max_pages=int(num_pages) if limit_pages else None,
                    )
                except Exception as e:  # pragma: no cover
                    st.error(f"OCR failed: {e}")
        st.session_state["doc_text"] = extracted_text

        if st.session_state.get("doc_text"):
            st.success("PDF processed.")
        else:
            st.warning("No text could be extracted from this PDF.")

if "doc_text" in st.session_state and st.session_state["doc_text"]:
    st.subheader("Ask a question about the PDF")
    question = st.text_area("Your question", placeholder="e.g., What is the total revenue for 2023?", height=80)
    if st.button("Ask"):
        if not api_key:
            st.error("OPENAI_API_KEY is missing. Set it and rerun.")
        elif not question.strip():
            st.warning("Please type a question.")
        else:
            context = trim_context(st.session_state["doc_text"], max_chars=12000)
            with st.spinner("Thinking…"):
                try:
                    answer = ask_model(question.strip(), context)
                except Exception as e:  # pragma: no cover
                    answer = f"Failed to get answer: {e}"
            st.markdown("**Answer**")
            st.write(answer)

with st.expander("Preview extracted text"):
    if "doc_text" in st.session_state and st.session_state["doc_text"]:
        st.text_area("Extracted text", st.session_state["doc_text"][:20000], height=240)
    else:
        st.caption("No text extracted yet.")


