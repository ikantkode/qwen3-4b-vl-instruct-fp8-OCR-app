"""
Streamlit Testing App for Qwen3-VL-4B-Instruct-FP8
A user-friendly interface to test vision-language model capabilities.
Now with PDF batch processing support!
"""

import streamlit as st
import base64
import requests
from PIL import Image
import io
from openai import OpenAI
import time
import fitz  # PyMuPDF for PDF processing
from concurrent.futures import ThreadPoolExecutor, as_completed

# Page configuration
st.set_page_config(
    page_title="Qwen3-VL-4B-FP8 Test Console",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "api_url" not in st.session_state:
    st.session_state.api_url = "http://localhost:8000"
if "model_name" not in st.session_state:
    st.session_state.model_name = "Qwen/Qwen3-VL-4B-Instruct-FP8"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_images" not in st.session_state:
    st.session_state.pdf_images = {}
if "current_image" not in st.session_state:
    st.session_state.current_image = None
if "file_type" not in st.session_state:
    st.session_state.file_type = None
if "processing_results" not in st.session_state:
    st.session_state.processing_results = []

# vLLM Configuration constants
MAX_IMAGE_DIMENSION = 2048  # Resize larger images to fit in context
VLLM_MAX_SEQS = 8  # vLLM can process this many sequences concurrently (4B-FP8)
VISION_TOKENS_PER_IMAGE = 256  # Approximate base tokens for image

def check_server_health(api_url):
    """Check if vLLM server is running and healthy."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False

def get_model_info(api_url):
    """Get available models from vLLM server."""
    try:
        response = requests.get(f"{api_url}/v1/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get("data", [])
        return []
    except requests.exceptions.RequestException:
        return []

def resize_image_if_needed(image, max_dim=MAX_IMAGE_DIMENSION):
    """Resize image if it's too large to fit in context window."""
    width, height = image.size
    max_dimension = max(width, height)

    if max_dimension > max_dim:
        # Calculate scale factor
        scale_factor = max_dim / max_dimension
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        return image.resize((new_width, new_height), Image.LANCZOS)

    return image

def convert_pdf_to_images(pdf_file, max_dim=MAX_IMAGE_DIMENSION):
    """Convert PDF pages to PIL Images using PyMuPDF with smart resizing."""
    pdf_document = fitz.open(stream=pdf_file.read(), filetype="pdf")
    images = {}

    for page_num in range(len(pdf_document)):
        page = pdf_document[page_num]

        # Get page dimensions first
        rect = page.rect
        page_width = int(rect.width)
        page_height = int(rect.height)

        # Calculate zoom factor to fit within max dimension
        max_page_dim = max(page_width, page_height)
        zoom = 1.0
        if max_page_dim > max_dim:
            zoom = max_dim / max_page_dim

        # Render page to pixmap (image) with calculated zoom
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        # Convert to PIL Image
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        # Get dimensions for display
        width = pix.width
        height = pix.height

        images[page_num + 1] = {
            "image": img,
            "width": width,
            "height": height,
            "text_preview": page.get_text("text")[:100] if page.get_text("text") else "[No text detected]"
        }

    pdf_document.close()
    return images

def encode_image_to_base64(image):
    """Convert PIL Image to base64 string."""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def process_single_page(api_url, page_num, page_data, prompt, model_name, max_tokens=2048, temperature=0.1):
    """Process a single page - designed for concurrent execution."""
    client = OpenAI(
        base_url=f"{api_url}/v1",
        api_key="dummy-key"
    )

    base64_image = encode_image_to_base64(page_data["image"])

    try:
        start_time = time.time()
        response = client.chat.completions.create(
            model=model_name,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
                    {"type": "text", "text": prompt}
                ]
            }],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        elapsed_time = time.time() - start_time

        return {
            "page": page_num,
            "success": True,
            "text": response.choices[0].message.content,
            "tokens_used": response.usage.total_tokens if hasattr(response, 'usage') else "N/A",
            "time_elapsed": round(elapsed_time, 2)
        }

    except Exception as e:
        return {
            "page": page_num,
            "success": False,
            "error": str(e)
        }

def process_all_pages_concurrent(api_url, pdf_images, prompt, model_name, max_tokens=2048, temperature=0.1, max_workers=VLLM_MAX_SEQS):
    """Process all PDF pages concurrently using vLLM's batching capability."""
    results = []
    total_pages = len(pdf_images)

    # Create progress tracking
    progress_bar = st.progress(0, text=f"Processing 0/{total_pages} pages...")
    status_text = st.empty()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_page = {
            executor.submit(
                process_single_page,
                api_url,
                page_num,
                page_data,
                prompt,
                model_name,
                max_tokens,
                temperature
            ): page_num
            for page_num, page_data in pdf_images.items()
        }

        # Process as they complete
        completed = 0
        for future in as_completed(future_to_page):
            result = future.result()
            results.append(result)
            completed += 1

            # Update progress
            progress = completed / total_pages
            progress_bar.progress(progress, text=f"Processing {completed}/{total_pages} pages...")
            status_text.markdown(f"**Completed:** Page {result['page']} - {'✅ Success' if result['success'] else '❌ Failed'}")

    progress_bar.empty()
    status_text.empty()

    # Sort results by page number
    results.sort(key=lambda x: x['page'])
    return results

# Sidebar - Server Configuration
with st.sidebar:
    st.title("🔧 Configuration")

    # Server connection settings
    st.subheader("Server Connection")
    api_url = st.text_input(
        "API URL",
        value=st.session_state.api_url,
        help="vLLM server endpoint"
    )
    st.session_state.api_url = api_url

    # Health check button
    if st.button("🔍 Check Server Health", use_container_width=True):
        with st.spinner("Checking server status..."):
            is_healthy = check_server_health(api_url)

            if is_healthy:
                st.success("✅ Server is running and healthy!")
                models = get_model_info(api_url)
                if models:
                    st.info(f"📦 Available models: {len(models)}")
                    for model in models:
                        st.text(f"  • {model.get('id', 'Unknown')}")
            else:
                st.error("❌ Cannot connect to server.")

    st.divider()

    # vLLM Batch Info
    st.subheader("📊 vLLM Batch Processing")
    st.info(f"""
    **Concurrent Requests:** {VLLM_MAX_SEQS}

    vLLM can process {VLLM_MAX_SEQS} requests concurrently using continuous batching.

    **For Laravel integration:**
    - Send up to {VLLM_MAX_SEQS} page requests at once
    - vLLM will automatically batch and process them
    - Queue additional requests on your side
    """)

    st.divider()

    # Inference parameters
    st.subheader("Inference Parameters")
    max_tokens = st.slider(
        "Max Tokens (per page)",
        min_value=256,
        max_value=4096,
        value=2048,
        step=256,
        help="Maximum output tokens to generate per page"
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.1,
        step=0.1,
        help="Sampling temperature (lower = more deterministic)"
    )

    st.divider()

    # Quick prompts
    st.subheader("💬 Quick Prompts")

    quick_prompts = {
        "OCR - Extract Text": "Extract all text from this document. Preserve layout and formatting as much as possible.",
        "Document Analysis": "Analyze this document and provide a structured summary of its contents.",
        "Construction Drawing": "Analyze this construction drawing. Identify all visible elements, dimensions, labels, and any notes or specifications.",
        "Table Extraction": "Extract all tables from this document and format them as markdown.",
        "Technical Diagram": "Explain this technical diagram in detail. Describe all components and their relationships.",
        "Custom": ""
    }

    selected_prompt = st.selectbox(
        "Select a prompt template",
        options=list(quick_prompts.keys()),
        help="Choose a pre-configured prompt or select Custom"
    )

    if selected_prompt == "Custom":
        user_prompt = st.text_area(
            "Custom Prompt",
            value="Describe this document in detail.",
            height=100
        )
    else:
        user_prompt = st.text_area(
            "Prompt",
            value=quick_prompts[selected_prompt],
            height=100
        )

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📸 Input")

    # File upload
    uploaded_file = st.file_uploader(
        "Upload an image or PDF",
        type=["png", "jpg", "jpeg", "webp", "bmp", "gif", "pdf"],
        help="Supported formats: PNG, JPG, WEBP, BMP, GIF, PDF"
    )

    if uploaded_file is not None:
        file_type = uploaded_file.type

        if file_type == "application/pdf":
            st.session_state.file_type = "pdf"

            with st.spinner("Converting PDF to images..."):
                st.session_state.pdf_images = convert_pdf_to_images(uploaded_file)

            num_pages = len(st.session_state.pdf_images)
            total_pixels = sum(
                data['width'] * data['height']
                for data in st.session_state.pdf_images.values()
            )

            st.info(f"""
            **PDF Details:**
            - Total Pages: {num_pages}
            - Total Megapixels: {total_pixels / 1_000_000:.1f} MP
            - Processing will use up to {VLLM_MAX_SEQS} concurrent requests
            """)

            # Processing mode selection
            st.subheader("Processing Mode")

            col_a, col_b = st.columns(2)
            with col_a:
                process_mode = st.radio(
                    "Choose mode:",
                    options=["🚀 Process All Pages", "📄 Single Page"],
                    help="Process all pages at once or select a specific page"
                )

            with col_b:
                if process_mode == "🚀 Process All Pages":
                    st.info(f"Will process all {num_pages} pages")
                else:
                    # Page selector
                    page_options = [f"Page {i}" for i in st.session_state.pdf_images.keys()]
                    selected_page = st.selectbox(
                        "Select page",
                        options=page_options
                    )
                    page_num = int(selected_page.split()[1])
                    page_data = st.session_state.pdf_images[page_num]

                    st.caption(f"Dimensions: {page_data['width']} × {page_data['height']} px")
                    st.image(page_data['image'], use_container_width=True, caption=f"Page {page_num}")
                    st.session_state.current_image = page_data['image']

            # Process button
            if process_mode == "🚀 Process All Pages":
                process_button = st.button(
                    f"🚀 Process All {num_pages} Pages",
                    type="primary",
                    use_container_width=True
                )
            else:
                process_button = st.button(
                    f"🚀 Process Page {page_num}",
                    type="primary",
                    use_container_width=True
                )

        else:
            # Process single image
            st.session_state.file_type = "image"
            image = Image.open(uploaded_file)
            image = resize_image_if_needed(image)

            img_width, img_height = image.size
            img_format = image.format

            st.info(f"""
            **Image Details:**
            - Format: {img_format}
            - Dimensions: {img_width} × {img_height} pixels
            - Mode: {image.mode}
            """)

            st.image(image, use_container_width=True)
            st.session_state.current_image = image

            process_button = st.button(
                "🚀 Process Image",
                type="primary",
                use_container_width=True
            )

    else:
        st.info("👆 Upload an image or PDF to get started!")
        process_button = False

with col2:
    st.header("📝 Output")

    if uploaded_file is not None and process_button:
        if st.session_state.file_type == "pdf" and process_mode == "🚀 Process All Pages":
            # Batch process all pages
            with st.spinner("Initializing batch processing..."):
                results = process_all_pages_concurrent(
                    api_url=st.session_state.api_url,
                    pdf_images=st.session_state.pdf_images,
                    prompt=user_prompt,
                    model_name=st.session_state.model_name,
                    max_tokens=max_tokens,
                    temperature=temperature
                )

            # Display results summary
            st.success("✅ Batch processing completed!")

            successful = sum(1 for r in results if r['success'])
            failed = len(results) - successful
            total_time = sum(r.get('time_elapsed', 0) for r in results if r['success'])

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("Successful", successful, f"of {len(results)} pages")
            with metric_col2:
                st.metric("Failed", failed, "pages")
            with metric_col3:
                st.metric("Total Time", f"{total_time:.1f}s", "seconds")

            st.divider()

            # Show all results
            st.subheader("All Page Results:")

            for result in results:
                with st.expander(f"📄 Page {result['page']} - {'✅' if result['success'] else '❌'}", expanded=False):
                    if result['success']:
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.image(
                                st.session_state.pdf_images[result['page']]['image'],
                                use_container_width=True,
                                caption=f"Page {result['page']}"
                            )
                        with col2:
                            st.caption(f"⏱️ {result['time_elapsed']}s | 📝 {result['tokens_used']} tokens")
                            st.markdown(result['text'])

                            # Add to history
                            st.session_state.messages.append({
                                "image": st.session_state.pdf_images[result['page']]['image'].copy(),
                                "prompt": user_prompt,
                                "response": result['text'],
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "file_type": "pdf",
                                "page_num": result['page']
                            })
                    else:
                        st.error(f"**Error:** {result.get('error', 'Unknown error')}")

        elif st.session_state.current_image is not None:
            # Single image/page processing
            with st.spinner("Processing document..."):
                result = process_single_page(
                    api_url=st.session_state.api_url,
                    page_num=1 if st.session_state.file_type == "pdf" else None,
                    page_data={"image": st.session_state.current_image},
                    prompt=user_prompt,
                    model_name=st.session_state.model_name,
                    max_tokens=max_tokens,
                    temperature=temperature
                )

            if result['success']:
                st.success("✅ Processing completed successfully!")

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                with metric_col1:
                    st.metric("Response Time", f"{result['time_elapsed']}s", "seconds")
                with metric_col2:
                    st.metric("Tokens Used", result['tokens_used'], "tokens")
                with metric_col3:
                    st.metric("Status", "Success", "")

                st.divider()
                st.subheader("Model Response:")
                st.markdown(result['text'])

                st.session_state.messages.append({
                    "image": st.session_state.current_image.copy(),
                    "prompt": user_prompt,
                    "response": result['text'],
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "file_type": st.session_state.file_type
                })
            else:
                st.error("❌ Processing failed!")
                st.error(f"**Error:** {result.get('error', 'Unknown error')}")

    elif len(st.session_state.messages) > 0:
        st.info("📜 Upload a new file to see results here, or check conversation history below.")

# Conversation History
if st.session_state.messages:
    st.divider()
    st.header("📜 Recent History")

    # Show last 5 messages
    recent_messages = list(reversed(st.session_state.messages))[:5]

    for msg in recent_messages:
        file_icon = "📄" if msg.get("file_type") == "pdf" else "🖼️"
        page_info = f" (Page {msg.get('page_num')})" if msg.get("page_num") else ""

        with st.expander(f"{file_icon} {msg['timestamp']}{page_info}", expanded=False):
            col1, col2 = st.columns([1, 1])

            with col1:
                st.image(msg["image"], use_container_width=True)

            with col2:
                st.markdown("**Prompt:**")
                st.text(msg["prompt"])
                st.markdown("**Response:**")
                st.markdown(msg["text"])

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p><strong>Qwen3-VL-2B-Instruct-FP8 Test Console</strong></p>
    <p>Powered by vLLM | Batch Processing: Up to 8 concurrent pages</p>
    <p style="font-size: 0.9em;">
        Supports: Images (PNG, JPG, WEBP, BMP, GIF) and PDF documents (auto-batched)
    </p>
</div>
""", unsafe_allow_html=True)
