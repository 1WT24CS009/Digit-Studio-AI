"""
DIGIT STUDIO AI
Handwritten Digit and Alphabet Recognition
MNIST + EMNIST + CNN + AI Image Validation

Developed by: HARINI R
B.E. Computer Science and Engineering
Individual Project | CodeAlpha ML Internship
"""

import streamlit as st
import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from datetime import datetime


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DIGIT_MODEL = ROOT / "models" / "digit_cnn.keras"
ALPHABET_MODEL = ROOT / "models" / "alphabet_cnn.keras"
VALIDATION_MODEL = ROOT / "models" / "validation_cnn.keras"

METRICS_PATH = ROOT / "outputs" / "metrics.json"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

st.set_page_config(
    page_title="Digit Studio AI",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. SESSION STATE
# ==================================================

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "character_type" not in st.session_state:
    st.session_state.character_type = "Digit"

if "history" not in st.session_state:
    st.session_state.history = []

if "recognition_count" not in st.session_state:
    st.session_state.recognition_count = 0

if "validation_count" not in st.session_state:
    st.session_state.validation_count = 0


def navigate(page):
    st.session_state.page = page


# ==================================================
# 3. PURPLE AND CREAM DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #FFF8ED;
    color: #30233D;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #482467 !important;
    font-weight: 800 !important;
}

p, label, .stMarkdown {
    color: #392C43;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #32134F,
        #512477,
        #6B3990
    );
    border-right: 3px solid #C9A8E8;
}

[data-testid="stSidebar"] * {
    color: #FFF8ED !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F3DFFF !important;
    font-weight: 900 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #583078;
    padding: 11px;
    border-radius: 10px;
    margin-bottom: 7px;
    border: 1px solid #A77BC5;
    font-weight: 700;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #8754AD;
}

/* TECHNOLOGY BADGES */

.tech-badge {
    background: linear-gradient(90deg, #F1DFFF, #E3C9F5);
    color: #3B1759 !important;
    padding: 12px;
    margin: 10px 0;
    border-radius: 12px;
    text-align: center;
    font-weight: 900;
    border: 1px solid #C49ADC;
}

/* WELCOME HERO */

.hero {
    background:
        linear-gradient(
            rgba(43, 20, 64, 0.77),
            rgba(43, 20, 64, 0.84)
        ),
        url("https://images.unsplash.com/photo-1455390582262-044cdead277a");

    background-size: cover;
    background-position: center;
    padding: 100px 35px;
    border-radius: 25px;
    text-align: center;
    border: 3px solid #B58ACF;
    margin-bottom: 30px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 55px;
    font-weight: 900 !important;
}

.hero p {
    color: #FFF1DB !important;
    font-size: 20px;
    font-weight: 500;
}

/* DEVELOPER SIGNATURE */

.developer-signature {
    background: linear-gradient(120deg, #32134F, #75469A);
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #C9A8E8;
    margin: 25px 0;
}

.developer-signature .label {
    color: #EAD5FF;
    font-size: 13px;
    letter-spacing: 3px;
    margin-bottom: 8px;
}

.developer-signature h2 {
    color: #FFFFFF !important;
    font-size: 32px;
    margin: 5px;
}

.developer-signature .degree {
    color: #FFF0D8;
    font-size: 15px;
    margin: 5px;
}

.developer-signature .credit {
    color: #EAD5FF;
    font-size: 13px;
    margin-top: 10px;
}

/* CARDS */

.card {
    background: linear-gradient(145deg, #FFFDF8, #F2E2FC);
    border: 2px solid #C7A3DF;
    padding: 25px;
    border-radius: 18px;
    min-height: 175px;
    margin-bottom: 15px;
    box-shadow: 0 5px 15px rgba(65, 30, 90, 0.08);
}

.card h3 {
    color: #582879 !important;
}

.card p {
    color: #493A51 !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(90deg, #6B35A0, #8A52B5);
    color: #FFFFFF !important;
    border: 1px solid #5A287E;
    border-radius: 12px;
    font-weight: 800;
    min-height: 46px;
}

.stButton > button:hover {
    background: #482467;
    color: white !important;
    border: 2px solid #CBA7E8;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #F0E1F8;
    border: 2px solid #C49ADC;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetric"] label {
    color: #593276 !important;
}

div[data-testid="stMetricValue"] {
    color: #3B1759 !important;
    font-weight: 900;
}

/* PREDICTION */

.prediction-box {
    background: #FFF0D8;
    border: 3px solid #A879C4;
    border-radius: 22px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.prediction-box h1 {
    color: #481C68 !important;
    font-size: 105px;
    font-weight: 900 !important;
    margin: 5px;
}

.prediction-box p {
    color: #593276 !important;
    font-size: 20px;
    font-weight: bold;
}

/* STATUS CARD */

.status-card {
    background: #F2E4FA;
    border: 2px solid #B58ACF;
    padding: 18px;
    border-radius: 15px;
    margin: 12px 0;
    color: #482467;
}

/* FOOTER */

.footer {
    background: linear-gradient(90deg, #32134F, #704296);
    color: #FFF8ED;
    text-align: center;
    padding: 22px;
    border-radius: 15px;
    margin-top: 35px;
    border: 1px solid #C9A8E8;
}

.footer p {
    color: #FFF8ED !important;
    line-height: 1.8;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #F4E8FA;
    border: 2px dashed #A879C4;
    border-radius: 15px;
    padding: 12px;
}

hr {
    border-color: #D5BCE6;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_models():

    digit_model = tf.keras.models.load_model(
        DIGIT_MODEL
    )

    alphabet_model = tf.keras.models.load_model(
        ALPHABET_MODEL
    )

    validation_model = tf.keras.models.load_model(
        VALIDATION_MODEL
    )

    return digit_model, alphabet_model, validation_model


required_models = [
    DIGIT_MODEL,
    ALPHABET_MODEL,
    VALIDATION_MODEL
]

missing_models = [
    str(path.name)
    for path in required_models
    if not path.exists()
]

if missing_models:

    st.error(
        "The following trained models are missing: "
        + ", ".join(missing_models)
    )

    st.stop()


try:

    digit_model, alphabet_model, validation_model = load_models()

except Exception as error:

    st.error(f"Unable to load trained models: {error}")
    st.stop()


# ==================================================
# 5. IMAGE QUALITY ASSESSMENT
# ==================================================

def check_image_quality(image):

    image = ImageOps.grayscale(image)

    width, height = image.size

    if width < 20 or height < 20:
        return False, "Image resolution is too small."

    image = ImageOps.autocontrast(image)

    arr = np.array(image)

    if arr.std() < 8:
        return False, "This image appears blank. Please provide handwriting."

    # Count dark pixels to estimate visible content.
    dark_pixels = np.sum(arr < 150)

    foreground_ratio = dark_pixels / arr.size

    if foreground_ratio < 0.002:
        return False, "No clear handwritten character was detected."

    if foreground_ratio > 0.85:
        return False, "The image is too dark or crowded. Please upload a clearer image."

    return True, "Image quality check passed."


# ==================================================
# 6. VALIDATION MODEL PREPROCESSING
# ==================================================

def prepare_validation_image(image):

    image = image.convert("L")
    image = ImageOps.autocontrast(image)

    arr = np.array(image)

    # Convert white-background, black-ink images
    # into black-background, white-ink format.
    if np.mean(arr) > 127:
        arr = 255 - arr

    image = Image.fromarray(arr)
    image = image.resize((32, 32))

    arr = np.array(image).astype("float32")
    arr = np.expand_dims(arr, axis=-1)
    arr = np.expand_dims(arr, axis=0)

    return arr


# ==================================================
# 7. HANDWRITING VALIDATION
# ==================================================

def validate_handwriting(image):

    quality_ok, quality_message = check_image_quality(image)

    if not quality_ok:
        return False, quality_message, 0.0

    validation_data = prepare_validation_image(image)

    probability = float(
        validation_model.predict(
            validation_data,
            verbose=0
        )[0][0]
    )

    handwriting_score = probability * 100

    # Initial experimental decision threshold.
    if probability < 0.50:

        return (
            False,
            "This image doesn't appear to contain a handwritten character. Please upload a valid handwritten digit or alphabet.",
            handwriting_score
        )

    return (
        True,
        "Handwritten character detected.",
        handwriting_score
    )


# ==================================================
# 8. CHARACTER PREPROCESSING
# ==================================================

def preprocess(image):

    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)

    arr = np.array(image)

    if arr.mean() > 127:
        arr = 255 - arr

    coords = np.argwhere(arr > 30)

    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = arr[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    character = Image.fromarray(cropped)

    character.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    final = Image.new(
        "L",
        (28, 28),
        0
    )

    x = (28 - character.width) // 2
    y = (28 - character.height) // 2

    final.paste(character, (x, y))

    result = np.array(final).astype("float32") / 255.0

    return result.reshape(1, 28, 28, 1)


# ==================================================
# 9. RECOGNITION HISTORY
# ==================================================

def save_history(prediction, character_type, confidence):

    record = {
        "character": prediction,
        "type": character_type,
        "confidence": round(confidence, 2),
        "time": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")
    }

    st.session_state.history.insert(0, record)

    st.session_state.recognition_count += 1


# ==================================================
# 10. RECOGNITION FUNCTION
# ==================================================

def recognize(image, character_type):

    # Step 1: Validate image quality and content.

    with st.spinner("AI is checking your image..."):

        is_valid, message, score = validate_handwriting(image)

    st.session_state.validation_count += 1

    if not is_valid:

        st.error(message)

        st.caption(
            f"Experimental handwriting validation score: {score:.2f}%"
        )

        return

    st.success(message)

    st.caption(
        f"Handwriting validation score: {score:.2f}%"
    )

    # Step 2: Prepare character for recognition.

    data = preprocess(image)

    if data is None:

        st.warning("Unable to extract a character. Please try again.")
        return

    # Step 3: Select recognition model.

    if character_type == "Digit":

        model = digit_model
        labels = [str(i) for i in range(10)]

    else:

        model = alphabet_model
        labels = list(LETTERS)

    # Step 4: Predict.

    with st.spinner("Recognizing your character..."):

        probabilities = model.predict(
            data,
            verbose=0
        )[0]

    index = int(np.argmax(probabilities))

    prediction = labels[index]

    confidence = float(probabilities[index]) * 100

    # Step 5: Save history.

    save_history(
        prediction,
        character_type,
        confidence
    )

    # Step 6: Display result.

    st.success("Recognition completed successfully!")

    st.markdown(f"""
    <div class="prediction-box">
        <p>YOUR PREDICTED CHARACTER</p>
        <h1>{prediction}</h1>
        <p>Confidence: {confidence:.2f}%</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Prediction Analysis")

    top_indices = np.argsort(probabilities)[::-1][:5]

    chart_data = {
        labels[i]: float(probabilities[i] * 100)
        for i in top_indices
    }

    st.bar_chart(chart_data)

    st.caption(
        "Confidence is the model's predicted probability, "
        "not a guarantee of correctness."
    )

    # AI explanation

    st.subheader("🧠 AI Prediction Explanation")

    st.info(
        f"The {character_type.lower()} recognition CNN "
        f"identified your input as '{prediction}'. "
        f"It assigned this prediction a probability of "
        f"{confidence:.2f}% based on the patterns it learned "
        f"during training."
    )


# ==================================================
# 11. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("""
    <h1 style="text-align:center;">
        ✍️ DIGIT STUDIO AI
    </h1>

    <p style="text-align:center;">
        Intelligent Character Recognition
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    pages = [
        "Welcome",
        "Dashboard",
        "Recognize",
        "About Project",
        "Thank You"
    ]

    selected = st.radio(
        "✨ NAVIGATION",
        pages,
        index=pages.index(st.session_state.page)
    )

    st.session_state.page = selected

    st.divider()

    st.markdown("### ⚡ TECHNOLOGY STACK")

    st.markdown("""
    <div class="tech-badge">🐍 PYTHON</div>
    <div class="tech-badge">🧠 TENSORFLOW</div>
    <div class="tech-badge">🔗 CNN DEEP LEARNING</div>
    <div class="tech-badge">🎨 STREAMLIT</div>
    <div class="tech-badge">📊 MNIST + EMNIST</div>
    <div class="tech-badge">🛡️ AI IMAGE VALIDATION</div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("INDIVIDUAL PROJECT")
    st.caption("CodeAlpha ML Internship")
    st.caption("Developed by HARINI R")


# ==================================================
# 12. WELCOME PAGE
# ==================================================

if st.session_state.page == "Welcome":

    st.markdown("""
    <div class="hero">

        <h1>✍️ DIGIT STUDIO AI</h1>

        <p>Handwritten Digit & Alphabet Recognition</p>

        <p>
        Transform handwritten characters into digital
        predictions using Artificial Intelligence.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.title("Welcome to Digit Studio AI")

    st.write("""
    Digit Studio AI is an intelligent handwritten
    character recognition application developed using
    Convolutional Neural Networks.

    Draw a digit or alphabet, upload a handwritten image,
    and let artificial intelligence recognize your character.
    """)

    st.markdown("""
    <div class="developer-signature">

        <p class="label">
            DESIGNED & DEVELOPED BY
        </p>

        <h2>HARINI R</h2>

        <p class="degree">
            B.E. Computer Science and Engineering
        </p>

        <p class="credit">
            INDIVIDUAL PROJECT | CODEALPHA
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>🔢 Digit Recognition</h3>
            <p>Recognize handwritten numbers from 0 to 9.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <h3>🔤 Alphabet Recognition</h3>
            <p>Recognize uppercase English alphabets A to Z.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
            <h3>🛡️ Smart Validation</h3>
            <p>Screen images before sending them to the recognition models.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    if st.button("🚀 GET STARTED", width="stretch"):

        navigate("Dashboard")
        st.rerun()


# ==================================================
# 13. DASHBOARD
# ==================================================

elif st.session_state.page == "Dashboard":

    st.title("🏠 Application Dashboard")

    st.write(
        "Welcome to your Handwritten Character Recognition Studio."
    )

    st.divider()

    # Activity metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recognitions Completed",
        st.session_state.recognition_count
    )

    col2.metric(
        "Images Checked",
        st.session_state.validation_count
    )

    col3.metric(
        "Available Models",
        "3"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="card">
            <h3>🔢 DIGIT RECOGNITION</h3>
            <p>Identify handwritten numbers from 0 to 9.</p>
            <p><b>Dataset:</b> MNIST</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Digit Recognition", width="stretch"):

            st.session_state.character_type = "Digit"
            navigate("Recognize")
            st.rerun()

    with right:

        st.markdown("""
        <div class="card">
            <h3>🔤 ALPHABET RECOGNITION</h3>
            <p>Identify handwritten uppercase letters from A to Z.</p>
            <p><b>Dataset:</b> EMNIST Letters</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Alphabet Recognition", width="stretch"):

            st.session_state.character_type = "Alphabet"
            navigate("Recognize")
            st.rerun()

    st.divider()

    st.subheader("⚙️ How It Works")

    st.markdown("""
    **01. Select Recognition Mode**

    Choose digit or alphabet recognition.

    **02. Provide Handwriting**

    Draw a character or upload an image.

    **03. Image Quality Assessment**

    The system checks whether the image is blank or unclear.

    **04. AI Image Validation**

    The experimental validation CNN screens the image.

    **05. Image Processing**

    The image is converted into a 28 × 28 format.

    **06. CNN Prediction**

    The selected recognition model analyzes the character.

    **07. View Results**

    The predicted character, confidence and top-five predictions are displayed.
    """)

    st.divider()

    st.subheader("📜 Recent Recognition History")

    if st.session_state.history:

        for item in st.session_state.history[:5]:

            st.markdown(
                f"""
                <div class="status-card">
                    <b>Character:</b> {item['character']}
                    &nbsp; | &nbsp;
                    <b>Type:</b> {item['type']}
                    &nbsp; | &nbsp;
                    <b>Confidence:</b> {item['confidence']}%
                    <br>
                    <small>{item['time']}</small>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.info("Your recognition history will appear here.")

    if st.button("📚 Explore Project Details"):
        navigate("About Project")
        st.rerun()


# ==================================================
# 14. RECOGNITION PAGE
# ==================================================

elif st.session_state.page == "Recognize":

    st.title("✍️ Handwriting Recognition")

    character_type = st.selectbox(
        "Choose Recognition Mode",
        ["Digit", "Alphabet"],
        index=(
            0 if st.session_state.character_type == "Digit"
            else 1
        )
    )

    st.session_state.character_type = character_type

    if character_type == "Digit":

        st.info("Draw one handwritten digit between 0 and 9.")

    else:

        st.info("Draw one uppercase alphabet between A and Z.")

    st.divider()

    draw_col, upload_col = st.columns(2)

    # DRAWING

    with draw_col:

        st.subheader("🎨 Draw Your Character")

        st.write("Use your mouse to draw on the white canvas.")

        canvas = st_canvas(
            fill_color="rgba(255,255,255,0)",
            stroke_width=18,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=320,
            drawing_mode="freedraw",
            key="recognition_canvas",
            update_streamlit=True,
            return_image_data=True,
        )

        if st.button("🚀 RECOGNIZE DRAWING", width="stretch"):

            if canvas.image_data is None:

                st.warning("Please draw a character first.")

            else:

                image = Image.fromarray(
                    canvas.image_data.astype("uint8")
                ).convert("RGB")

                recognize(image, character_type)

    # UPLOAD

    with upload_col:

        st.subheader("📤 Upload Handwritten Image")

        uploaded = st.file_uploader(
            "Choose an image",
            type=["png", "jpg", "jpeg"],
            key="image_upload"
        )

        if uploaded:

            try:

                image = Image.open(uploaded).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded Image",
                    width="stretch"
                )

                if st.button(
                    "🔍 RECOGNIZE IMAGE",
                    width="stretch"
                ):

                    recognize(image, character_type)

            except Exception:

                st.error("Unable to read this image. Please upload another image.")

    st.divider()

    if st.button("⬅ BACK TO DASHBOARD"):

        navigate("Dashboard")
        st.rerun()


# ==================================================
# 15. ABOUT PROJECT
# ==================================================

elif st.session_state.page == "About Project":

    st.title("📚 About Our Project")

    st.markdown("""
    ## Handwritten Digit and Alphabet Recognition

    Digit Studio AI uses image processing and deep learning
    to recognize handwritten digits and uppercase alphabets.

    ### Technologies Used

    - Python
    - TensorFlow and Keras
    - Convolutional Neural Networks
    - MNIST Dataset
    - EMNIST Letters Dataset
    - NumPy
    - Pillow
    - Streamlit

    ### AI Image Validation

    A separate experimental CNN screens images before
    recognition. Basic image-quality checks also help
    identify blank or unclear inputs.

    ### CNN Architecture

    The Convolutional Neural Network uses convolutional
    layers, pooling layers, dense layers, dropout and
    a softmax output layer for character recognition.

    ### Dataset Information

    **MNIST:** Used for handwritten digit recognition.

    **EMNIST Letters:** Used for uppercase alphabet recognition.

    **Validation training data:** Includes handwriting,
    CIFAR-10 photographs and generated printed-text samples.
    """)

    st.divider()

    st.subheader("📊 Model Performance")

    if METRICS_PATH.exists():

        with open(METRICS_PATH, "r") as file:

            metrics = json.load(file)

        c1, c2 = st.columns(2)

        c1.metric(
            "Digit Test Accuracy",
            f"{metrics['digit_accuracy'] * 100:.2f}%"
        )

        c2.metric(
            "Alphabet Test Accuracy",
            f"{metrics['alphabet_accuracy'] * 100:.2f}%"
        )

    else:

        st.info("Training metrics are not available.")

    st.divider()

    st.subheader("📈 Training Performance Graphs")

    graphs = [
        ("digit_accuracy.png", "Digit Accuracy"),
        ("digit_loss.png", "Digit Loss"),
        ("alphabet_accuracy.png", "Alphabet Accuracy"),
        ("alphabet_loss.png", "Alphabet Loss"),
        ("digit_confusion_matrix.png", "Digit Confusion Matrix"),
        ("alphabet_confusion_matrix.png", "Alphabet Confusion Matrix")
    ]

    for filename, title in graphs:

        path = ROOT / "outputs" / filename

        if path.exists():

            st.write("### " + title)

            st.image(
                str(path),
                width="stretch"
            )

    st.divider()

    st.subheader("👩‍💻 Project Information")

    st.markdown("""
    <div class="developer-signature">

        <p class="label">PROJECT DEVELOPER</p>

        <h2>HARINI R</h2>

        <p class="degree">
            B.E. Computer Science and Engineering
        </p>

        <p class="credit">
            Individual Project | CodeAlpha ML Internship
        </p>

    </div>
    """, unsafe_allow_html=True)

    if st.button("⬅ BACK TO DASHBOARD"):

        navigate("Dashboard")
        st.rerun()


# ==================================================
# 16. THANK YOU PAGE
# ==================================================

elif st.session_state.page == "Thank You":

    st.markdown("""
    <div class="hero">

        <h1>💜 THANK YOU!</h1>

        <p>Thank you for exploring Digit Studio AI.</p>

        <p>
        Artificial Intelligence makes handwriting
        recognition smarter and easier.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.title("Thank You for Visiting!")

    st.write("""
    This application demonstrates how deep learning
    and image processing can be used to recognize
    handwritten digits and alphabets.

    Developed as an individual machine learning project.
    """)

    st.success("Thank you for using Digit Studio AI!")

    if st.button("🏠 RETURN TO WELCOME PAGE", width="stretch"):

        navigate("Welcome")
        st.rerun()


# ==================================================
# 17. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    <p>
        ✍️ DIGIT STUDIO AI
        <br>
        Handwritten Digit and Alphabet Recognition
        <br>
        Developed by HARINI R
        <br>
        B.E. Computer Science and Engineering
        <br>
        Individual Project | CodeAlpha ML Internship
    </p>
</div>
""", unsafe_allow_html=True)