# ✨ Digit Studio AI
### Handwritten Digit and Alphabet Recognition Using Deep Learning

**Developed by:** HARINI R  
**Degree:** B.E. Computer Science and Engineering  
**Project Type:** Individual Project  
**Internship:** CodeAlpha Machine Learning Internship

---

## 📌 About the Project

Digit Studio AI is an interactive handwritten character recognition application developed using Convolutional Neural Networks (CNN).

The application recognizes handwritten digits (0–9) and uppercase English alphabets (A–Z) using the MNIST and EMNIST datasets.

Users can draw characters directly on the application or upload handwritten images. The system processes the input and displays the predicted character along with confidence scores.

## 🚀 Key Features

- **Digit Recognition:** Recognizes handwritten digits from 0 to 9.
- **Alphabet Recognition:** Recognizes uppercase English letters from A to Z.
- **Interactive Drawing Canvas:** Allows users to draw characters directly.
- **Image Upload:** Supports uploading handwritten character images.
- **Top-5 Predictions:** Displays the five most likely predictions.
- **Confidence Score:** Shows the model's prediction confidence.
- **Image Validation:** Checks whether an uploaded image appears to contain handwriting.
- **Image Quality Assessment:** Performs basic input quality checks.
- **Recognition History:** Keeps track of previous recognition results during the session.
- **Performance Dashboard:** Displays project performance information.
- **Interactive AI Explanation:** Provides an explanation of recognition predictions.

## 🧠 Deep Learning Models

The project uses Convolutional Neural Networks (CNNs).

- MNIST dataset for handwritten digit recognition.
- EMNIST Letters dataset for handwritten alphabet recognition.
- A separate validation model for handwriting input screening.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| Streamlit | Interactive web application |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Matplotlib | Graph visualization |
| MNIST | Handwritten digit dataset |
| EMNIST | Handwritten alphabet dataset |

## 📂 Project Structure

Digit-Studio-AI/
│
├── app.py
├── train.py
├── validation_train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── digit_cnn.keras
│   ├── alphabet_cnn.keras
│   └── validation_cnn.keras
│
└── outputs/
├── accuracy_plot.png
├── alphabet_accuracy.png
├── alphabet_confusion_matrix.png
├── alphabet_loss.png
├── digit_accuracy.png
├── digit_confusion_matrix.png
├── digit_loss.png
├── loss_plot.png
└── metrics.json

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/1WT24CS009/Digit-Studio-AI.git
```

### 2. Open the project folder

```bash
cd Digit-Studio-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Model Performance

The project includes training performance graphs, accuracy and loss visualizations, and confusion matrices in the `outputs` folder.

## 👩‍💻 Developer

**HARINI R**  
B.E. Computer Science and Engineering

**Individual Project | CodeAlpha Machine Learning Internship**

---

*Digit Studio AI — Turning Handwritten Characters into Intelligent Predictions.*