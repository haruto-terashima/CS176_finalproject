# MenuLens

### AI-Powered Digital Menu Generation

**See beyond the menu.**

CS 176 Final Project — Computer Vision Application

## 1. Project Overview

MenuLens is an AI-powered web application that transforms physical restaurant menus into interactive digital menus using computer vision and generative AI.

It helps users understand unfamiliar dishes by extracting dish names and prices from menu images and providing food descriptions, typical ingredients, potential allergens, and reference photographs.

### Target Users

- International students
- Tourists and travelers
- Diet-aware diners

## 2. Key Features

- Menu image upload and camera capture
- Image preprocessing and automatic text recognition
- Dish name and price extraction
- Manual review and correction
- AI-powered food information and research sources
- Reference food image retrieval
- Interactive menu with search and sorting
- JSON export
- Mock Mode without a Gemini API key

## 3. System Architecture

```mermaid
flowchart TD
    A[Menu Image] --> B[OpenCV Image Preprocessing]
    B --> C[PaddleOCR Text Recognition]
    C --> D[Rule-Based Menu Parsing]
    D --> E[Manual Review and Correction]
    E --> F[Gemini + Google Search + Wikimedia Commons]
    F --> G[Interactive Digital Menu]
```

PaddleOCR recognizes menu text, while spatial row grouping and regular expressions extract dish names and prices. Gemini enriches the information after manual review.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10 | Application development |
| Streamlit | Web interface |
| OpenCV | Image preprocessing |
| PaddleOCR / PaddlePaddle | Text detection and recognition |
| Gemini API / Google Search | Food information research |
| Wikimedia Commons API | Reference image retrieval |
| NumPy / Pandas / Pillow | Image and data processing |
| Conda | Environment management |

## 5. Model Details

### Computer Vision

MenuLens uses pretrained PP-OCRv6 models through PaddleOCR. The OCR architecture consists of two stages: text detection to locate text regions and text recognition to identify their contents.

| Configuration | Value |
|---|---|
| PaddleOCR | 3.7.0 |
| PaddlePaddle | 3.3.1 |
| Text Detection Model | PP-OCRv6_medium_det |
| Text Recognition Model | PP-OCRv6_medium_rec |
| Language | English |
| Inference Device | CPU |
| Application Confidence Threshold | 0.5 |
| Training | Pretrained, no fine-tuning |

Document orientation classification, document unwarping, and textline orientation classification are disabled.

### Image Preprocessing

OpenCV supports five preprocessing methods:

- Original image
- Grayscale
- CLAHE contrast enhancement (default)
- Non-local means denoising
- Adaptive thresholding

### Menu Parsing

Detected text regions are grouped by spatial coordinates, and regular expressions associate dish names with prices.

### Generative AI

MenuLens uses `gemini-2.5-flash` with Google Search grounding to generate food descriptions, typical ingredients, potential allergens, and research sources.

Gemini is used for information enrichment rather than initial OCR or menu extraction.

## 6. Installation

### Prerequisites

- Anaconda or Miniconda
- Git
- Internet connection
- Gemini API key (optional)

The application was developed on WSL (Linux). Compatibility with native Windows and macOS environments has not been verified.

### Step 1: Clone the Repository

```bash
git clone https://github.com/haruto-terashima/CS176_finalproject.git
cd CS176_finalproject
```

### Step 2: Create the Conda Environment

```bash
conda env create -f environment.yml
conda activate menulens
```

### Step 3: Configure Environment Variables

Create a `.env` file from `.env.example`.

**Linux / macOS / WSL:**

```bash
cp .env.example .env
```

**Windows (Command Prompt / Anaconda Prompt):**

```cmd
copy .env.example .env
```

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

For full functionality, obtain your own API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and configure `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
MOCK_MODE=false
```

To run without a Gemini API key:

```env
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
MOCK_MODE=true
```

Mock Mode supports OCR, menu parsing, manual correction, image lookup, and digital menu display without AI-generated food research. Internet access may still be required.

Never commit your `.env` file or share your API key.

### Step 4: Run the Application

```bash
streamlit run CS176_fp.py
```

Open the local address displayed in the terminal, typically `http://localhost:8501`.

The first execution may require downloading pretrained OCR models.

## 7. Usage Guide

1. **Scan:** Upload a menu image or take a photograph. Select a preprocessing method and extract menu items.
2. **Review:** Check and correct extracted dish names and prices.
3. **Explore:** Generate a digital menu containing food descriptions, ingredients, potential allergens, and reference photographs when available.

Users can also search, sort, and export menu information in JSON format.

## 8. Dataset and Evaluation

The application was evaluated using real restaurant menu images and manually prepared ground-truth data.

| Dataset Component | Quantity |
|---|---:|
| Menu images | 11 |
| Unique menu items | 236 |
| Ground-truth dish-price pairs | 292 |

The dataset includes single-column and multi-column layouts, different fonts, and long dish descriptions.

### Preliminary Results

| Evaluation Metric | Result |
|---|---:|
| Character Error Rate (CER) ↓ | 66.73% |
| Word Error Rate (WER) ↓ | 74.12% |
| Dish Name F1 Score ↑ | 59.05% |
| Dish-Price Pair F1 Score ↑ | 50.95% |

CER and WER measure character-level and word-level errors. F1 measures the balance between precision and recall.

These preliminary micro-averaged results reflect the combined OCR and rule-based extraction pipeline rather than raw PaddleOCR performance alone. Independent reproducibility checks are still required.

OCR confidence scores should not be interpreted as measured recognition accuracy.

## 9. Limitations

- **Extraction accuracy:** Complex layouts and descriptions can cause incorrect dish names and price associations.
- **Image retrieval:** Reference food photographs frequently fail to appear. This issue remains unresolved.
- **Processing speed:** CPU-based OCR and external API requests may contribute to slow processing. Runtime has not been formally benchmarked.
- **Language support:** OCR is currently configured for English.
- **Information reliability:** AI-generated food information may be inaccurate.
- **External dependencies:** Full functionality depends on internet connectivity and external API availability.

## 10. Future Improvements

- Improve dish name extraction and price matching.
- Improve multi-column layout detection.
- Improve food image retrieval and fallback mechanisms.
- Profile and optimize processing speed.
- Improve API request batching and caching.
- Conduct more comprehensive and reproducible evaluations.

## 11. Project Structure

```text
CS176_finalproject/
├── CS176_fp.py
├── environment.yml
├── .env.example
├── .gitignore
└── README.md
```

## 12. Disclaimer

MenuLens is an educational prototype developed for CS 176.

Ingredient and allergen information is estimated and does not guarantee restaurant-specific accuracy or food safety. Users should confirm dietary requirements and allergies directly with restaurant staff.

Reference photographs may differ from the actual dishes served.

Menu images are processed locally, while reviewed menu information and dish-related search queries may be sent to external services.

---

**MenuLens — See beyond the menu.**

CS 176 Final Project | Computer Vision Application