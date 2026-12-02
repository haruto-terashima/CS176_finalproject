# 🍽️ MenuLens

### AI-Powered Digital Menu Generation

**See beyond the menu.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-0062B0)
![Gemini](https://img.shields.io/badge/Gemini-4285F4)

**CS 176 Final Project — Computer Vision Application**

## Overview

MenuLens is an AI-powered web application that transforms physical restaurant menus into interactive digital menus using computer vision and generative AI.

International students and travelers often encounter unfamiliar dishes without sufficient information about their ingredients or appearance. MenuLens addresses this problem by extracting dish names and prices from menu images and enriching them with food descriptions, typical ingredients, potential allergens, and reference photographs.

### Target Users

- International students
- Tourists and travelers
- Diet-aware diners

## Features

- Menu image upload and camera capture
- Image preprocessing with adjustable OCR settings
- Automatic text recognition and dish-price extraction
- Manual correction of extracted menu items
- AI-powered food descriptions and ingredient research
- Potential allergen information
- Reference food image retrieval
- Interactive menu cards with search and sorting
- JSON export
- Mock Mode without a Gemini API key

## System Architecture

```mermaid
flowchart TD
    A[Menu Image] --> B[OpenCV Preprocessing]
    B --> C[PaddleOCR]
    C --> D[Rule-Based Menu Parsing]
    D --> E[Manual Review and Correction]
    E --> F[Gemini and Google Search]
    F --> G[Wikimedia Commons Image Retrieval]
    G --> H[Interactive Digital Menu]
```

PaddleOCR handles text detection and recognition, while spatial row grouping and regular expressions extract dish names and prices. Gemini enriches the extracted information after manual review.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Web interface |
| OpenCV | Image preprocessing |
| PaddleOCR / PaddlePaddle | Text detection and recognition |
| Gemini API | AI-powered food research |
| Google Search | Research grounding |
| Wikimedia Commons API | Reference image retrieval |
| NumPy / Pandas / Pillow | Image and data processing |
| Conda | Environment management |

## Computer Vision Model

MenuLens uses pretrained PaddleOCR models for English text detection and recognition.

The OCR pipeline detects text regions, recognizes their contents, and returns text, confidence scores, and polygon coordinates.

### Model Configuration

- Language: English
- Inference device: CPU
- Default confidence threshold: 0.5
- Document orientation classification: Disabled
- Document unwarping: Disabled
- Textline orientation classification: Disabled

The exact detection and recognition model variants depend on the installed PaddleOCR version.

No additional model training or fine-tuning was performed.

### Image Preprocessing

The application supports five preprocessing methods:

- Original image
- Grayscale
- CLAHE contrast enhancement (default)
- Non-local means denoising
- Adaptive thresholding

Detected text regions are grouped into rows using bounding box coordinates. Regular expressions identify prices and associate them with dish names.

## Installation

### Prerequisites

- Anaconda or Miniconda
- Git
- Internet connection
- Gemini API key (optional when using Mock Mode)

### 1. Clone the repository

```bash
git clone https://github.com/haruto-terashima/CS176_finalproject.git
cd CS176_finalproject
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate menulens
```

### 3. Configure environment variables

Create a `.env` file using `.env.example` as a template.

**Windows (Command Prompt / Anaconda Prompt):**

```cmd
copy .env.example .env
```

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux / WSL:**

```bash
cp .env.example .env
```

For full functionality, obtain your own API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and configure `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
MOCK_MODE=false
```

To use the application without a Gemini API key:

```env
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
MOCK_MODE=true
```

Mock Mode supports OCR, menu parsing, manual correction, reference image lookup, and digital menu display without AI-generated food research.

Internet access may still be required for OCR model downloads and Wikimedia Commons image retrieval.

Do not commit your `.env` file or share your API key.

### 4. Run the application

```bash
streamlit run CS176_fp.py
```

Open the local address displayed in the terminal, typically `http://localhost:8501`.

The first execution may require additional time to download pretrained OCR models.

## Usage

### 1. Scan Menu

Upload a menu image or take a photograph. Select a preprocessing method and click **Extract Menu**.

### 2. Review Menu

Review and correct detected dish names and prices. Inspect OCR bounding boxes, confidence scores, and unmatched text if necessary.

### 3. Explore Menu

Generate an interactive digital menu containing food descriptions, typical ingredients, potential allergens, and reference photographs when available.

Users can search, sort, and export menu data in JSON format.

## Dataset and Evaluation

The application was evaluated against manually prepared ground-truth data using real restaurant menu images.

| Dataset | Quantity |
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

CER and WER measure character-level and word-level extraction errors, while F1 measures the balance between precision and recall.

These micro-averaged results evaluate extracted dish names and dish-price pairs rather than raw PaddleOCR output alone. The results are preliminary and require independent reproducibility checks.

Mean OCR confidence displayed in the application is not equivalent to measured recognition accuracy.

## Limitations

- **Extraction accuracy:** Complex layouts, headings, and long descriptions can cause incorrect dish names and price associations.
- **Image retrieval:** Reference food photographs frequently fail to appear. This issue remains unresolved.
- **Processing speed:** CPU-based OCR and external API requests may contribute to slow processing. Runtime has not been formally benchmarked.
- **Language support:** OCR is currently configured for English.
- **Information reliability:** AI-generated descriptions, ingredients, allergens, and sources may be inaccurate.
- **External dependencies:** Full functionality requires a valid Gemini API key and internet access. API quotas and charges may apply.

## Future Improvements

- Improve dish name and description separation.
- Implement more accurate multi-column layout detection and price matching.
- Improve food image retrieval and fallback mechanisms.
- Profile and optimize OCR processing speed.
- Batch and cache external API requests.
- Improve evaluation accuracy and reproducibility.

## Project Structure

```text
MenuLens/
├── CS176_fp.py
├── environment.yml
├── .env.example
├── .gitignore
└── README.md
```

API keys are stored locally in `.env` and must not be committed to GitHub.

## Disclaimer

MenuLens is an educational prototype developed for CS 176.

Ingredient and allergen information is estimated from typical recipes and does not guarantee restaurant-specific accuracy or food safety. Users should always confirm dietary requirements and allergies with restaurant staff.

Reference photographs may differ from the actual dishes served.

Menu images are processed locally, while extracted menu information is sent to Gemini when full functionality is enabled. Dish-related search queries are also sent to Wikimedia Commons.

---


CS 176 Final Project | Computer Vision Application