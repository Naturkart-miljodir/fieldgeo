# Large Vision Models (LVMs) Overview for Remote Sensing & FiftyOne Integration

*Last updated: January 2025*

## Table of Contents

1. [Introduction](#introduction)
2. [Model Capabilities Overview](#model-capabilities-overview)
3. [Visual Question Answering for Data Quality](#visual-question-answering-for-data-quality)
4. [Commercial VLMs (API-based)](#commercial-vlms-api-based)
5. [Open-Source Vision-Language Models](#open-source-vision-language-models)
6. [Remote Sensing Foundation Models](#remote-sensing-foundation-models)
7. [Segment Anything Model (SAM) for Remote Sensing](#segment-anything-model-sam-for-remote-sensing)
8. [FiftyOne Integration](#fiftyone-integration)
9. [Recommendations for Remote Sensing](#recommendations-for-remote-sensing)
10. [Quick Reference Table](#quick-reference-table)

---

## Introduction

Large Vision Models (LVMs) and Vision-Language Models (VLMs) have seen rapid development in 2024-2025. This document provides an overview of available models, their suitability for remote sensing applications, access methods, and integration possibilities with FiftyOne.

**Key terminology:**
- **LVM (Large Vision Model)**: Models focused on visual understanding tasks
- **VLM (Vision-Language Model)**: Multimodal models combining vision and language capabilities
- **VQA (Visual Question Answering)**: Ability to answer natural language questions about images
- **Foundation Model**: Large pre-trained models that can be fine-tuned for specific tasks

---

## Model Capabilities Overview

Different models excel at different tasks. Here's what each capability means:

| Capability | Description | Example Use Case |
|------------|-------------|------------------|
| **VQA / Visual Context** | Answer questions about image content | "Is this image cloudy?", "What land cover types are visible?" |
| **Classification** | Assign labels to entire images | Scene classification, land use categorization |
| **Detection** | Locate and identify objects with bounding boxes | Building detection, vehicle counting |
| **Segmentation** | Pixel-level classification | Land cover mapping, field boundary delineation |
| **Grounding** | Point to specific regions mentioned in text | "Show me the water bodies" → coordinates |
| **OCR** | Extract text from images | Reading labels, signs, document processing |
| **Embeddings** | Generate vector representations for similarity search | Find similar images, cluster datasets |

**Model Type vs Capabilities:**

| Model Type | VQA | Classification | Detection | Segmentation | Grounding |
|------------|-----|----------------|-----------|--------------|-----------|
| Commercial VLMs (GPT-4o, Claude, Gemini) | ✅ Excellent | ✅ Via prompting | ⚠️ Limited | ❌ | ⚠️ Some |
| Open-source VLMs (Qwen, InternVL) | ✅ Good | ✅ Via prompting | ✅ Some models | ❌ | ✅ Many |
| RS Foundation Models (Prithvi) | ❌ | ✅ Fine-tune | ✅ Fine-tune | ✅ Fine-tune | ❌ |
| SAM-based | ❌ | ❌ | ❌ | ✅ Excellent | ✅ Point/box |

---

## Visual Question Answering for Data Quality

**This is where VLMs truly shine for remote sensing workflows.** You can use natural language to interrogate your imagery for quality control, validation, and exploratory analysis.

### Use Cases

#### 1. Cloud and Atmospheric Quality
```python
prompts = [
    "What percentage of this image is covered by clouds?",
    "Is there any haze or atmospheric interference in this image?",
    "Rate the image clarity from 1-10 and explain why.",
    "Are there any cloud shadows visible? If so, where?",
]
```

#### 2. Shadow and Illumination Issues
```python
prompts = [
    "Are there any areas in deep shadow that obscure ground features?",
    "Is this image affected by sun glint on water surfaces?",
    "Estimate the sun angle based on shadow directions.",
    "Are shadows from buildings/trees affecting the visibility of the target area?",
]
```

#### 3. Data Quality and Artifacts
```python
prompts = [
    "Are there any striping artifacts or sensor errors visible?",
    "Is there any missing data (black areas, NoData) in this image?",
    "Does this image appear to be correctly georeferenced based on visible features?",
    "Are there any compression artifacts or quality issues?",
]
```

#### 4. Label Validation (with mask overlay)
```python
prompts = [
    "The red overlay shows our 'building' label. Does this look correct?",
    "Are there any obvious buildings NOT captured by the blue mask?",
    "The green polygon is labeled as 'forest'. Is this accurate?",
    "Rate the quality of this segmentation mask from 1-10.",
    "What class would you assign to the area highlighted in yellow?",
]
```

#### 5. Anomaly Detection
```python
prompts = [
    "Is there anything unusual or anomalous in this image?",
    "Does this image look significantly different from typical satellite imagery?",
    "Are there any signs of recent change (construction, deforestation, flooding)?",
]
```

### Using Claude for Visual QA

**Yes, Claude has excellent vision capabilities** and can be used directly for these tasks:

```python
import anthropic
import base64
from pathlib import Path

def ask_claude_about_image(
    image_path: str | Path,
    question: str,
    model: str = "claude-sonnet-4-5-20250929"
) -> str:
    """Ask Claude a question about a remote sensing image."""
    client = anthropic.Anthropic()
    
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()
    
    # Determine media type
    suffix = Path(image_path).suffix.lower()
    media_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    media_type = media_types.get(suffix, "image/png")
    
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": image_data}
                },
                {"type": "text", "text": question}
            ]
        }]
    )
    return response.content[0].text


# Example usage for data quality checks
image = "sentinel2_tile.png"

# Cloud check
cloud_response = ask_claude_about_image(
    image,
    "Analyze this satellite image for cloud coverage. "
    "Provide: 1) Estimated cloud percentage, 2) Cloud types if identifiable, "
    "3) Whether the image is usable for land cover analysis."
)

# Shadow check
shadow_response = ask_claude_about_image(
    image,
    "Examine this image for shadow issues. Are there significant shadows "
    "from clouds, terrain, or tall objects that would affect analysis?"
)

# General quality
quality_response = ask_claude_about_image(
    image,
    "Rate this satellite image quality from 1-10 for use in a machine learning "
    "dataset. Consider: clarity, atmospheric conditions, artifacts, and completeness. "
    "Explain your rating."
)
```

### Batch Processing with Claude

```python
import anthropic
import base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict
import json

def batch_quality_check(
    image_paths: List[Path],
    output_json: str = "quality_results.json"
) -> List[Dict]:
    """Run quality checks on multiple images."""
    
    client = anthropic.Anthropic()
    
    quality_prompt = """Analyze this satellite/aerial image and provide a JSON response with:
{
    "cloud_coverage_percent": <0-100>,
    "has_shadows": <true/false>,
    "shadow_severity": <"none"|"minor"|"moderate"|"severe">,
    "image_quality_score": <1-10>,
    "has_artifacts": <true/false>,
    "artifact_description": "<description or null>",
    "usable_for_ml": <true/false>,
    "issues": ["<list of issues>"],
    "notes": "<any additional observations>"
}
Only respond with valid JSON, no other text."""

    results = []
    
    for img_path in image_paths:
        with open(img_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode()
        
        response = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
                    {"type": "text", "text": quality_prompt}
                ]
            }]
        )
        
        try:
            result = json.loads(response.content[0].text)
            result["image_path"] = str(img_path)
            results.append(result)
        except json.JSONDecodeError:
            results.append({"image_path": str(img_path), "error": "Failed to parse response"})
    
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    
    return results
```

### Label Validation Workflow

```python
import anthropic
import base64
from PIL import Image
import numpy as np
from io import BytesIO

def validate_segmentation_label(
    image_path: str,
    mask_path: str,
    class_name: str,
    overlay_color: tuple = (255, 0, 0, 128)  # Semi-transparent red
) -> Dict:
    """Validate a segmentation mask using Claude."""
    
    # Load image and mask
    image = Image.open(image_path).convert("RGBA")
    mask = Image.open(mask_path).convert("L")
    
    # Create colored overlay
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask_array = np.array(mask)
    overlay_array = np.array(overlay)
    overlay_array[mask_array > 0] = overlay_color
    overlay = Image.fromarray(overlay_array)
    
    # Composite
    composite = Image.alpha_composite(image, overlay)
    
    # Convert to bytes
    buffer = BytesIO()
    composite.save(buffer, format="PNG")
    image_data = base64.b64encode(buffer.getvalue()).decode()
    
    # Ask Claude
    client = anthropic.Anthropic()
    
    prompt = f"""This satellite image has a semi-transparent red overlay showing a segmentation mask labeled as '{class_name}'.

Please evaluate:
1. Does the red overlay correctly capture all instances of {class_name}?
2. Are there any false positives (red areas that are NOT {class_name})?
3. Are there any false negatives (visible {class_name} NOT covered by red)?
4. Rate the mask quality from 1-10.
5. Any specific corrections needed?

Respond in JSON format:
{{
    "label_correct": <true/false>,
    "false_positives": "<description or null>",
    "false_negatives": "<description or null>",
    "quality_score": <1-10>,
    "corrections_needed": "<description or null>"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )
    
    return json.loads(response.content[0].text)
```

### Using Other VLMs for Visual QA

#### GPT-4o

```python
from openai import OpenAI
import base64

def ask_gpt4o_about_image(image_path: str, question: str) -> str:
    client = OpenAI()
    
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
            ]
        }],
        max_tokens=1024
    )
    return response.choices[0].message.content
```

#### Gemini

```python
from google import genai
from google.genai import types

def ask_gemini_about_image(image_path: str, question: str) -> str:
    client = genai.Client()
    
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            question,
            types.Part.from_bytes(data=image_bytes, mime_type="image/png")
        ]
    )
    return response.text
```

#### Qwen2.5-VL (Local)

```python
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

class QwenVLQA:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
    
    def ask(self, image_path: str, question: str) -> str:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question}
            ]
        }]
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, return_tensors="pt").to(self.model.device)
        
        output_ids = self.model.generate(**inputs, max_new_tokens=512)
        output_text = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return output_text.split("assistant")[-1].strip()

# Usage
qwen = QwenVLQA()
result = qwen.ask("satellite.png", "Is there cloud coverage in this image? Estimate the percentage.")
```

### Cost Comparison for Visual QA

For processing 1000 satellite images with quality checks:

| Model | Approx. Cost | Speed | Quality |
|-------|--------------|-------|---------|
| Claude Sonnet 4.5 | ~$5-15 | Fast | Excellent |
| GPT-4o | ~$10-30 | Fast | Excellent |
| Gemini 2.5 Flash | ~$1-3 | Very Fast | Good |
| Qwen2.5-VL-7B (local) | GPU cost only | Medium | Very Good |
| Qwen2.5-VL-72B (local) | GPU cost only | Slow | Excellent |

---

## Commercial VLMs (API-based)

### GPT-4V / GPT-4o / GPT-5 (OpenAI)

| Attribute | Details |
|-----------|---------|
| **Provider** | OpenAI |
| **Access** | API (paid), ChatGPT Plus subscription |
| **Pricing** | ~$2-10/M input tokens, $8-20/M output tokens |
| **Context** | Up to 128K tokens |
| **Strengths** | Strong multimodal reasoning, tool integration, reliable format adherence |
| **Remote Sensing** | General image understanding; not specifically trained on RS data |

**Python Usage:**
```python
from openai import OpenAI
import base64

client = OpenAI()
with open("satellite_image.png", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the land cover in this satellite image"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
        ]
    }]
)
```

---

### Claude (Anthropic)

| Attribute | Details |
|-----------|---------|
| **Provider** | Anthropic |
| **Access** | API (paid), Claude.ai subscription |
| **Models** | Claude Opus 4.5, Sonnet 4.5, Haiku 4.5 |
| **Pricing** | Haiku: $0.80/$4 per M tokens; Sonnet: $3/$15; Opus: $15/$75 |
| **Context** | Up to 200K tokens (1M beta) |
| **Strengths** | Long-context memory, document analysis, safety-focused, strong coding |
| **Remote Sensing** | General image understanding; excellent for report generation |

**Python Usage:**
```python
import anthropic
import base64

client = anthropic.Anthropic()
with open("aerial_image.png", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

response = client.messages.create(
    model="claude-sonnet-4-5-20250929",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
            {"type": "text", "text": "Identify land use classes in this aerial image"}
        ]
    }]
)
```

---

### Gemini (Google)

| Attribute | Details |
|-----------|---------|
| **Provider** | Google DeepMind |
| **Access** | API (Google AI Studio, Vertex AI), Gemini App |
| **Models** | Gemini 3 Pro/Flash, 2.5 Pro/Flash |
| **Pricing** | Flash: $0.15-$1.25/M input; Pro: $1.25-$2.50/M input |
| **Context** | Up to 1M tokens |
| **Strengths** | Native multimodal, long video understanding, Google ecosystem integration |
| **Remote Sensing** | Strong on visual reasoning; Google has geospatial AI initiatives |

**Python Usage:**
```python
from google import genai
from google.genai import types

client = genai.Client()
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[
        "Analyze this satellite imagery for urban expansion",
        types.Part.from_image(open("sentinel_image.png", "rb").read())
    ]
)
```

---

## Open-Source Vision-Language Models

### Qwen2.5-VL (Alibaba)

| Attribute | Details |
|-----------|---------|
| **Provider** | Alibaba/Qwen Team |
| **Access** | Free (Hugging Face), local deployment |
| **Sizes** | 3B, 7B, 72B parameters |
| **License** | Apache 2.0 (permissive) |
| **Strengths** | Dynamic resolution, object localization, multilingual OCR, long video (1hr+) |
| **Remote Sensing** | Very good for document/chart understanding; adaptable to RS with fine-tuning |

**Key Features:**
- Native dynamic resolution handling (important for variable RS image sizes)
- Structured data extraction from documents
- 128K context window
- Supports 29 languages

**Python Usage:**
```python
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct",
    torch_dtype="auto",
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "path/to/satellite_image.tif"},
        {"type": "text", "text": "Describe the land cover types visible"}
    ]
}]
```

---

### InternVL 2.5 / 3 (OpenGVLab)

| Attribute | Details |
|-----------|---------|
| **Provider** | Shanghai AI Lab / OpenGVLab |
| **Access** | Free (Hugging Face), local deployment |
| **Sizes** | 1B to 78B parameters |
| **License** | MIT |
| **Strengths** | 6B vision encoder, competitive with GPT-4V, strong on benchmarks |
| **Remote Sensing** | Large vision encoder captures fine details; good for RS adaptation |

**Notable:**
- InternViT-6B vision encoder (largest open-source)
- Achieves 72.2 on MMMU benchmark
- Good chain-of-thought reasoning

```python
from lmdeploy import pipeline, TurbomindEngineConfig
from lmdeploy.vl import load_image

model = 'OpenGVLab/InternVL3-78B'
pipe = pipeline(model, backend_config=TurbomindEngineConfig(session_len=16384, tp=4))
image = load_image('satellite.jpeg')
response = pipe(('Identify features in this remote sensing image.', image))
```

---

### LLaVA-OneVision 1.5

| Attribute | Details |
|-----------|---------|
| **Provider** | LLaVA Team (Microsoft/Wisconsin) |
| **Access** | Free (Hugging Face), local deployment |
| **Sizes** | 0.5B, 7B, 72B parameters |
| **License** | Apache 2.0 |
| **Strengths** | Fully open training data/code, RICE-ViT encoder, strong video understanding |
| **Remote Sensing** | Trainable from scratch; good baseline for RS fine-tuning |

---

### Other Notable Open-Source VLMs

| Model | Size | Strengths | License |
|-------|------|-----------|---------|
| **Pixtral** (Mistral) | 12B, 124B | Interleaved image-text, long context | Apache 2.0 |
| **Phi-4 Multimodal** (Microsoft) | ~14B | Vision + audio + text unified | MIT |
| **DeepSeek-VL2** | 3B-27B | Cost-effective, strong reasoning | MIT |
| **MiniCPM-V 2.6** | ~8B | 1.8M pixel handling, excellent OCR | Apache 2.0 |
| **Moondream 3** | 9B (2B active) | MoE, efficient deployment | Apache 2.0 |
| **Gemma 3** (Google) | 4B-27B | Multimodal, 128K context | Gemma License |

---

## Remote Sensing Foundation Models

### Prithvi-EO-2.0 (IBM/NASA)

| Attribute | Details |
|-----------|---------|
| **Provider** | IBM Research & NASA |
| **Access** | Free (Hugging Face), TerraTorch toolkit |
| **Parameters** | 600M |
| **Training Data** | 4.2M tiles from NASA HLS (Landsat + Sentinel-2) |
| **Resolution** | 30m (HLS), adaptable to higher |
| **License** | Apache 2.0 |

**Key Applications:**
- Flood mapping
- Burn scar detection  
- Multi-temporal crop classification
- Land cover mapping
- Canopy height estimation

**Supported Bands:** Blue, Green, Red, Narrow NIR, SWIR1, SWIR2

```python
# Using TerraTorch
from terratorch.models import PrithviModelFactory

model = PrithviModelFactory.build_model(
    model_name="prithvi_eo_v2_300",
    pretrained=True,
    num_classes=10
)
```

**Hugging Face:** `ibm-nasa-geospatial/Prithvi-EO-2.0-300M`

---

### SatMAE

| Attribute | Details |
|-----------|---------|
| **Provider** | Stanford/Various |
| **Access** | Free (GitHub) |
| **Architecture** | Masked Autoencoder for temporal/multi-spectral satellite data |
| **Training** | Self-supervised on satellite imagery |

---

### SkySense / SkySense++

| Attribute | Details |
|-----------|---------|
| **Provider** | Research community |
| **Access** | Free (GitHub) |
| **Type** | Multi-modal RS foundation model |
| **Status** | SkySense++ accepted by Nature Machine Intelligence (2025) |

---

### DOFA (Dynamic One-For-All)

| Attribute | Details |
|-----------|---------|
| **Provider** | Research community |
| **Access** | Free, integrated in ArcGIS |
| **Strengths** | Handles multiple sensors (Landsat, Sentinel, etc.) |
| **Use** | Backbone for segmentation/classification tasks |

---

### TerraMind

| Attribute | Details |
|-----------|---------|
| **Type** | Multi-modal geospatial foundation model |
| **Modalities** | 9 (optical, SAR, DEM, weather, text annotations, etc.) |
| **Training** | 524M EO tiles |
| **Tasks** | Semantic segmentation, classification, modality inference |

---

### Other RS Foundation Models

| Model | Focus | Access |
|-------|-------|--------|
| **RingMo** | General RS interpretation | Research |
| **GFM (Generalist FM)** | Multi-task RS | Research |
| **EarthGPT** | Multi-sensor comprehension MLLM | Research |
| **SkySenseGPT** | RS vision-language understanding | Research |
| **DiffusionSat** | Generative model for satellite imagery | Research |

---

## Segment Anything Model (SAM) for Remote Sensing

### segment-geospatial (SamGeo)

| Attribute | Details |
|-----------|---------|
| **Package** | `segment-geospatial` |
| **Provider** | Qiusheng Wu / opengeos |
| **Access** | Free (PyPI), QGIS plugin |
| **Models** | SAM, SAM2, SAM3, HQ-SAM, FastSAM |

**Installation:**
```bash
# Basic installation
pip install segment-geospatial

# With all models
pip install segment-geospatial[all]

# Specific models
pip install segment-geospatial[samgeo2]  # SAM 2
pip install segment-geospatial[samgeo3]  # SAM 3
pip install segment-geospatial[text]     # Text prompts (Grounding DINO)
```

**Usage:**
```python
from samgeo import SamGeo

sam = SamGeo(
    model_type="vit_h",
    checkpoint="sam_vit_h_4b8939.pth",
    device="cuda"
)

# Automatic mask generation
sam.generate("satellite_image.tif", output="masks.tif")

# Interactive segmentation with points
sam.set_image("image.tif")
masks = sam.predict(point_coords=[[500, 300]], point_labels=[1])

# Text-prompted segmentation
sam.predict(text_prompt="buildings", output="buildings.tif")
```

---

### Geo-SAM (QGIS Plugin)

- **Purpose:** Interactive segmentation in QGIS
- **Features:** Pre-encodes images for real-time inference on CPU
- **Use Case:** Manual delineation assistance for large RS images

---

### GeoSAM (Fine-tuned)

- **Purpose:** Fine-tuned SAM for mobility infrastructure
- **Improvements:** 26% better for roads, 17% for pedestrian infrastructure
- **Method:** Dense + sparse visual prompts, decoder-only fine-tuning

---

## FiftyOne Integration

FiftyOne has extensive VLM plugin support for data curation and model evaluation.

### Available VLM Plugins

| Plugin | Models | Use Case |
|--------|--------|----------|
| **Qwen3-VL** | Qwen3-VL-2B/8B | Video embeddings, VQA |
| **FastVLM** | Apple FastVLM 0.5B/1.5B/7B | Fast visual QA |
| **InternVL** | InternVL series | General vision-language |
| **Moondream** | Moondream 3 | Lightweight VLM |
| **Gemini Plugin** | Gemini 2.5 Flash | Multimodal prompting |
| **VLM Run** | Various via API | Structured data extraction |
| **Janus-Pro** | DeepSeek Janus | Understanding + generation |
| **MinerU 2.5** | Document VLM | OCR, layout detection |

### Installation Example

```python
import fiftyone as fo
import fiftyone.zoo as foz

# Register a remote zoo model
foz.register_zoo_model_source(
    "https://github.com/harpreetsahota204/qwen3vl_embeddings",
    overwrite=True
)

# Load the model
model = foz.load_zoo_model("Qwen/Qwen3-VL-Embedding-2B")

# Load your dataset
dataset = fo.Dataset.from_dir(
    dataset_dir="/path/to/satellite_images",
    dataset_type=fo.types.ImageDirectory,
)

# Compute embeddings
dataset.compute_embeddings(
    model,
    embeddings_field="vlm_embeddings",
    batch_size=4
)

# Build similarity index
import fiftyone.brain as fob
fob.compute_similarity(
    dataset,
    model="Qwen/Qwen3-VL-Embedding-2B",
    brain_key="vlm_similarity"
)

# Launch app
session = fo.launch_app(dataset)
```

### VLM Testing Plugin

```python
# Plugin for testing multiple VLMs with dynamic prompts
# by AdonaiVera

fiftyone plugins download \
    https://github.com/AdonaiVera/fiftyone-vlm-plugin
```

---

## Recommendations for Remote Sensing

### For Visual QA / Data Quality Control
1. **Claude Sonnet 4.5** - Best for detailed analysis, label validation, structured JSON output
2. **GPT-4o** - Strong reasoning, good for complex questions
3. **Gemini 2.5 Flash** - Cost-effective for bulk processing
4. **Qwen2.5-VL-7B** (local) - Best open-source option, no API costs

### For Quick Prototyping / Analysis
1. **GPT-4o or Claude** - Best zero-shot understanding, easy API access
2. **Gemini 2.5 Flash** - Cost-effective, good multimodal reasoning

### For Production / Self-hosted
1. **Qwen2.5-VL-7B** - Best balance of performance and size
2. **InternVL2.5-8B** - Strong vision encoder, MIT license

### For Remote Sensing Specific Tasks
1. **Prithvi-EO-2.0** - Purpose-built for RS, HLS data compatible
2. **segment-geospatial** - SAM-based segmentation for RS
3. **DOFA** - Multi-sensor backbone (via ArcGIS or standalone)

### For Annotation Assistance
1. **SamGeo** - Interactive segmentation
2. **Geo-SAM QGIS Plugin** - Real-time inference in QGIS
3. **Claude/GPT-4o** - Label validation via VQA

### For Data Curation with FiftyOne
1. **Qwen3-VL plugin** - Embeddings and search
2. **Gemini plugin** - Multimodal analysis
3. **VLM testing plugin** - Comparative evaluation

---

## Quick Reference Table

### Capability Legend
- ✅ Native/Excellent support
- ⚠️ Limited/Requires prompting or fine-tuning
- ❌ Not supported
- 🔧 Requires fine-tuning

### Commercial VLMs

| Model | VQA | Classification | Detection | Segmentation | Grounding | Embeddings | Access | Cost |
|-------|-----|----------------|-----------|--------------|-----------|------------|--------|------|
| **GPT-4o** | ✅ | ✅ prompt | ⚠️ bbox desc | ❌ | ⚠️ | ❌ | API | $2-10/M |
| **GPT-4V** | ✅ | ✅ prompt | ⚠️ bbox desc | ❌ | ⚠️ | ❌ | API | $10-30/M |
| **Claude 4.5 Opus** | ✅ | ✅ prompt | ⚠️ bbox desc | ❌ | ⚠️ | ❌ | API | $15-75/M |
| **Claude 4.5 Sonnet** | ✅ | ✅ prompt | ⚠️ bbox desc | ❌ | ⚠️ | ❌ | API | $3-15/M |
| **Gemini 2.5 Pro** | ✅ | ✅ prompt | ⚠️ | ❌ | ⚠️ | ❌ | API | $1.25-15/M |
| **Gemini 2.5 Flash** | ✅ | ✅ prompt | ⚠️ | ❌ | ⚠️ | ❌ | API | $0.15-3.5/M |

### Open-Source VLMs

| Model | VQA | Classification | Detection | Segmentation | Grounding | Embeddings | License | FiftyOne |
|-------|-----|----------------|-----------|--------------|-----------|------------|---------|----------|
| **Qwen2.5-VL-7B** | ✅ | ✅ | ✅ bbox | ❌ | ✅ | ✅ | Apache 2.0 | ✅ Plugin |
| **Qwen2.5-VL-72B** | ✅ | ✅ | ✅ bbox | ❌ | ✅ | ✅ | Apache 2.0 | ✅ Plugin |
| **InternVL2.5-8B** | ✅ | ✅ | ✅ bbox | ❌ | ✅ | ✅ | MIT | ✅ Plugin |
| **InternVL3-78B** | ✅ | ✅ | ✅ bbox | ❌ | ✅ | ✅ | MIT | ✅ Plugin |
| **LLaVA-OV-7B** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | Apache 2.0 | Via custom |
| **Pixtral-12B** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | Apache 2.0 | Via custom |
| **MiniCPM-V 2.6** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | Apache 2.0 | Via custom |
| **Moondream 3** | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | Apache 2.0 | ✅ Plugin |
| **DeepSeek-VL2** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | MIT | Via custom |
| **Phi-4 Multimodal** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | MIT | Via custom |

### Remote Sensing Foundation Models

| Model | VQA | Classification | Detection | Segmentation | Grounding | Embeddings | License | RS Native |
|-------|-----|----------------|-----------|--------------|-----------|------------|---------|-----------|
| **Prithvi-EO-2.0** | ❌ | 🔧 | 🔧 | 🔧 | ❌ | ✅ | Apache 2.0 | ✅ HLS |
| **SatMAE** | ❌ | 🔧 | 🔧 | 🔧 | ❌ | ✅ | MIT | ✅ |
| **DOFA** | ❌ | 🔧 | 🔧 | 🔧 | ❌ | ✅ | Research | ✅ Multi-sensor |
| **SkySense++** | ❌ | 🔧 | 🔧 | 🔧 | ❌ | ✅ | Research | ✅ Multi-modal |
| **TerraMind** | ⚠️ | 🔧 | 🔧 | 🔧 | ❌ | ✅ | Research | ✅ 9 modalities |
| **EarthGPT** | ✅ | ✅ | ⚠️ | ❌ | ⚠️ | ✅ | Research | ✅ MLLM |

### Segmentation Models

| Model | VQA | Classification | Detection | Segmentation | Grounding | Embeddings | License | RS Tested |
|-------|-----|----------------|-----------|--------------|-----------|------------|---------|-----------|
| **SAM 2** | ❌ | ❌ | ❌ | ✅ | ✅ point/box | ✅ | Apache 2.0 | ✅ SamGeo |
| **SAM 3** | ❌ | ❌ | ❌ | ✅ | ✅ point/box | ✅ | Apache 2.0 | ✅ SamGeo |
| **HQ-SAM** | ❌ | ❌ | ❌ | ✅ | ✅ point/box | ✅ | Apache 2.0 | ✅ SamGeo |
| **Grounded-SAM** | ❌ | ❌ | ✅ | ✅ | ✅ text | ✅ | Apache 2.0 | ✅ SamGeo |
| **GeoSAM** | ❌ | ❌ | ❌ | ✅ | ✅ point/box | ✅ | MIT | ✅ Native |

### Best Model by Task

| Task | Best Commercial | Best Open-Source | Best RS-Specific |
|------|-----------------|------------------|------------------|
| **Visual QA / Quality Check** | Claude Sonnet 4.5 | Qwen2.5-VL-72B | EarthGPT |
| **Cloud Detection** | GPT-4o | Qwen2.5-VL-7B | Prithvi + fine-tune |
| **Label Validation** | Claude Sonnet 4.5 | InternVL2.5-8B | - |
| **Classification** | Gemini 2.5 | Qwen2.5-VL-7B | Prithvi-EO-2.0 🔧 |
| **Object Detection** | - | Qwen2.5-VL-7B | Prithvi-EO-2.0 🔧 |
| **Segmentation** | - | Grounded-SAM | SamGeo + Prithvi |
| **Similarity Search** | - | Qwen3-VL-Embedding | Prithvi embeddings |
| **Multi-temporal Analysis** | - | - | Prithvi-EO-2.0 ✅ |

---

## Resources

### Repositories
- [Awesome Remote Sensing Foundation Models](https://github.com/Jack-bo1220/Awesome-Remote-Sensing-Foundation-Models)
- [Awesome VLM Architectures](https://github.com/gokayfem/awesome-vlm-architectures)
- [segment-geospatial](https://github.com/opengeos/segment-geospatial)
- [Prithvi Models](https://huggingface.co/ibm-nasa-geospatial)
- [FiftyOne Plugins](https://docs.voxel51.com/plugins/)

### Papers
- "Foundation Models for Remote Sensing and Earth Observation: A Survey" (arXiv 2024)
- "The Segment Anything Model (SAM) for Remote Sensing Applications" (IJAEOG 2023)
- "Prithvi-EO-2.0: Foundation Models for Generalist Geospatial AI" (2024)

### Documentation
- [FiftyOne VLM Plugins Ecosystem](https://docs.voxel51.com/plugins/)
- [TerraTorch (Prithvi)](https://github.com/IBM/terratorch)
- [SamGeo Documentation](https://samgeo.gishub.org/)
