# ML Toolkit Expansion Plan - FiftyOne Geospatial Tools

## Executive Summary

This document outlines a comprehensive plan to transform the FiftyOne Geospatial Tools repository from a specialized geospatial pipeline into a versatile, domain-agnostic ML data preparation toolkit. The expanded toolkit will support image classification, object detection, and segmentation tasks across diverse domains including forestry, mobile mapping, land cover analysis, agriculture, and urban planning.

## 1. Command Renaming for Generality

### Current → Proposed Command Names

```bash
# Core Data Preparation
prepare-image-classification → prepare-tiles      # More generic, tile generation
prepare-predictions-raster  → sample-predictions  # Clearer purpose
prepare-polygon             → prepare-annotations # Covers all annotation types
extract                     → enrich-metadata     # Clearer function

# Visualization & Export
visualize                   → launch-viewer       # Emphasizes interactive nature
export-view                 → export-dataset      # More comprehensive
list-columns                → inspect-schema      # Better describes function
list-fields                 → inspect-dataset     # Clearer purpose

# Workflow
pipeline                    → run-workflow        # Industry standard term
```

### New Command Structure

```
fiftyone-tools/
├── prepare/
│   ├── tiles           # Fixed-size image tiles
│   ├── annotations     # COCO/YOLO/custom formats
│   ├── crops          # Object-centric crops
│   └── patches        # Sliding window patches
├── augment/
│   ├── metadata       # Add contextual data
│   ├── embeddings     # Compute various embeddings
│   └── labels         # Auto-labeling with models
├── sample/
│   ├── active         # Active learning selection
│   ├── diversity      # Diverse subset selection
│   └── quality        # Quality-based filtering
├── analyze/
│   ├── statistics     # Dataset statistics
│   ├── quality        # Data quality metrics
│   └── distribution   # Class balance analysis
├── export/
│   ├── coco          # COCO JSON format
│   ├── yolo          # YOLO format
│   ├── pascal-voc    # Pascal VOC format
│   └── custom        # User-defined formats
└── integrate/
    ├── vlm           # Vision-Language Models
    ├── sam           # Segment Anything
    └── foundation    # Other foundation models
```

## 2. Missing Functionality Analysis

### 2.1 Vision-Language Model (VLM) Integration

**Command: `fiftyone-tools integrate-vlm`**

```yaml
# Example configuration
vlm:
  model: "Qwen/Qwen2-VL-7B"  # or "gpt-4-vision", "claude-3"
  task: "caption"  # or "vqa", "grounding", "ocr"
  prompt_template: |
    Describe this {domain} image focusing on:
    - Main objects and their locations
    - Environmental conditions
    - Potential issues or anomalies
  batch_size: 16
  output_field: "vlm_description"
```

**Features:**
- Auto-captioning for unlabeled images
- Visual question answering for quality control
- Object grounding (bounding box generation from text)
- OCR for text extraction
- Custom prompt engineering per domain

**Implementation:**
```python
# fiftyone_tools/vlm/qwen.py
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer
import torch

class QwenVLM:
    def __init__(self, model_id="Qwen/Qwen2-VL-7B"):
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    def caption_batch(self, images, prompts):
        # Batch processing for efficiency
        inputs = self.tokenizer(prompts, images=images, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_length=256)
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
```

### 2.2 Segment Anything Model (SAM) Integration

**Command: `fiftyone-tools integrate-sam`**

```yaml
# Example configuration
sam:
  model: "sam2-hiera-large"  # or "sam-vit-h", "sam2-hiera-base"
  mode: "auto"  # or "interactive", "points", "boxes"
  quality_threshold: 0.85
  max_objects: 100
  refine_masks: true
  output_field: "sam_segmentations"
```

**Features:**
- Auto-segmentation of all objects
- Interactive refinement with points/boxes
- Mask quality filtering
- Integration with existing annotations
- Batch processing optimization

**Implementation:**
```python
# fiftyone_tools/sam/segmentation.py
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import numpy as np

class SAMSegmenter:
    def __init__(self, model_type="vit_h", checkpoint_path=None):
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.mask_generator = SamAutomaticMaskGenerator(
            self.sam,
            points_per_side=32,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.95,
            min_mask_region_area=100
        )

    def segment_image(self, image):
        masks = self.mask_generator.generate(image)
        # Convert to COCO format
        return self._masks_to_coco(masks)
```

### 2.3 COCO Utilities

**Command: `fiftyone-tools coco-utils`**

```bash
# Subcommands
fiftyone-tools coco-utils merge      # Merge multiple COCO datasets
fiftyone-tools coco-utils split      # Train/val/test splitting
fiftyone-tools coco-utils validate   # Format validation
fiftyone-tools coco-utils convert    # Format conversion
fiftyone-tools coco-utils augment    # Data augmentation
fiftyone-tools coco-utils analyze    # Dataset statistics
```

**Features:**
```python
# fiftyone_tools/coco/utilities.py
class COCOUtils:
    @staticmethod
    def merge_datasets(dataset_paths, output_path, merge_categories=True):
        """Merge multiple COCO datasets with ID conflict resolution"""

    @staticmethod
    def smart_split(dataset_path, splits={'train': 0.7, 'val': 0.2, 'test': 0.1},
                    stratify_by='category', geographic_split=False):
        """Intelligent dataset splitting with stratification options"""

    @staticmethod
    def validate_format(dataset_path, fix_errors=False):
        """Validate and optionally fix COCO format issues"""

    @staticmethod
    def augment_dataset(dataset_path, augmentation_config):
        """Apply augmentations and generate new samples"""
```

### 2.4 Multi-Modal Data Support

**Command: `fiftyone-tools prepare-multimodal`**

```yaml
# Example configuration
multimodal:
  sources:
    rgb: "imagery/*.tif"
    thermal: "thermal/*.tif"
    lidar: "pointclouds/*.las"
    radar: "sar/*.tif"
  alignment: "geospatial"  # or "timestamp", "manual"
  fusion_strategy: "concat"  # or "attention", "learned"
  output_format: "hdf5"  # Efficient multi-modal storage
```

### 2.5 Auto-Labeling Pipeline

**Command: `fiftyone-tools auto-label`**

```yaml
# Example configuration
auto_label:
  models:
    - type: "yolov8"
      checkpoint: "yolov8x.pt"
      confidence_threshold: 0.5
      classes: ["person", "vehicle", "building"]
    - type: "dinov2"
      task: "classification"
      similarity_threshold: 0.85
  ensemble_method: "weighted_vote"
  human_in_loop: true
  export_for_review: true
```

## 3. Domain Adaptation Strategies

### 3.1 Domain-Specific Configurations

```yaml
# configs/domains/forestry.yaml
domain: "forestry"
features:
  spectral_indices: ["NDVI", "EVI", "SAVI", "NDWI"]
  terrain: ["elevation", "slope", "aspect", "curvature"]
  canopy: ["height", "density", "gaps"]
models:
  species_classification: "dinov2-forestry-finetuned"
  health_assessment: "vitree-health-v2"
  change_detection: "bfast-forest"

# configs/domains/mobile_mapping.yaml
domain: "mobile_mapping"
features:
  camera: ["focal_length", "distortion", "pose"]
  lidar: ["intensity", "returns", "point_density"]
  trajectory: ["gps", "imu", "odometry"]
models:
  road_extraction: "roadformer-v2"
  sign_detection: "yolov8-traffic"
  lane_segmentation: "laneatt-resnet34"

# configs/domains/agriculture.yaml
domain: "agriculture"
features:
  crop: ["vigor", "stress", "phenology"]
  soil: ["moisture", "temperature", "nutrients"]
  weather: ["precipitation", "temperature", "humidity"]
models:
  crop_classification: "cropnet-v3"
  yield_prediction: "deepyield-transformer"
  disease_detection: "plantnet-disease"
```

### 3.2 Domain-Agnostic Framework

```python
# fiftyone_tools/domains/base.py
from abc import ABC, abstractmethod

class DomainAdapter(ABC):
    """Base class for domain-specific adaptations"""

    @abstractmethod
    def extract_features(self, data):
        """Extract domain-specific features"""
        pass

    @abstractmethod
    def validate_data(self, data):
        """Validate data for domain requirements"""
        pass

    @abstractmethod
    def apply_models(self, data, models):
        """Apply domain-specific models"""
        pass

    @abstractmethod
    def post_process(self, results):
        """Domain-specific post-processing"""
        pass

# fiftyone_tools/domains/registry.py
class DomainRegistry:
    """Registry for domain adapters"""
    _adapters = {}

    @classmethod
    def register(cls, domain_name, adapter_class):
        cls._adapters[domain_name] = adapter_class

    @classmethod
    def get_adapter(cls, domain_name):
        return cls._adapters.get(domain_name)
```

## 4. Project Structure Improvements

### 4.1 Proposed Directory Structure

```
fiftyone-tools/
├── fiftyone_tools/
│   ├── core/              # Core functionality
│   │   ├── dataset.py     # Dataset management
│   │   ├── annotation.py  # Annotation handling
│   │   └── config.py      # Configuration system
│   ├── prepare/           # Data preparation modules
│   │   ├── tiles.py
│   │   ├── annotations.py
│   │   └── augmentation.py
│   ├── models/            # Model integrations
│   │   ├── vlm/          # Vision-Language Models
│   │   ├── sam/          # Segment Anything
│   │   ├── detection/    # Object detection
│   │   └── classification/
│   ├── domains/           # Domain-specific code
│   │   ├── forestry/
│   │   ├── mobile_mapping/
│   │   ├── agriculture/
│   │   └── urban/
│   ├── utils/             # Utilities
│   │   ├── geo.py        # Geospatial utilities
│   │   ├── vision.py     # Computer vision utilities
│   │   └── ml.py         # ML utilities
│   └── cli/               # CLI commands
│       └── commands.py
├── configs/
│   ├── domains/           # Domain-specific configs
│   ├── models/            # Model configurations
│   ├── workflows/         # Workflow definitions
│   └── examples/          # Example configurations
├── plugins/               # FiftyOne plugins
│   ├── custom_views/
│   └── custom_operators/
├── notebooks/             # Jupyter notebooks
│   ├── tutorials/
│   ├── examples/
│   └── benchmarks/
├── tests/                 # Comprehensive tests
│   ├── unit/
│   ├── integration/
│   └── performance/
└── docker/                # Docker configurations
    ├── Dockerfile
    └── docker-compose.yml
```

### 4.2 Plugin System

```python
# fiftyone_tools/plugins/base.py
class Plugin(ABC):
    """Base plugin class"""

    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def execute(self, dataset, config):
        pass

# fiftyone_tools/plugins/manager.py
class PluginManager:
    """Dynamic plugin loading and management"""

    def load_plugin(self, plugin_path):
        """Load plugin from file or package"""

    def register_plugin(self, plugin):
        """Register plugin for use"""

    def list_plugins(self):
        """List available plugins"""
```

## 5. Implementation Roadmap

### Phase 1: Foundation (Weeks 1-2)
- [ ] Restructure project directories
- [ ] Implement plugin system
- [ ] Create domain adapter framework
- [ ] Rename existing commands
- [ ] Update documentation

### Phase 2: Core Features (Weeks 3-6)
- [ ] COCO utilities implementation
- [ ] Multi-modal data support
- [ ] Auto-labeling pipeline
- [ ] Enhanced sampling strategies
- [ ] Quality control tools

### Phase 3: Model Integration (Weeks 7-10)
- [ ] VLM integration (Qwen2-VL)
- [ ] SAM/SAM2 integration
- [ ] Foundation model support
- [ ] Custom model adapter system
- [ ] Model zoo configuration

### Phase 4: Domain Specialization (Weeks 11-14)
- [ ] Forestry domain package
- [ ] Mobile mapping package
- [ ] Agriculture package
- [ ] Urban planning package
- [ ] Domain-specific examples

### Phase 5: Polish & Release (Weeks 15-16)
- [ ] Comprehensive testing
- [ ] Performance optimization
- [ ] Documentation completion
- [ ] Docker containers
- [ ] PyPI package release

## 6. Performance Optimizations

### 6.1 Parallel Processing Enhancements

```python
# Current: Single-threaded processing
for tile in tiles:
    process_tile(tile)

# Proposed: Multi-level parallelism
from dask import delayed, compute
import ray

@ray.remote
class TileProcessor:
    def process_batch(self, tiles):
        return [self.process_tile(t) for t in tiles]

# Distribute across multiple GPUs/nodes
processors = [TileProcessor.remote() for _ in range(num_gpus)]
results = ray.get([p.process_batch.remote(batch) for p, batch in zip(processors, tile_batches)])
```

### 6.2 Caching Strategy

```python
# fiftyone_tools/cache/manager.py
class CacheManager:
    """Intelligent caching for processed data"""

    def __init__(self, cache_dir, max_size_gb=100):
        self.cache_dir = cache_dir
        self.max_size = max_size_gb * 1024**3
        self.index = self._load_index()

    def get_or_compute(self, key, compute_fn, ttl=3600):
        """Get from cache or compute and store"""
        if self.exists(key) and not self.expired(key, ttl):
            return self.load(key)
        result = compute_fn()
        self.store(key, result)
        return result
```

### 6.3 Memory Management

```python
# fiftyone_tools/utils/memory.py
class MemoryManager:
    """Adaptive memory management"""

    def estimate_memory_usage(self, dataset_size, operation):
        """Estimate memory requirements"""

    def optimize_batch_size(self, available_memory, item_size):
        """Calculate optimal batch size"""

    def setup_memory_mapping(self, large_file):
        """Use memory mapping for large files"""
```

## 7. Testing Strategy

### 7.1 Test Categories

```python
# tests/unit/test_tiles.py
def test_tile_generation():
    """Test tile generation with various sizes"""

# tests/integration/test_pipeline.py
def test_full_pipeline():
    """End-to-end pipeline test"""

# tests/performance/benchmark_embeddings.py
def benchmark_embedding_computation():
    """Performance benchmarks for embeddings"""

# tests/domains/test_forestry.py
def test_forestry_features():
    """Domain-specific feature extraction"""
```

### 7.2 CI/CD Pipeline

```yaml
# .gitlab-ci.yml
stages:
  - lint
  - test
  - build
  - deploy

test:unit:
  script:
    - uv run pytest tests/unit --cov=fiftyone_tools

test:integration:
  script:
    - uv run pytest tests/integration

benchmark:
  script:
    - uv run python tests/performance/run_benchmarks.py
  artifacts:
    reports:
      performance: benchmark_results.json
```

## 8. Documentation Strategy

### 8.1 Documentation Types

1. **API Reference**: Auto-generated from docstrings
2. **User Guide**: Task-oriented tutorials
3. **Domain Guides**: Specific to each domain
4. **Developer Guide**: Contributing and extending
5. **Cookbook**: Common recipes and solutions

### 8.2 Interactive Documentation

```python
# Create Streamlit app for interactive docs
# docs/interactive/app.py
import streamlit as st
import fiftyone as fo

st.title("FiftyOne Tools Interactive Guide")

domain = st.selectbox("Select Domain", ["Forestry", "Agriculture", "Urban"])
task = st.selectbox("Select Task", ["Classification", "Detection", "Segmentation"])

if st.button("Generate Example"):
    config = generate_config(domain, task)
    st.code(config, language="yaml")

    # Run and visualize
    dataset = run_pipeline(config)
    st.write(f"Generated {len(dataset)} samples")
```

## 9. Community & Ecosystem

### 9.1 Model Zoo

```yaml
# model_zoo/registry.yaml
models:
  detection:
    yolov8:
      weights: "https://..."
      config: "configs/models/yolov8.yaml"
      domains: ["general", "urban", "mobile_mapping"]

  segmentation:
    sam2:
      weights: "https://..."
      config: "configs/models/sam2.yaml"
      domains: ["all"]

  classification:
    dinov2_forestry:
      weights: "https://..."
      config: "configs/models/dinov2_forestry.yaml"
      domains: ["forestry"]
```

### 9.2 Community Contributions

```python
# fiftyone_tools/contrib/loader.py
class ContribLoader:
    """Load community-contributed modules"""

    def load_from_github(self, repo_url, module_path):
        """Load module from GitHub repository"""

    def validate_contribution(self, module):
        """Validate contributed module meets standards"""
```

## 10. Monetization & Sustainability

### 10.1 Open Core Model

**Free/Open Source:**
- Core data preparation tools
- Basic model integrations
- Standard export formats
- Community support

**Premium/Enterprise:**
- Advanced model integrations
- Cloud deployment tools
- Priority support
- Custom domain packages
- Performance optimizations

### 10.2 Service Offerings

1. **Hosted Processing**: Cloud-based data processing
2. **Model Training**: Custom model training services
3. **Consulting**: Domain-specific implementations
4. **Training**: Workshops and certifications

## Conclusion

This expansion plan transforms FiftyOne Geospatial Tools into a comprehensive, domain-agnostic ML data preparation toolkit. The modular architecture, plugin system, and domain adapters ensure flexibility while maintaining ease of use. By integrating modern VLMs and foundation models like SAM, the toolkit stays at the cutting edge of ML technology.

### Key Success Factors

1. **Modularity**: Each component works independently
2. **Extensibility**: Easy to add new domains and models
3. **Performance**: Optimized for large-scale processing
4. **Usability**: Intuitive CLI and configuration system
5. **Community**: Open architecture for contributions

### Next Steps

1. Review and approve expansion plan
2. Set up project structure according to plan
3. Begin Phase 1 implementation
4. Recruit contributors for specific domains
5. Establish community channels (Discord/Slack)

---

*This document should be updated as implementation progresses and new requirements emerge.*