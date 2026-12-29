# Spatial Morphology Mapping

**Anatomical Annotation of Microglia and Astrocytes in Mouse Brain Histology Using the Allen Mouse Brain Common Coordinate Framework**

This repository contains a Python and Snakemake workflow for linking individual glial cells to anatomical regions in hemisected mouse brain images. The workflow preserves original morphological measurements and integrates spatial coordinates, anatomical labels, and quality control (QC) information at the individual cell level.

The project integrates computational image processing, anatomical registration, spatial data analysis, and reproducible workflow development to facilitate region-specific investigations of glial morphology.

**Project Status:** Active development (v0.2.0)

The initial computational workflow has been implemented and successfully tested using synthetic data, with all 40 unit and integration tests passing. Verification of the live Allen atlas release and registration of experimental tissue remain ongoing development goals.

## 1. Background and Research Question

Microglia and astrocytes exhibit morphological and functional heterogeneity across anatomical regions of the brain. Investigating how these cellular populations respond to experimental conditions requires both quantitative morphological characterization and reliable anatomical localization.

A change in average microglial branching across an entire brain section could reflect a widespread response or a change concentrated within a specific anatomical region. Distinguishing these possibilities requires identifying where each cell was measured and whether the surrounding tissue was suitable for analysis.

This project addresses the following research question:

**How can individual cellular morphology measurements be reproducibly integrated with anatomical information while accounting for differences in tissue architecture, section orientation, and tissue damage?**

The workflow is being developed for 20× slide-scanned mouse brain hemisections using the Allen Mouse Brain Common Coordinate Framework (CCFv3) as a shared anatomical reference.

The long-term objective is to generate cell-level datasets containing quantitative morphological measurements, anatomical annotations, spatial coordinates, and quality control metadata for downstream statistical and biological analyses.

## 2. Data Inputs and Study Design

The workflow separates morphology extraction from spatial annotation. This modular design allows measurements generated through different image analysis approaches to be integrated with a shared anatomical reference.

### Morphological Data

The current implementation supports:

- HALO AI bounding-box coordinates
- User-supplied cellular coordinates
- Manually matched coordinate tables
- Preservation of original morphological measurements

For HALO-derived objects, the center of each bounding box serves as the representative cellular coordinate.

Future development will explore integration with additional computational morphology analysis packages.

### Histological and Anatomical Data

| Input | Purpose |
|---|---|
| DAPI image | Anatomical landmark identification and image registration |
| Cellular coordinates | Spatial localization of individual cells |
| Morphological measurements | Quantitative characterization of cellular morphology |
| Atlas annotation plane | Anatomical region identification |
| Atlas hemisphere plane | Hemisphere consistency assessment |
| Anatomical landmarks | Registration fitting and independent validation |
| Tissue damage mask | Regional and cell-level tissue quality assessment |
| Sample metadata | Sample identification and reproducible workflow execution |

### Experimental Applications

The pipeline is being developed to support comparisons across experimental populations including:

- Wildtype (WT) mice
- Ts66 mouse models of Down syndrome
- Dp16 mouse models of Down syndrome
- Experimental conditions associated with altered brain architecture and neuroinflammation

Each histological section will be independently registered to a shared anatomical reference to accommodate individual anatomical variability.

## 3. Computational Workflow

The computational workflow is organized into modular processing stages coordinated through Snakemake.

### 3.1 Image Preprocessing

- Histological image loading
- DAPI channel extraction
- Image downsampling
- Image dimension verification
- Coordinate scaling
- Image orientation assessment

Original image dimensions and scaling factors are retained to maintain the relationship between full-resolution cellular coordinates and downsampled registration images.

### 3.2 Anatomical Atlas Integration

The workflow incorporates the Allen Mouse Brain Common Coordinate Framework through the BrainGlobe Atlas API.

Current implementation includes:

- Atlas loading utilities
- Coronal plane extraction
- Anatomical annotation extraction
- Hemisphere identification
- Anatomical structure lookup
- Atlas metadata preservation

The intended reference resolution is 10 µm. Verification of the atlas release and live atlas integration is ongoing.

### 3.3 Anatomical Registration

Section-specific affine transformations are estimated using paired anatomical landmarks.

The current registration framework incorporates:

- Independent registration of individual histological sections
- A minimum of four fitting landmarks
- A minimum of three independent validation landmarks
- Detection of duplicate and collinear landmarks
- Coordinate bounds verification
- Hemisphere and reflection validation
- Registration error calculation in pixels and micrometers

Independent validation landmarks are reserved for evaluating registration accuracy and are excluded from transformation fitting.

### 3.4 Cellular Anatomical Annotation

Following registration, individual cellular coordinates are transformed into atlas coordinate space to retrieve anatomical information.

Generated annotations include:

- Atlas region ID
- Anatomical region name
- Region acronym
- Atlas coordinates
- Hemisphere consistency
- Anatomical assignment status
- Distance from anatomical boundaries
- Regional tissue damage measurements

Original morphological measurements are retained throughout the annotation process.

### 3.5 Regional Tissue Quality Control

Histological tissue damage can introduce anatomical assignment errors and influence downstream morphological analyses.

The workflow maps atlas-derived anatomical masks into histological image space to quantify tissue damage independently within each anatomical region.

Quality control procedures include:

- Regional area calculation
- Damaged tissue area calculation
- Regional damage fraction estimation
- Cell-level damage identification
- Anatomical boundary proximity assessment
- Regional exclusion
- Whole-section exclusion

All cells are retained in the resulting dataset, including excluded and unassigned cells, to preserve data provenance and facilitate transparent downstream filtering.

### 3.6 Workflow Overview

```mermaid
flowchart TD
    A[Histological DAPI Image] --> B[Image Preprocessing]
    B --> C[Coordinate Scaling]
    C --> D[Section Registration]

    E[Allen Mouse Brain CCF] --> F[Atlas Plane Extraction]
    F --> D

    G[Anatomical Landmarks] --> D
    D --> H[Registration Quality Control]
    D --> I[Anatomical Region Mapping]

    J[Cellular Coordinates] --> K[Coordinate Transformation]
    D --> K
    K --> L[Cell-Level Anatomical Annotation]
    I --> L

    M[Tissue Damage Mask] --> N[Regional Quality Control]
    I --> N

    O[Morphological Measurements] --> P[Integrated Cellular Dataset]
    L --> P
    N --> P

    P --> Q[Regional Review and Exclusion]
    Q --> R[Downstream Biological Analysis]
```

## 4. Synthetic Workflow Results

A synthetic dataset was developed to evaluate the computational workflow using predefined anatomical regions, cellular coordinates, anatomical landmarks, and simulated tissue damage.

The demonstration provides a reproducible framework for testing the pipeline independently of experimental histological images or an Allen atlas download.

### 4.1 Computational Testing

| Component | Status |
|---|---|
| Unit and integration testing | 40 tests passed |
| Synthetic dataset generation | Complete |
| Snakemake workflow execution | Complete |
| Coordinate transformation | Tested |
| Anatomical region assignment | Tested |
| Registration quality control | Tested |
| Regional damage assessment | Tested |
| Regional exclusion | Tested |
| Whole-section exclusion | Tested |
| Experimental tissue registration | In development |
| Biological validation | Pending |

### 4.2 Synthetic Cellular Annotations

The synthetic dataset contains three cellular objects distributed across two predefined anatomical regions and a background area.

| Cell ID | Original Branch Count | Region ID | QC Status | Included After Review |
|---|---:|---:|---|---|
| 01 | 8 | 11 | Review | Yes |
| 02 | 7 | 22 | Damaged | No |
| 03 | 3 | 0 | Unassigned | No |

All original morphological measurements were preserved following anatomical annotation and quality control.

### 4.3 Registration and Regional Quality Control

| Metric | Result |
|---|---:|
| Fitting landmarks | 4 |
| Independent validation landmarks | 3 |
| Maximum validation error | Approximately 0 µm |
| Affine transformation determinant | 1.0 |
| Anatomical assignment coverage | 66.67% |
| Region 11 damage fraction | 0.00% |
| Region 22 damage fraction | 3.95% |

The synthetic dataset uses identical histological and atlas coordinate systems, resulting in an approximately identity transformation.

Two of the three cellular objects received anatomical assignments, with the remaining object intentionally positioned outside the simulated tissue.

These results demonstrate the importance of independently evaluating registration accuracy and anatomical assignment coverage.

The observed damage fractions are specific to the synthetic dataset and do not establish biological exclusion thresholds.

## 5. Repository Structure

```text
spatial-morphology-mapping/
│
├── config/
│   └── config.yaml
│
├── metadata/
│   ├── samples.csv
│   └── demo_review.csv
│
├── scripts/
│   ├── collect_landmarks.py
│   ├── demo.py
│   ├── export_atlas_plane.py
│   ├── review_regions.py
│   └── run_section.py
│
├── src/
│   └── spatial_morphology/
│       ├── annotation/
│       ├── io/
│       ├── preprocessing/
│       ├── qc/
│       ├── registration/
│       ├── utils/
│       ├── demo.py
│       └── pipeline.py
│
├── tests/
│   ├── integration/
│   └── unit/
│
├── Snakefile
├── environment.yml
├── pyproject.toml
└── README.md
```

### Core Python Modules

| Module | Function |
|---|---|
| `annotation/` | Anatomical region identification and annotation |
| `io/` | Image loading, metadata handling, cellular data import, and output generation |
| `preprocessing/` | Channel extraction, image downsampling, orientation, and coordinate scaling |
| `qc/` | Input validation, registration assessment, tissue damage quantification, and exclusion review |
| `registration/` | Atlas integration, anatomical landmarks, affine transformations, and image warping |
| `utils/` | Shared utility functions |
| `demo.py` | Synthetic dataset generation |
| `pipeline.py` | Integration and execution of processing stages |

## 6. Software and Computational Tools

| Software / Package | Application |
|---|---|
| Python 3.12 | Pipeline development and computational analysis |
| NumPy | Numerical operations and coordinate transformations |
| pandas | Cellular metadata integration and tabular data manipulation |
| SciPy | Scientific computing and spatial measurements |
| scikit-image | Image processing and anatomical registration |
| tifffile | Histological image input and output |
| Matplotlib | Registration visualization and quality control |
| BrainGlobe Atlas API 3.1.0 | Anatomical atlas access and integration |
| Snakemake 9.27.2 | Workflow automation and dependency management |
| pytest | Unit and integration testing |
| Conda | Reproducible computational environments |
| Git and GitHub | Version control and collaborative development |

## 7. Reproducibility

The synthetic workflow can be reproduced independently using the provided environment configuration and example data generator.

### 7.1 Clone the Repository

```bash
git clone https://github.com/jenniferlawrence07/spatial-morphology-mapping.git

cd spatial-morphology-mapping
```

### 7.2 Create the Computational Environment

```bash
conda env create -f environment.yml

conda activate spatial-ccf

python -m pip install --no-deps -e .
```

### 7.3 Run Unit and Integration Tests

```bash
python -m pytest -q
```

### 7.4 Generate Synthetic Data

```bash
python scripts/demo.py
```

The synthetic dataset is generated within:

```text
data/example/demo/
```

Skip this generation step if the synthetic dataset directory already exists.

### 7.5 Perform a Snakemake Dry Run

```bash
snakemake --cores 1 --dry-run \
    --config sample_table=data/example/demo/samples.csv
```

### 7.6 Execute the Workflow

```bash
snakemake --cores 1 \
    --config sample_table=data/example/demo/samples.csv
```

The sample table override allows the synthetic workflow to execute independently of the experimental sample metadata.

### 7.7 Generated Outputs

Workflow outputs are written to:

```text
results/registration/DEMO/
```

| Output File | Description |
|---|---|
| `registration_image.tif` | Preprocessed image used for registration |
| `scale.json` | Image dimensions and coordinate scaling information |
| `cells.csv` | Integrated morphological and anatomical cellular metadata |
| `errors.csv` | Individual landmark registration errors |
| `roi_labels.tif` | Anatomical region masks in registration image space |
| `roi_qc.csv` | Regional tissue quality measurements |
| `overlay.png` | Visual assessment of anatomical registration and cellular localization |
| `qc.json` | Transformation parameters, registration statistics, and sample metadata |

### 7.8 Apply Regional Review Decisions

```bash
python scripts/review_regions.py \
    results/registration/DEMO/cells.csv \
    metadata/demo_review.csv \
    results/registration/DEMO/cells_reviewed.csv
```

The review process generates a separate cellular metadata table containing inclusion decisions, reviewer information, and documented exclusion reasons.

The original cellular annotation table is preserved.

## 8. Ongoing Development

This repository is under active development, with current efforts focused on experimental implementation, anatomical validation, and computational reproducibility.

### Completed

- [x] Modular Python package development
- [x] Cellular coordinate import and standardization
- [x] Image preprocessing and coordinate scaling
- [x] Atlas loading and plane extraction utilities
- [x] Affine transformation implementation
- [x] Independent landmark validation
- [x] Anatomical region assignment
- [x] Regional tissue damage assessment
- [x] Cell-level quality control metadata
- [x] Regional and whole-section exclusion framework
- [x] Snakemake workflow integration
- [x] Synthetic dataset generation
- [x] Unit and integration testing

### In Progress

- [ ] Live Allen CCF atlas integration and release verification
- [ ] Anatomical template and annotation visualization
- [ ] Full-resolution experimental histological image processing
- [ ] Standardized anatomical landmark selection
- [ ] Experimental hemisection registration
- [ ] Anatomical assignment validation
- [ ] Evaluation of genotype-associated registration bias

### Future Development

- [ ] Anatomical hierarchy integration
- [ ] Predefined region-of-interest aggregation
- [ ] Automated anterior-posterior atlas plane selection
- [ ] Automated tissue damage detection
- [ ] Evaluation of nonlinear registration approaches
- [ ] Integration with additional morphology extraction packages
- [ ] Batch processing of experimental datasets
- [ ] Downstream region-specific statistical analyses

## 9. Research Context

This project supports ongoing research investigating the relationships between sleep disruption, neuroinflammation, glial morphology, and neurological dysfunction.

The broader objective is to integrate quantitative cellular morphology with spatially resolved anatomical information to investigate region-specific glial responses across experimental conditions.

Future applications include integrating morphological findings with bulk RNA sequencing, single-cell transcriptomics, and spatial transcriptomic datasets to characterize cellular and molecular mechanisms underlying neurological phenotypes.

This repository documents an actively developing computational methodology. Current synthetic results establish computational functionality under controlled conditions. Experimental anatomical accuracy and biological applicability remain to be established through independent validation.

## 10. References and Documentation

- [Allen Mouse Brain Common Coordinate Framework](https://alleninstitute.github.io/CCF-MAP/descriptions/mouse_ccf.html)
- [Allen Brain Atlas](https://portal.brain-map.org/)
- [BrainGlobe Atlas API](https://brainglobe.info/documentation/brainglobe-atlasapi/index.html)
- [Snakemake Documentation](https://snakemake.readthedocs.io/)
- [scikit-image Documentation](https://scikit-image.org/docs/stable/)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [pytest Documentation](https://docs.pytest.org/)