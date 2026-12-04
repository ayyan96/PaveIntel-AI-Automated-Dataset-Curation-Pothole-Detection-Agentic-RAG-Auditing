# Automated Pothole Detection and Agentic RAG Data Auditor

Python 3.11 · PyTorch · OpenCV · Gemini

## Project overview and assignment objectives

The project connects three tasks: collect road photographs and generate COCO boxes, train a custom single-class detector, and let an auditor answer questions about annotations and training history with traceable Python calculations. A reviewer can inspect both recorded agent demonstrations offline, run the archived detector on CPU, or ask new questions using Gemini.

**Start with the evidence.** The detector recovered 6 of 26 pseudo-labeled objects on the historical test set. The auditor found 32 small boxes across the archive and flagged a divergence in training and validation loss after epoch 13. [Evaluation report](reference_run/evaluation/evaluation_report.json) · [Small-box trace](demo/query1.json) · [Training trace](demo/query2.json)

## End-to-end architecture

## System Architecture

## System Architecture

```mermaid
flowchart TD

    subgraph P1["Phase 1: Automated Dataset Curation"]
        A["Image Collection - Playwright"]
        B["Zero-Shot Annotation - Grounding DINO"]
        C["Validated COCO Dataset"]

        A --> B
        B --> C
    end

    subgraph P2["Phase 2: Custom Model Training"]
        D["OpenCV Preprocessing and DataLoader"]
        E["Custom PyTorch CNN Training"]
        F["Trained Model"]
        G["Training Metrics and TensorBoard"]

        D --> E
        E --> F
        E --> G
    end

    subgraph P3["Phase 3: Agentic RAG Auditor"]
        H["COCO JSON and Training Metrics"]
        I["Chunking and Gemini Embeddings"]
        J["Persistent Vector Store"]
        K["Document Retrieval"]
        L["LLM Agent"]
        M["Python Auditing Tools"]
        N["Grounded Audit Response"]

        H --> I
        I --> J
        J --> K
        K --> L
        L --> M
        M --> L
        L --> N
    end

    C --> D
    C --> H
    G --> H

    F --> O["Pothole Detection"]

    Q["User Query"] --> K
    Q --> L

    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:1.5px
    classDef training fill:#ede9fe,stroke:#7c3aed,color:#2e1065,stroke-width:1.5px
    classDef rag fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px

    class A,B,C data
    class D,E training
    class H,I,J,K,L,M rag
    class F,G,N,O output

    linkStyle default stroke:#64748b,stroke-width:2px
```


## End-to-End System Architecture
The system consists of three interconnected phases:

- **Phase 1 — Automated Dataset Curation:** Playwright collects pothole images, Grounding DINO automatically generates bounding box annotations, and the dataset is validated and stored in COCO JSON format.

- **Phase 2 — Custom Model Training:** Images undergo OpenCV preprocessing and augmentation before training a custom PyTorch CNN. The training pipeline produces a trained model, performance metrics and TensorBoard experiment logs.

- **Phase 3 — Agentic RAG Auditor:** COCO annotations and training metrics are embedded using Gemini and stored in a vector store. An LLM-powered agent retrieves relevant information and invokes custom Python tools to perform accurate statistical analysis and generate grounded audit reports.

The trained CNN independently supports pothole detection on new images, while the RAG auditor evaluates dataset quality and training performance.

The diagram describes a fresh run. The submission also preserves an earlier Kaggle-sourced archive, its checkpoint and its evaluation. The reconstructed collector and trainer operate on separate run directories.

### Technology stack and repository structure

| Location | Role |
|---|---|
| [collect_and_annotate.py](collect_and_annotate.py), [dataset.py](dataset.py) | Playwright, Pillow and Transformers for collection and annotation. OpenCV, NumPy and PyTorch for image and target transforms. |
| [model.py](model.py), [train.py](train.py), [inference.py](inference.py) | Detector, manual training loop and checkpoint-based prediction. Torchvision provides CIoU, NMS and visualization. |
| [ingestion.py](ingestion.py), [audit_tools.py](audit_tools.py), [llm_auditor.py](llm_auditor.py), [app.py](app.py) | Document indexing, deterministic audit calculations, LangChain agent and CLI. |
| [data](data), [reference_run](reference_run) | Archived annotations and metrics, weights, anchors, historical split records, TensorBoard events and evaluation. The [recovered notebook](reference_run/annotation_and_preprocessing.ipynb) stays with its run. |
| [demo](demo), [tests](tests) | Reviewer-facing tool traces, Commons manifest, five-image run and offline unit tests. |
| `vector_store/vectors.json`, `outputs/`, `collected/`, `runs/` | Finished index, local CLI logs, candidate photographs and future experiments, respectively. |

## Phase 1 — Automated collection and Grounding DINO annotation

The collector queries Wikimedia Commons via Playwright for JPEG or PNG files. Its default target is 150, with at least 720 pixels on each axis. It checks reported dimensions, chooses a qualifying thumbnail or the original, deduplicates download bytes by SHA-256, applies EXIF orientation and saves JPEGs. The manifest retains original URLs and description pages. A filename digest identifies the downloaded bytes, while the verification manifest hashes the saved JPEG.

The annotation stage prompts Grounding DINO with “pothole.”, using box threshold 0.30 and text threshold 0.25. It clips detections to image edges, removes empty boxes, applies NMS at IoU 0.50 and writes pixel-space COCO `[x, y, width, height]`, area, score and category. Each input image gets a record even when it has zero detections.

### COCO dataset statistics and validation

| Check | Archived detector dataset | Separate Commons collection |
|---|---:|---:|
| Source inventory | 200 input photographs in the report | 150 candidates in the manifest |
| JPEGs available and fully decoded locally | 194 | 150 |
| Distinct saved JPEG hashes | 194 | 150 |
| Decoded images with **both** dimensions ≥720 | **92** | **150** |
| Annotation evidence | 255 boxes, all category 1 (pothole) | Five-image subset has 9 boxes |

The original report marks six inputs for review. All 194 COCO image IDs and 255 annotation IDs are unique. Every referenced image exists and its dimensions agree with the decoded pixels. All boxes have finite coordinates, positive extents, valid image/category references and lie inside the frame. Every stored area equals width × height. All 150 candidate dimensions and hashes match their manifest. [Archived COCO](data/annotations.json) · [Input inventory](reference_run/image_report.csv) · [Original validation](reference_run/validation_report.json) · [Commons manifest](demo/collection_manifest.json)

### OpenCV preprocessing and bounding box mathematics

For an image of width W and height H, the dataset converts COCO xywh to opposite edge coordinates `(x, y)` and `(x+w, y+h)`. For square output side S, the resize matrix is `R = diag(S/W, S/H, 1)`. Validation uses R alone. Training samples scale s uniformly from 0.85 to 1.10, a horizontal direction f of −1 or +1 with equal probability, and independent translations dx and dy within ±0.05S. With a = f·s and b = s, the forward edge-coordinate matrix is

```text
    | a  0  (1-a)S/2 + dx |
M = | 0  b  (1-b)S/2 + dy | × R
    | 0  0        1       |
```

For `M = [L | t]` in the first two rows, OpenCV’s pixel-center convention uses translation `t + L·(0.5, 0.5) − (0.5, 0.5)` in `warpAffine`. Boxes use the edge matrix directly. Since these transforms are axis-aligned, two opposite corners suffice. Coordinates are clipped to [0, S], reordered per axis after reflection, and boxes with zero visible width or height are dropped. BGR becomes RGB, channels move first and float pixels are divided by 255. Box coordinates remain in resized pixels. The collator stacks images and preserves each image’s variable-length box tensor. [Dataset implementation](dataset.py)

## Phase 2 — Custom CNN detector

### Architecture and design choices

Five blocks each apply a stride-one padded 3×3 convolution, batch normalization, LeakyReLU (0.1) and 2×2 max pooling. Channels progress 3 → 32 → 64 → 128 → 256 → 512. Repeated small kernels aggregate local road texture over a growing receptive field. Five pooling stages reduce the historical 640×640 input to a 20×20 grid. The sequential backbone keeps the implementation compact, with no pretrained layers or skip connections. Its stride of 32 trades fine spatial detail for context.

A 3×3 neck reduces 512 channels to 256. A 1×1 head produces 15 channels, five values for each of three anchors. Sigmoid center offsets are added to grid coordinates and scaled by stride. Exponentiated width/height logits (clamped to [−6, 6] before exponentiation) scale the anchors. Sigmoid objectness supplies the single-class score. Inference filters and clips boxes, applies NMS and maps xyxy coordinates back to the input photograph. [Architecture](model.py) · [Anchors](reference_run/anchors.json)

### Custom loss, optimizer and stopping

The reconstructed trainer assigns each target to its center cell and the best available anchor by width/height IoU. The loss sums **5 × mean positive-box CIoU loss**, mean positive focal BCE and **0.5 × mean negative focal BCE**, with focal exponent 2. An empty target batch contributes objectness loss. AdamW starts at 0.001. ReduceLROnPlateau follows validation loss with patience 2. The trainer saves the best validation checkpoint and stops after eight non-improving epochs by default. The seeded split precedes online augmentation. The runner writes test IDs and creates loaders only for training and validation. [Training implementation](train.py)

### TensorBoard and historical results

The reconstructed loop logs train/validation loss and an augmented sample with boxes each epoch. Archived TensorBoard events include total, objectness and box losses, learning rate, evaluation metrics and annotated samples under `PostTraining/AugmentedSamples`. [TensorBoard events](reference_run/tensorboard_logs)

| Historical evidence | Verified result |
|---|---|
| Split by original source ID | 155 train, 20 validation, 19 test, covering 194 distinct sources with zero pairwise overlap. Offline augmentation produced 930 training records. |
| Epoch history | 23 paired epochs. Best validation loss **2.2531 at epoch 13**. Final train loss **0.5458**, final validation loss **2.3801**. CSV and JSON agree to rounding. |
| Test operating point | 19 images, 26 pseudo-labels. Confidence 0.90, NMS 0.45 and match IoU 0.50. **6 TP, 7 FP, 20 FN**, precision **0.462**, recall **0.231**. |
| Ranked predictions | **mAP50 0.254**. Matching saved predictions by score to unmatched same-image boxes reproduces the counts above and the 101-point AP at IoU 0.50. |

The archived evaluation used a Tesla T4. A local CPU inference check strictly loaded the recovered architecture and matched the checkpoint anchors to the JSON anchors. [Source splits](reference_run/audit_data) · [Epoch CSV](reference_run/training_history.csv) · [Epoch JSON](data/training_metrics.json) · [Saved predictions](reference_run/evaluation/test_predictions_coco.json) · [Metrics CSV](reference_run/evaluation/evaluation_metrics.csv)

![Historical training and validation curves](reference_run/training_curves.png)

![Four historical pothole examples with Grounding DINO boxes on the left and detector predictions on the right](demo/pothole_comparison.png)

The figure shows four selected road scenes. The reported metrics cover all 19 historical test images, including the vehicle scenes omitted from this view.

## Phase 3 — Agentic RAG auditor

### Gemini embeddings and vector retrieval

Ingestion groups up to three annotations per image chunk and creates one document per epoch plus two summaries. The archived inputs yield **196 image chunks + 23 epochs + 2 summaries = 221 documents**. Gemini document embeddings are stored in the JSON-backed `PythonVectorStore`. The cache signature covers serialized text, metadata, the exact embedding model identifier and a format version. Fresh ingestion checkpoints batches of 50 and retries rate-limited calls. The saved index passed signature, document-content and vector checks offline: 221 vectors of dimension 3,072.

For a new question, Gemini embeds the query. The store normalizes vectors and ranks dot products by cosine similarity. The top five chunks go to LangChain’s `create_agent` with a Gemini chat model and six `StructuredTool` functions. The model selects tools and arguments. Python calculates dataset-wide results, and the agent cites files, object IDs or epochs. The CLI logs retrieved text, selected calls, responses and final answers. [Indexing and retrieval](ingestion.py) · [Agent and trace extraction](llm_auditor.py)

### Python auditing tools

| Tool | What it computes |
|---|---|
| `get_dataset_statistics` | Image, annotation, category and unique ID counts |
| `find_small_bounding_boxes` | Valid boxes below a fraction of their image area, with examples |
| `calculate_average_bbox_area` | Mean valid box area in square pixels |
| `find_invalid_bounding_boxes` | Geometry, reference and bbox-only stored-area violations |
| `find_unannotated_images` | Images without annotation records |
| `analyze_training_metrics` | Best epoch, final losses and a divergence heuristic |

### End-to-end evidence and two tool-calling demonstrations

| Recorded question | Model-selected function and arguments | Recorded answer, checked against local data |
|---|---|---|
| How many boxes occupy less than 0.5% of image area? Cite examples. | `find_small_bounding_boxes(relative_threshold=0.005)` | **32**. Examples include annotation 6 on image 3 and annotation 159 on image 120. [Full trace](demo/query1.json) |
| Does the training history suggest overfitting? Cite epochs. | `analyze_training_metrics()` | Validation rose from **2.2531** at epoch 13 to **2.3801** at epoch 23 while training loss fell to **0.5458**. This is a review flag. [Full trace](demo/query2.json) |

Each trace contains five chunks from the saved index, a call, its arguments, its tool response and final answer. Executing those arguments against the archived data reproduced both complete tool responses. The JSON files document earlier agent runs. They carry no independently authenticated provider receipt.

A separate five-photo integration run records nine Grounding DINO boxes, a disjoint 3/1/1 train/validation/test split and three validation losses of 4.2444, 4.2148 and 4.4040. Its two tool responses reproduce locally: one small box and best validation at epoch 2. The earlier project notes describe a 96×96 CPU run and a separate full-archive CPU smoke run. The retained five-photo evidence consists of the following records. [Sources](demo/fresh_run/sources.json) · [COCO](demo/fresh_run/annotations.json) · [Split IDs](demo/fresh_run/split.json) · [Losses](demo/fresh_run/training_metrics.json) · [Auditor traces](demo/fresh_run/audit_runs.jsonl)

## Installation and environment

Run commands from the project root. The existing Windows Python 3.11 environment matches all 81 exact pins. For a separate installation:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GOOGLE_API_KEY` locally for live queries (`GEMINI_API_KEY` is an alternative). The configured chat model is `gemini-3.5-flash-lite`. Set **`GEMINI_EMBEDDING_MODEL=gemini-embedding-2`** exactly as shown to reuse the archived cache. The implementation’s fallback spelling includes a `models/` prefix, which changes the signature. Queries, retrieved context and tool results are sent to Gemini during live use. Offline checks and saved traces require no key. [Pinned requirements](requirements.txt) · [Environment template](.env.example)

### Run the archived detector and offline checks

```powershell
python -m unittest discover -s tests -v
python collect_and_annotate.py --mode validate --root data
python inference.py --image data/images/pothole_hd_0002_3f1f5e5e.jpg
tensorboard --logdir reference_run/tensorboard_logs
```

All nine existing tests passed. On the named image, CPU inference using the default historical checkpoint returned `"detected_potholes": 0` and an empty detections list. For a checkout without archived photos, pass any locally available road photograph to `--image`. COCO file validation requires the matching archived images.

### Run the existing RAG auditor

```powershell
# Read existing demonstrations offline
Get-Content -Raw demo/query1.json
Get-Content -Raw demo/query2.json

# Live Gemini questions using only the saved document vectors
python app.py --cached-only --demo
python app.py --cached-only --question "How many potholes are annotated?"
python app.py --cached-only
```

`llm_auditor.py` implements the agent. `app.py` provides the interactive, single-question and two-scenario interfaces and appends live results to `outputs/audit_runs.jsonl`. The `--cached-only` option stops if the complete matching cache is unavailable. Restore the saved `vector_store/vectors.json` and matching configuration in that case.

### Future reproduction on a fresh collection

These commands collect new data, download foundation-model files as needed, train new weights and call Gemini for new document embeddings. Use a previously unused run directory and an activated, configured environment.

```powershell
python -m playwright install chromium
python collect_and_annotate.py --root runs/new/data --query "intitle:pothole road" --count 150
python collect_and_annotate.py --mode validate --root runs/new/data
python train.py --data runs/new/data --out runs/new/train --epochs 50
Copy-Item runs/new/train/training_metrics.json runs/new/data/training_metrics.json
python app.py --root runs/new --demo
tensorboard --logdir runs/new/train/tensorboard
```

### Artifact access and limitations

- The archived JPEGs total **370.7 MiB** and the Commons candidates **107.4 MiB**. Both local photo directories are excluded from Git. For the archived images, request authorized access to the Kaggle input `ayyanpasware/hd-imges-pothole` or the original archive. The CSV maps each source path to its expected filename in `data/images/`. Validate the recovered files before use. The archive’s COCO license list is empty. Redistribution rights for the photos and derived sample panels remain unverified. Restrict their distribution to authorized recipients until cleared. [Source mapping](reference_run/image_report.csv)
- For Commons candidates, the manifest links each file description page and original URL. It records provenance and hashes. A verified per-file author, license and attribution inventory is still needed for redistribution. Reviewers can obtain files directly from those pages under their individual terms. [Source manifest](demo/collection_manifest.json) · [Wikimedia reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)
- The historical checkpoint (**10.5 MiB**) and completed vector cache (**8.35 MiB**) are eligible for inclusion with the submission. For larger authorized image bundles, use private artifact storage or Git LFS with restricted access. The small public-facing demo records remain separate from generated work directories.
- At the selected threshold, 20 of 26 test objects were missed. Evaluation measures agreement with Grounding DINO pseudo-labels on 19 test images. Human-verified ground truth and broader independent evaluation would be needed to assess deployment performance. Small boxes and loss divergence are review signals. [Historical evaluation](reference_run/evaluation/evaluation_report.json)

## Assignment compliance checklist

| Required root file | Submission evidence |
|---|---|
| [collect_and_annotate.py](collect_and_annotate.py) | Playwright collection, zero-shot DINO annotation, COCO validation and separate 150-image manifest |
| [dataset.py](dataset.py) | Custom PyTorch dataset, OpenCV transforms and variable-length collator |
| [train.py](train.py) | Imports the custom detector, implements CIoU/focal loss, scheduler, checkpoints and TensorBoard |
| [llm_auditor.py](llm_auditor.py) | Retrieval, six callable tools and answer traces. Two demo queries run through `app.py --cached-only --demo`. |
| [requirements.txt](requirements.txt) | Exact versions matched against the local environment |
| [README.md](README.md) | Setup, architecture, verified outputs, artifact access and evaluation limitations |
