# 12. DinoDental vs. Bitemark (Yoonha Eo et al.) Benchmark

## 12.1 Overview & Motivation

The **Bite2Text / Bitemark** model (Yoonha Eo et al., ODIN 2026) employs a monolithic `w_yolo11m.pt` instance segmentation architecture trained on five intraoral views pooled together. In contrast, **DinoDental** introduces a decoupled, perspective-specialized pipeline:

![Bite2Text Multimodal Intraoral Dataset Samples](assets/papers/bite2text_fig1_multimodal_samples.png)

1. **Multi-View Classifier (EfficientNet-B3)**: Automatically classifies perspective and routes to the view-specific model.
2. **View-Specific YOLO26m Detectors**:
   - **Frontal View**: 32 FDI classes (full permanent dentition).
   - **Upper Occlusal View**: 16 maxillary FDI classes (`18..11, 21..28`).
   - **Lower Occlusal View**: 16 mandibular FDI classes (`48..41, 31..38`).
3. **Sub-Millimeter Instance Segmentation**: Untrained SAM 2.1 Tiny (`sam2.1_t.pt`) / MobileSAM prompted by YOLO bounding boxes.
4. **Anatomical Post-Processing**: Sequence-aware midline swap and clinical deduplication rules (`post_0.15_0.15_iou_off`).

![Bite2Text IOS-Qwen Multimodal Foundation Architecture](assets/papers/bite2text_fig4_ios_qwen_architecture.png)

To ensure a rigorous, completely fair comparison under identical clinical test conditions, both architectures were evaluated on **300 held-out patient test images** ($N=100$ frontal, $N=100$ upper occlusal, $N=100$ lower occlusal) with zero patient leakage, evaluating the **24 overlapping permanent tooth FDI classes** supported by Bitemark:
- Maxillary teeth: `16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26`
- Mandibular teeth: `46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36`

---

## 12.2 Strict FDI-24 Benchmark Results (300 Test Images, $N=100$ Per View)

Evaluated under strict Hungarian bipartite matching requiring exact anatomical FDI number alignment:

| View | Model / Architecture | Input Imgsz | Conf Thr | Strict FDI-24 Mean DSC | Strict FDI-24 Median DSC | Strict FDI-24 F1 | Matched Mean DSC | Agnostic Mean DSC | Latency (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** ($N=100$) | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **0.15** | **`0.9731`** | **`0.9876`** | **`0.9854`** | **`0.9852`** | **`0.9826`** | 2640.4 |
| Upper Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.20 | `0.8463` | `0.8853` | `0.8700` | `0.9375` | `0.9036` | 144.9 |
| Upper Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.15 | `0.8472` | `0.8853` | `0.8679` | `0.9367` | `0.9059` | 144.9 |
| Upper Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 1024 | 0.15 | `0.8199` | `0.8137` | `0.8513` | `0.9291` | `0.8743` | 145.3 |
| **Lower Occlusal** ($N=100$) | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **0.15** | **`0.9576`** | **`0.9848`** | **`0.9623`** | **`0.9824`** | **`0.9695`** | 2507.6 |
| Lower Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.20 | `0.7739` | `0.7990` | `0.8117` | `0.9183` | `0.8617` | 134.1 |
| Lower Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.15 | `0.7739` | `0.7990` | `0.8110` | `0.9174` | `0.8617` | 134.1 |
| Lower Occlusal ($N=100$) | Bitemark (YOLO11m-seg) | 1024 | 0.15 | `0.7782` | `0.8049` | `0.8032` | `0.9299` | `0.8668` | 148.6 |
| **Frontal View** ($N=100$) | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **0.15** | **`0.9244`** | **`0.9653`** | **`0.9247`** | **`0.9523`** | **`0.9535`** | 4587.5 |
| Frontal View ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.20 | `0.6027` | `0.6325` | `0.7516` | `0.9341` | `0.6412` | 192.1 |
| Frontal View ($N=100$) | Bitemark (YOLO11m-seg) | 768 | 0.15 | `0.6037` | `0.6328` | `0.7510` | `0.9324` | `0.6431` | 192.1 |
| Frontal View ($N=100$) | Bitemark (YOLO11m-seg) | 1024 | 0.15 | `0.6107` | `0.6385` | `0.7523` | `0.9406` | `0.6530` | 185.5 |

---

## 12.3 Key Findings & Analysis

1. **Massive Margin on Strict FDI Segmentation Accuracy**:
   - **Upper Occlusal**: DinoDental leads with **`0.9731`** vs. Bitemark's `0.8472` (**$+12.6\%$ absolute gain**, Median **`0.9876`** vs `0.8853`).
   - **Lower Occlusal**: DinoDental achieves **`0.9576`** vs. Bitemark's `0.7782` (**$+17.9\%$ absolute gain**, Median **`0.9848`** vs `0.8049`).
   - **Frontal View**: DinoDental achieves **`0.9244`** vs. Bitemark's `0.6107` (**$+31.4\%$ absolute gain**, Median **`0.9653`** vs `0.6385`).

2. **Why Monolithic Pooling Struggles on Frontal Views**:
   Bitemark was trained with all views pooled into one 24-class model. In frontal photographs, posterior molars (`16, 26, 36, 46`) are largely obscured or angled away, while anterior incisors dominate. Bitemark under-predicts or conflates labels due to lack of perspective priors, dropping recall to **`63.3%`** (1430 TP out of 2259 ground truth teeth). DinoDental's specialized 32-class frontal model detects **2123 TP** (**`94.0%` recall**).

3. **Sub-Millimeter Edge Quality with SAM 2.1 Tiny**:
   Even when Bitemark successfully detects and classifies a tooth (`Matched Mean DSC`), DinoDental's box-prompted SAM 2.1 Tiny delivers sharper marginal boundaries:
   - Upper Matched DSC: **`0.9852`** vs `0.9375`
   - Lower Matched DSC: **`0.9824`** vs `0.9299`
   - Front Matched DSC: **`0.9523`** vs `0.9406`

4. **Perspective Routing vs. Monolithic Inference**:
   Pairing an EfficientNet-B3 view classifier (latency $<15\text{ ms}$) with three specialized models completely eliminates cross-view interference, ensuring optimal FDI taxonomies for each photographic view.
