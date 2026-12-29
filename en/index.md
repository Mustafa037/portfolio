# Mustafa Sarı | Computer Engineering & AI

I'm a final-year computer engineering student and an AI engineering intern at Dataguess. I work on camera-based measurement and defect detection projects for production lines, and in my own projects I build applications that combine computer vision with large language models.

**Highlights:** ±0.02 mm non-contact measurement on glass panels · 0.98 mAP50 press-line defect detection · 96.0% total F1 extracting receipt line items with a VLM

**Tools:** Python · PyTorch · YOLO · OpenVINO · OpenCV · VLM / LLM (Gemini, Gemma) · FastAPI · Docker

[mustaf4sari@gmail.com](mailto:mustaf4sari@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mustafa-sar%C4%B1-2a0805286) · [GitHub](https://github.com/Mustafa037)

---

## Industrial AI

Computer vision work for production lines from my long-term AI engineering internship at Dataguess.

### Defect Detection on a Press Line
An object detection model that finds defects on metal parts coming off a hot press line.

* **My role:** Support with data labeling and model training
* **Model:** YOLOv11 Nano · 1024×1024
* **Results:** Precision 0.97 · Recall 0.97 · mAP50 0.98 · mAP50-95 0.72

<p align="center">
  <img src="https://github.com/user-attachments/assets/e59276ca-6cb8-4f8b-8f24-1d1975b9bc90" width="400">
  <img src="https://github.com/user-attachments/assets/49f4b088-e795-4668-a6cb-fa3cb7f001f1" width="400">
</p>
<p align="center"><sub>Blurred for confidentiality</sub></p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/1d0a49b0-b3e0-4197-b206-f6783d020ca4" width="800">
</p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/acbb0c43-b896-4568-964a-eee540153cae" width="400">
</p>

### Defect Detection on Black Edge Trim (POC)
A demo that detects small surface defects in live video while black edge trim is moved under the camera by hand.

* **My role:** End to end: image collection, labeling, model training and live camera tests
* **Data:** More than 500 images · Three defect classes: spot, scratch, surface damage
* **Model:** YOLOv11 Nano · 1024×1024
* **Results:** Precision 0.89 · Recall 0.87 · mAP50 0.91 · mAP50-95 0.44
* **Speed:** 13–17 FPS on a laptop CPU with OpenVINO
* **Process:** I collected more images of the defects the first model was weak on and retrained it; I set the confidence threshold based on false alarms in live trials.
* **Limitations:** Scratches are the weakest class. The validation images come from the same parts as the training images, and the model has not been tested on unseen parts yet.

<p align="center">
  <img src="../assets/kenarlik-hata-en.png" alt="Examples of a spot, a scratch and surface damage found by the model" width="800">
</p>
<p align="center"><sub>Model detections, blurred for confidentiality</sub></p>

**Technologies:** Python · YOLO · OpenVINO · OpenCV · DepthAI

### Multi-Part Non-Contact Measurement (POC)
A feasibility study for a system that reads drawing dimensions of six part types (flat glass panel, sheet metal part, bent tube, turned part, screw and cable harness) with a camera, without touching the part, checks them against tolerances and gives an OK/NOK result. I set up the lighting, calibration and measurement method for each part separately, and built a live measurement panel, the measurement videos shown to the customer and automatic report generation.

<p align="center">
  <img src="https://github.com/user-attachments/assets/e0d5e71d-9ff1-4a19-a53c-4031e3fb717c" width="800">
</p>
<p align="center"><sub>Examples, blurred for confidentiality</sub></p>

**Method:** Distortion and perspective correction · Calibration from the part itself or from a standard-size card · Sub-pixel edges, RANSAC and circle fitting · Backlit silhouette profiles · Color and stripe recognition in Lab space · Cable length from the centerline · Consistency checks that report "could not measure" instead of a wrong number

**Results:** Screws 6/6 and cable colors 9/9 correct; 12 of 13 dimensions on the panel and 6 of 10 on the turned part within tolerance. Repeatability of ±0.02 mm on the panel and 0.03 mm across repeated shots of the turned part. The causes of the out-of-tolerance dimensions (part placement, oblique viewing angle, orientation) were identified, and a fixed fixture and calibration in both orientations were recommended.

<p align="center">
  <img src="https://github.com/user-attachments/assets/a02937d4-233f-4725-826b-00eaf381f12e" width="700">
</p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/1c7b6cf1-6629-4b3e-8e5e-c757c39c7b2a" width="520">
  <img src="https://github.com/user-attachments/assets/3b7cfc0a-3997-4d23-a9a5-a097504e6218" width="340">
</p>
<p align="center"><sub>Representative images: outputs of the sample code on synthetic test scenes</sub></p>

**Technologies:** Python · OpenCV · NumPy · Pillow · DepthAI · ffmpeg

### Other Field Work
POC and field projects on different production lines, such as defect detection and presence/absence checks. I worked on different steps of the process, from collecting and labeling images to running the model on the camera on the line.

<p align="center">
  <img src="https://github.com/user-attachments/assets/a5d0b827-291a-48be-b91a-60d23cac9a7c" width="260">
  <img src="https://github.com/user-attachments/assets/80fb73f6-128c-40fb-95bc-38439c72aa00" width="260">
  <img src="https://github.com/user-attachments/assets/ade6e7fc-26cf-41ce-b1be-c480e67ddb24" width="260">
</p>
<p align="center"><sub>Examples from POC and field work, blurred for confidentiality</sub></p>

---

## Personal Projects

### 1. Mutabık: Receipt OCR and Reconciliation System
An application that reads a receipt photo with local OCR and verifies the result with Subtotal + VAT = Total and payment cross-checks; receipts that don't add up are flagged as "suspicious" together with the reason. An optional LLM layer (Gemini, Gemma 4) also extracts line items and checks them with the same rules.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mustafa037/mutabik/main/docs/screenshots/mobil-akis.png" width="640">
</p>

* **Features:** OpenCV preprocessing, PaddleOCR reading, spending dashboard, mobile PWA and an LLM line-item extraction page.
* **Engineering:** FastAPI, disk-cached and rate-limited LLM client, Docker Compose, 367 tests and GitHub Actions CI.
* **Results:** On the 100-receipt CORD v2 test split (Indonesian receipts), image-to-LLM extraction got 91 of the 93 judgeable receipts right (Totals F1 96.0%, Item F1 94.4%). With OCR text only, the rules caught 40 of the 48 wrong answers of Gemma 4. On a synthetic OCR test, field accuracy was 96–100%.
* **Technologies:** Python, FastAPI, PaddleOCR, OpenCV, Gemini API, Gemma 4, SQLite, Streamlit, Docker
* [Source Code](https://github.com/Mustafa037/mutabik) · [Detailed benchmark (Turkish)](https://github.com/Mustafa037/mutabik/blob/main/docs/CORD_KIYASI.md)


### 2. Automatic License Plate Recognition
A two-stage system based on YOLOv8n: the plate region is detected and cropped first, then a second model detects the characters and splits them into rows (two-row plates included) to build the plate text.
* **Results:** On 534 held-out images from an independent dataset, plate detection reaches 0.76 mAP50 (0.78 on its own validation set). The weak spot is small plates: recall is 0.89 for plates wider than 120 px and 0.20 for plates narrower than 80 px.
* **Optimization:** The first ONNX export was 1.8× slower than PyTorch because its fixed 640×640 input padded every frame to a square. With dynamic input shapes, CPU latency dropped from 99 ms to 82 ms with identical output on all 534 images.
* **Technologies:** Python, YOLOv8, ONNX Runtime, OpenCV, FastAPI, Docker, Streamlit
* [Source Code](https://github.com/Mustafa037/number-plate-recognition-app) · [Live Demo](https://number-plate-recognition-app-6sv7vxpkfkpk6w3pkt692l.streamlit.app/)


### 3. Skin Cancer Classification from Dermoscopic Images
A four-person team project for the Artificial Neural Networks course. On the ISIC 2018 dataset, we compared YOLOv8-Cls, EfficientNet (B0–B3), MobileNetV2 and ResNet50 under the same training conditions.
* **Results:** Best overall accuracy of 81.15% with YOLOv8-Cls; best melanoma recall of 74.27% with EfficientNet-B0.
* **Technologies:** PyTorch, YOLOv8, Scikit-Learn
* [Source Code and Report](https://github.com/Mustafa037/skin-cancer-classification-deep-learning)
