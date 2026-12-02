# Mustafa Sarı | Computer Engineering & AI

I'm a final-year computer engineering student working in AI, mainly on computer vision, image processing and deep learning.

**Tools:** Python · PyTorch · YOLO · OpenCV · FastAPI · Docker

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
  <img src="../images/calismalar/press_etiket.jpg" width="400">
  <img src="../images/calismalar/press_hat.jpg" width="400">
</p>
<p align="center"><sub>Blurred for confidentiality</sub></p>
<p align="center">
  <img src="../images/calismalar/press_egitim_sonuclari.jpg" width="800">
</p>
<p align="center">
  <img src="../images/calismalar/press_confusion_matrix.jpg" width="400">
</p>

### Multi-Part Non-Contact Measurement (POC)
A feasibility study for a system that reads drawing dimensions of six part types (flat glass panel, sheet metal part, bent tube, turned part, screw and cable harness) with a camera, without touching the part, checks them against tolerances and gives an OK/NOK result. I set up the lighting, calibration and measurement method for each part separately, and built a live measurement panel, the measurement videos shown to the customer and automatic report generation.

<p align="center">
  <img src="../images/calismalar/olcum_ornekler.jpg" width="800">
</p>
<p align="center"><sub>Examples, blurred for confidentiality</sub></p>

**Method:** Distortion and perspective correction · Calibration from the part itself or from a standard-size card · Sub-pixel edges, RANSAC and circle fitting · Backlit silhouette profiles · Color and stripe recognition in Lab space · Cable length from the centerline · Consistency checks that report "could not measure" instead of a wrong number

**Results:** Screws 6/6 and cable colors 9/9 correct; 12 of 13 dimensions on the panel and 6 of 10 on the turned part within tolerance. Repeatability of ±0.02 mm on the panel and 0.03 mm across repeated shots of the turned part. The causes of the out-of-tolerance dimensions (part placement, oblique viewing angle, orientation) were identified, and a fixed fixture and calibration in both orientations were recommended.

<p align="center">
  <img src="../projeler/temassiz-olcum/ornek_cikti/arayuz.jpg" width="700">
</p>
<p align="center">
  <img src="../projeler/temassiz-olcum/ornek_cikti/panel.jpg" width="520">
  <img src="../projeler/temassiz-olcum/ornek_cikti/kablo_renk.jpg" width="340">
</p>
<p align="center"><sub>Representative images: outputs of the sample code on synthetic test scenes</sub></p>

**Code:** [Generalized sample code and synthetic validation](https://github.com/Mustafa037/portfolio/tree/main/projeler/temassiz-olcum) (documentation in Turkish). On synthetic scenes with known geometry, ring diameters are measured within ±0.01 mm, shaft dimensions within ±0.015 mm and cable length within ±0.3 mm.

**Technologies:** Python · OpenCV · NumPy · Pillow · DepthAI · ffmpeg

### Other Field Work
POC and field projects on different production lines, such as defect detection and presence/absence checks. I worked on different steps of the process, from collecting and labeling images to running the model on the camera on the line.

<p align="center">
  <img src="../images/calismalar/poc_plastik_parca.jpg" width="260">
  <img src="../images/calismalar/saha_etiket.jpg" width="260">
  <img src="../images/calismalar/poc_elektronik_kart.jpg" width="260">
</p>
<p align="center"><sub>Examples from POC and field work, blurred for confidentiality</sub></p>

---

## Personal Projects

### 1. Mutabık: Receipt OCR and Reconciliation System
An end-to-end application that reads a receipt photo with OCR and verifies the result with the rule Subtotal + VAT = Total; receipts that don't add up are flagged as "suspicious" together with the reason. It runs locally, without a paid API, cloud or GPU.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mustafa037/mutabik/main/docs/screenshots/mobil-akis.png" width="640">
</p>

* **Features:** OpenCV preprocessing, PaddleOCR reading, payment cross-check, spending dashboard and a mobile PWA for capturing receipts with a phone.
* **Engineering:** FastAPI backend, one-command setup with Docker Compose, 239 automated tests and CI with GitHub Actions.
* **Results:** 96–100% field-level accuracy on a synthetic test set with image distortions, about 2 s per receipt on CPU.
* **Technologies:** Python, FastAPI, PaddleOCR, OpenCV, SQLite, Streamlit, Docker
* [Source Code](https://github.com/Mustafa037/mutabik)


### 2. Automatic License Plate Recognition
A two-stage system based on YOLOv8: the plate region is detected and cropped first, then a second model detects the characters and orders them left to right to build the plate text.
* **Features:** Plate detection and cropping, reading by character-level object detection instead of classic OCR, multiple plates per image, results visualized with detection boxes.
* **Technologies:** Python, YOLOv8, OpenCV, Streamlit, NumPy, Pillow
* [Source Code](https://github.com/Mustafa037/number-plate-recognition-app) · [Live Demo](https://number-plate-recognition-app-6sv7vxpkfkpk6w3pkt692l.streamlit.app/)


### 3. Skin Cancer Classification from Dermoscopic Images
A four-person team project for the Artificial Neural Networks course. On the ISIC 2018 dataset, we compared YOLOv8-Cls, EfficientNet (B0–B3), MobileNetV2 and ResNet50 under the same training conditions.
* **Results:** Best overall accuracy of 81.15% with YOLOv8-Cls; best melanoma recall of 74.26% with EfficientNet-B0.
* **Technologies:** PyTorch, YOLOv8, Scikit-Learn
* [Source Code and Report](https://github.com/Mustafa037/skin-cancer-classification-deep-learning)


## Other Work

* **Diabetes Risk Prediction:** A Streamlit app that predicts diabetes risk with Random Forest on the Pima dataset, with missing-value handling and feature engineering (glucose/insulin ratio, BMI and age groups). [Source Code](https://github.com/Mustafa037/Diabetes-risk-prediction-app-ML) · [Live Demo](https://diabetes-risk-prediction-app-ml-tkfrjp7u4vewzjcj9cjkfz.streamlit.app/)
* **Machine Learning Cookbook:** A collection of notebooks on exploratory data analysis, regression, SVM, Naive Bayes and hyperparameter optimization. [Notebooks](https://github.com/Mustafa037/machine-learning-exercises)
