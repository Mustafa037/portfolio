# Mustafa Sarı | Bilgisayar Mühendisliği ve Yapay Zeka

Bilgisayar mühendisliği son sınıf öğrencisiyim. Yapay zeka alanında, ağırlıklı olarak bilgisayarlı görü, görüntü işleme ve derin öğrenme üzerine çalışıyorum.

**Araçlar:** Python · PyTorch · YOLO · OpenCV · LLM API'leri (Gemini) · FastAPI · Docker

[mustaf4sari@gmail.com](mailto:mustaf4sari@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mustafa-sar%C4%B1-2a0805286) · [GitHub](https://github.com/Mustafa037)

---

## Endüstriyel Yapay Zeka

Dataguess'teki uzun dönem yapay zeka mühendisliği stajımda üretim hatları için yaptığım bilgisayarlı görü çalışmaları.

### Pres Hattında Hata Tespiti
Sıcak pres hattından çıkan metal parçalardaki hataları tespit eden nesne tespiti modeli.

* **Görevim:** Veri etiketleme ve model eğitimine destek
* **Model:** YOLOv11 Nano · 1024×1024
* **Sonuç:** Precision 0.97 · Recall 0.97 · mAP50 0.98 · mAP50-95 0.72

<p align="center">
  <img src="https://github.com/user-attachments/assets/e59276ca-6cb8-4f8b-8f24-1d1975b9bc90" width="400">
  <img src="https://github.com/user-attachments/assets/49f4b088-e795-4668-a6cb-fa3cb7f001f1" width="400">
</p>
<p align="center"><sub>Gizlilik nedeniyle bulanıklaştırıldı</sub></p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/1d0a49b0-b3e0-4197-b206-f6783d020ca4" width="800">
</p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/acbb0c43-b896-4568-964a-eee540153cae" width="400">
</p>

### Çok Parçalı Temassız Ölçüm (POC)
Altı farklı parça tipinde (düz cam panel, sac parça, bükülmüş boru, döner parça, vida ve kablo demeti) teknik resim ölçülerini kamerayla, parçaya dokunmadan okuyup toleransla karşılaştıran ve OK/NOK sonucu veren bir ölçüm sistemi üzerine fizibilite çalışması. Her parça için ışık, kalibrasyon ve ölçüm yöntemini ayrı kurdum; canlı ölçüm paneli, müşteriye gösterilen ölçüm videoları ve otomatik rapor üretimini geliştirdim.

<p align="center">
  <img src="https://github.com/user-attachments/assets/e0d5e71d-9ff1-4a19-a53c-4031e3fb717c" width="800">
</p>
<p align="center"><sub>Örnekler, gizlilik nedeniyle bulanıklaştırıldı</sub></p>

**Yöntem:** Distorsiyon ve perspektif düzeltmesi · Parçanın kendisiyle ya da standart ölçülü bir kartla kalibrasyon · Alt-piksel kenar, RANSAC ve daire uydurma · Alttan aydınlatmalı siluet profili · Lab uzayında renk ve şerit tanıma · Kablo orta çizgisinden boy · Yanlış sonuç yerine "ölçülemedi" diyen tutarlılık denetimleri

**Sonuç:** Vida 6/6 ve kablo renkleri 9/9 doğru; panelde 13 ölçüden 12'si, döner parçada 10 ölçüden 6'sı tolerans içinde. Panelde ±0,02 mm, döner parçada tekrar çekimlerde 0,03 mm tekrarlanabilirlik. Tolerans dışı kalan ölçülerin nedenleri (parçanın yerleşimi, eğik bakış, yön etkisi) ayrıştırıldı; çözüm olarak sabit fikstür ve iki yönlü kalibrasyon önerildi.

<p align="center">
  <img src="https://github.com/user-attachments/assets/a02937d4-233f-4725-826b-00eaf381f12e" width="700">
</p>
<p align="center">
  <img src="https://github.com/user-attachments/assets/1c7b6cf1-6629-4b3e-8e5e-c757c39c7b2a" width="520">
  <img src="https://github.com/user-attachments/assets/3b7cfc0a-3997-4d23-a9a5-a097504e6218" width="340">
</p>
<p align="center"><sub>Temsili görseller: örnek kodun sentetik test sahnelerindeki çıktıları</sub></p>

**Teknolojiler:** Python · OpenCV · NumPy · Pillow · DepthAI · ffmpeg

### Diğer Saha Çalışmaları
Farklı üretim hatlarında hata tespiti ve varlık/yokluk kontrolü gibi POC ve saha çalışmaları. Bu işlerde görüntü toplama ve etiketlemeden modelin hattaki kamerada çalıştırılmasına kadar sürecin farklı adımlarında yer aldım.

<p align="center">
  <img src="https://github.com/user-attachments/assets/a5d0b827-291a-48be-b91a-60d23cac9a7c" width="260">
  <img src="https://github.com/user-attachments/assets/80fb73f6-128c-40fb-95bc-38439c72aa00" width="260">
  <img src="https://github.com/user-attachments/assets/ade6e7fc-26cf-41ce-b1be-c480e67ddb24" width="260">
</p>
<p align="center"><sub>POC ve saha çalışmalarından örnekler, gizlilik nedeniyle bulanıklaştırıldı</sub></p>

---

## Kişisel Projeler

### 1. Mutabık: Fiş OCR ve Mutabakat Sistemi
Fiş fotoğrafını yerel OCR ile okuyup sonucu Matrah + KDV = Toplam ve ödeme çapraz kontrolüyle doğrulayan uygulama; tutmayan fişleri nedeniyle birlikte "şüpheli" işaretliyor. İsteğe bağlı LLM katmanı (Gemini, Gemma 4) ürün satırlarını da çıkarıyor ve aynı kurallarla denetleniyor.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mustafa037/mutabik/main/docs/screenshots/mobil-akis.png" width="640">
</p>

* **Özellikler:** OpenCV ile ön işleme, PaddleOCR ile okuma, harcama paneli, mobil PWA ve LLM kalem çıkarımı sayfası.
* **Mühendislik:** FastAPI, disk önbellekli ve hız sınırlı LLM istemcisi, Docker Compose, 367 test ve GitHub Actions CI.
* **Sonuç:** CORD v2'nin 100 test fişinde (Endonezya fişleri) görselden LLM çıkarımı, değerlendirilebilen 93 fişin 91'ini doğru okudu (Toplam F1 %96,0, Kalem F1 %94,4). Yalnızca OCR metni verildiğinde kurallar, Gemma 4'ün 48 hatasının 40'ını yakaladı. Sentetik OCR testinde alan doğruluğu %96–100.
* **Teknolojiler:** Python, FastAPI, PaddleOCR, OpenCV, Gemini API, Gemma 4, SQLite, Streamlit, Docker
* [Kaynak Kodları](https://github.com/Mustafa037/mutabik) · [Ayrıntılı kıyas](https://github.com/Mustafa037/mutabik/blob/main/docs/CORD_KIYASI.md)


### 2. Otomatik Araç Plaka Tanıma Sistemi
YOLOv8 tabanlı iki aşamalı sistem: önce plaka bölgesi tespit edilip kırpılıyor, ardından ayrı bir model karakterleri tespit edip soldan sağa dizerek plaka metnini oluşturuyor.
* **Özellikler:** Plaka tespiti ve kırpma, klasik OCR yerine karakter bazlı nesne tespiti ile okuma, tek görselde birden fazla plaka desteği, tespit kutularıyla görselleştirilmiş sonuçlar.
* **Teknolojiler:** Python, YOLOv8, OpenCV, Streamlit, NumPy, Pillow
* [Kaynak Kodları](https://github.com/Mustafa037/number-plate-recognition-app) · [Canlı Demo](https://number-plate-recognition-app-6sv7vxpkfkpk6w3pkt692l.streamlit.app/)


### 3. Dermatoskopik Görüntülerle Deri Kanseri Sınıflandırması
Yapay Sinir Ağları dersi kapsamında 4 kişilik ekiple yaptığımız proje. ISIC 2018 veri setinde YOLOv8-Cls, EfficientNet (B0–B3), MobileNetV2 ve ResNet50 mimarilerini aynı eğitim koşullarında karşılaştırdık.
* **Sonuç:** En yüksek genel doğruluk YOLOv8-Cls ile %81.15, melanomda en yüksek recall EfficientNet-B0 ile %74.26.
* **Teknolojiler:** PyTorch, YOLOv8, Scikit-Learn
* [Kaynak Kodları ve Rapor](https://github.com/Mustafa037/skin-cancer-classification-deep-learning)


## Diğer Çalışmalar

* **Diyabet Risk Tahmini:** Pima veri setinde eksik veri iyileştirmesi ve öznitelik mühendisliği (Glukoz/İnsülin oranı, BMI/yaş grupları) ile Random Forest tabanlı risk tahmini yapan Streamlit uygulaması. [Kaynak Kodları](https://github.com/Mustafa037/Diabetes-risk-prediction-app-ML) · [Canlı Demo](https://diabetes-risk-prediction-app-ml-tkfrjp7u4vewzjcj9cjkfz.streamlit.app/)
* **Machine Learning Cookbook:** Keşifsel veri analizi, regresyon, SVM, Naive Bayes ve hiperparametre optimizasyonu çalışmalarımı içeren notebook havuzu. [Notebook Havuzu](https://github.com/Mustafa037/machine-learning-exercises)
