# Mustafa Sarı | Bilgisayar Mühendisliği ve Yapay Zeka

Bilgisayar mühendisliği son sınıf öğrencisiyim. Yapay zeka alanında, ağırlıklı olarak bilgisayarlı görü, görüntü işleme ve derin öğrenme üzerine çalışıyorum.

**Araçlar:** Python · PyTorch · YOLO · OpenCV · FastAPI · Docker

[mustaf4sari@gmail.com](mailto:mustaf4sari@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mustafa-sar%C4%B1-2a0805286) · [GitHub](https://github.com/Mustafa037)

---

## Endüstriyel Yapay Zeka

Dataguess'teki uzun dönem yapay zeka mühendisliği stajımda üretim hatları için bilgisayarlı görü çalışmaları yapıyorum. Şirket ve müşteri projeleri olduğu için ayrıntı, görsel ve kod paylaşmıyorum.

* **Hata tespiti:** Üretim hattındaki parçalarda hata tespiti için YOLO tabanlı nesne tespiti modellerinde veri etiketleme ve model eğitimi.
* **Temassız ölçüm (POC):** Farklı parça tiplerinde teknik resim ölçülerini kamerayla okuyup toleransla karşılaştıran bir ölçüm sistemi üzerine fizibilite çalışması: kalibrasyon, kenar ve geometri uydurma, ölçüm paneli ve raporlama.
* **Saha çalışmaları:** Hata tespiti ve varlık/yokluk kontrolü gibi POC'larda görüntü toplama, etiketleme ve modelin hattaki kamerada çalıştırılması.
* **Teknolojiler:** Python · YOLO · OpenCV · NumPy · DepthAI (Luxonis OAK)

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
