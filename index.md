# Mustafa Sarı | Bilgisayar Mühendisliği ve Yapay Zeka

Bilgisayar mühendisliği son sınıf öğrencisiyim. Yapay zeka alanında, ağırlıklı olarak bilgisayarlı görü, görüntü işleme ve derin öğrenme üzerine çalışıyorum.

**Araçlar:** Python · PyTorch · YOLO · OpenCV · FastAPI · Docker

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
  <img src="images/calismalar/press_etiket.jpg" width="400">
  <img src="images/calismalar/press_hat.jpg" width="400">
</p>
<p align="center"><sub>Gizlilik nedeniyle bulanıklaştırıldı</sub></p>
<p align="center">
  <img src="images/calismalar/press_egitim_sonuclari.jpg" width="800">
</p>
<p align="center">
  <img src="images/calismalar/press_confusion_matrix.jpg" width="400">
</p>

### Çok Parçalı Temassız Ölçüm (POC)
Altı farklı parça tipinde (düz cam panel, sac parça, bükülmüş boru, döner parça, vida ve kablo demeti) teknik resim ölçülerini kamerayla, parçaya dokunmadan okuyup toleransla karşılaştıran ve OK/NOK sonucu veren bir ölçüm sistemi üzerine fizibilite çalışması. Her parça için ışık, kalibrasyon ve ölçüm yöntemini ayrı kurdum; canlı ölçüm paneli, müşteriye gösterilen ölçüm videoları ve otomatik rapor üretimini geliştirdim.

<p align="center">
  <img src="images/calismalar/olcum_ornekler.jpg" width="800">
</p>
<p align="center"><sub>Örnekler, gizlilik nedeniyle bulanıklaştırıldı</sub></p>

**Yöntem:** Distorsiyon ve perspektif düzeltmesi · Parçanın kendisiyle ya da standart ölçülü bir kartla kalibrasyon · Alt-piksel kenar, RANSAC ve daire uydurma · Alttan aydınlatmalı siluet profili · Lab uzayında renk ve şerit tanıma · Kablo orta çizgisinden boy · Yanlış sonuç yerine "ölçülemedi" diyen tutarlılık denetimleri

**Sonuç:** Vida 6/6 ve kablo renkleri 9/9 doğru; panelde 13 ölçüden 12'si, döner parçada 10 ölçüden 6'sı tolerans içinde. Panelde ±0,02 mm, döner parçada tekrar çekimlerde 0,03 mm tekrarlanabilirlik. Tolerans dışı kalan ölçülerin nedenleri (parçanın yerleşimi, eğik bakış, yön etkisi) ayrıştırıldı; çözüm olarak sabit fikstür ve iki yönlü kalibrasyon önerildi.

<p align="center">
  <img src="projeler/temassiz-olcum/ornek_cikti/arayuz.jpg" width="700">
</p>
<p align="center">
  <img src="projeler/temassiz-olcum/ornek_cikti/panel.jpg" width="520">
  <img src="projeler/temassiz-olcum/ornek_cikti/kablo_renk.jpg" width="340">
</p>
<p align="center"><sub>Temsili görseller: örnek kodun sentetik test sahnelerindeki çıktıları</sub></p>

**Kod:** [Genelleştirilmiş örnek kodlar ve sentetik doğrulama](https://github.com/Mustafa037/portfolio/tree/main/projeler/temassiz-olcum). Geometrisi bilinen sentetik sahnelerde halka çapı ±0,01 mm, mil ölçüleri ±0,015 mm, kablo boyu ±0,3 mm hatayla ölçülüyor.

**Teknolojiler:** Python · OpenCV · NumPy · Pillow · DepthAI · ffmpeg

### Diğer Saha Çalışmaları
Farklı üretim hatlarında hata tespiti ve varlık/yokluk kontrolü gibi POC ve saha çalışmaları. Bu işlerde görüntü toplama ve etiketlemeden modelin hattaki kamerada çalıştırılmasına kadar sürecin farklı adımlarında yer aldım.

<p align="center">
  <img src="images/calismalar/poc_plastik_parca.jpg" width="260">
  <img src="images/calismalar/saha_etiket.jpg" width="260">
  <img src="images/calismalar/poc_elektronik_kart.jpg" width="260">
</p>
<p align="center"><sub>POC ve saha çalışmalarından örnekler, gizlilik nedeniyle bulanıklaştırıldı</sub></p>

---

## Kişisel Projeler

### 1. Mutabık: Fiş OCR ve Mutabakat Sistemi
Fiş fotoğrafını OCR ile okuyup sonucu Matrah + KDV = Toplam kuralıyla doğrulayan uçtan uca bir uygulama; tutmayan fişleri nedeniyle birlikte "şüpheli" işaretliyor. Ücretli API, bulut ya da GPU gerektirmeden yerelde çalışıyor.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mustafa037/mutabik/main/docs/screenshots/mobil-akis.png" width="640">
</p>

* **Özellikler:** OpenCV ile ön işleme, PaddleOCR ile okuma, ödeme çapraz kontrolü, harcama paneli ve telefondan çekim için mobil PWA.
* **Mühendislik:** FastAPI backend, Docker Compose ile tek komutla kurulum, 239 otomatik test ve GitHub Actions ile CI.
* **Sonuç:** Sentetik bozulmalı test setinde alan bazında %96–100 doğruluk, CPU'da fiş başına ortalama 2 sn.
* **Teknolojiler:** Python, FastAPI, PaddleOCR, OpenCV, SQLite, Streamlit, Docker
* [Kaynak Kodları](https://github.com/Mustafa037/mutabik)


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
