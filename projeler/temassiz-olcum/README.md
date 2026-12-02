# Kamerayla Temassız Ölçüm: Çok Parçalı POC

Endüstriyel bir fizibilite çalışmasında, farklı tipteki parçaların teknik resim ölçülerini kamerayla, parçaya dokunmadan okuyup toleransla karşılaştıran bir ölçüm sistemi geliştirdim. Altı parça tipi için ışığı, kalibrasyonu ve ölçüm yöntemini ayrı ayrı kurdum; canlı ölçüm arayüzü, müşteriye gösterilecek video kaydı ve otomatik rapor üretimini de hazırladım.

> **Gizlilik:** Bu klasörde müşteri verisi yoktur. Kodlar gerçek projedeki yöntemlerin genelleştirilmiş, yeniden yazılmış hâlidir; görüntüler ya kendi ürettiğim sentetik sahnelerdir ya da bulanıklaştırılmıştır. Parça adları, ölçüleri ve teknik resimler paylaşılmamıştır.

<p align="center">
  <img src="../../images/calismalar/olcum_ornekler.jpg" width="820"><br>
  <sub>Örnekler, gizlilik nedeniyle bulanıklaştırıldı</sub>
</p>

## Gerçek parçalarla yapılanlar

| Parça | Asıl zorluk | Çözüm | Sonuç |
|---|---|---|---|
| Düz cam panel | Kalibrasyon tahtası yok, perspektif | Parçanın kendi köşeleriyle kalibrasyon (homografi), alt-piksel kenar, baskı işaretlerine daire uydurma | 13 ölçüden 12'si tolerans içinde, ±0,02 mm tekrarlanabilirlik |
| Sac parça | İnce sac düz oturmuyor, parlak yüzey | Kalibre düzlem üstünde ölçüm, yükseklik farkı düzeltmesi, iki yönlü ölçüm | 33 ölçüden 25'i tolerans içinde; kalan farkların çoğu yerleşimden, fikstür önerildi |
| Bükülmüş boru | Düz yatmıyor | Uç, kenar ve braket tespiti | Aynı yerleşimde ~0,1 mm tekrar; uzun ölçüler için sabit fikstür gerektiği gösterildi |
| Döner parça (mil) | Parlak yüzey, eğik bakış, iki duruş | Alttan aydınlatmalı siluet, ışıklı zeminin eninden ölçek, duruşun otomatik tanınması | 10 ölçüden 6'sı tolerans içinde, iki çekimde 0,03 mm tekrar |
| Vida | Küçük parça, yakın odak sınırı | 0,03 mm/piksel çözünürlük, ekran ızgarasından kamera duruşu | 6 ölçünün 6'sı tolerans içinde |
| Kablo demeti | Renk ve boy kontrolü | Lab uzayında renk sınıflandırma, şerit tanıma, referans kartla ölçek ve eğim, orta çizgi boyu | 9 kablonun 9'u doğru renkte, boyda ~±1 mm |

Bunlara ek olarak: canlı ölçüm paneli (tarayıcıda, tek tuşla ölçüm), ekranın videoya kaydı ve kurgusu (hızlandırma, boş bekleme kesme, H.264 sıkıştırma), raporun koddan HTML/PDF olarak üretilmesi.

**Teknolojiler:** Python · OpenCV · NumPy · Pillow · DepthAI (Luxonis OAK-D Pro PoE, 12 MP) · ffmpeg

## Bu klasördeki kod

| Dosya | İçerik |
|---|---|
| [`olcum/kenar.py`](olcum/kenar.py) | Alt-piksel kenar (gradyan tepesi, parlamaya dayanıklı "ilk koyulaşma"), sağlam doğru uydurma, RANSAC |
| [`olcum/daire.py`](olcum/daire.py) | Parçanın kendisiyle kalibrasyon (köşeler → homografi), ışın profilleriyle halka noktaları, Kasa + Gauss-Newton daire uydurma |
| [`olcum/profil.py`](olcum/profil.py) | Döner parça: ışıklı zeminden ölçek, siluet, eksen, yarıçap profili, basamakların alt-piksel konumu, tutarlılık denetimleri |
| [`olcum/olcek.py`](olcum/olcek.py) | Boyutu bilinen bir karttan ölçek ve düzlem duruşu (IPPE), görüntüden düzleme izdüşüm, kartın içini maskeleme |
| [`olcum/kablo.py`](olcum/kablo.py) | Lab renk sınıflandırma, şeritli kablo tanıma, kablo takibi, iskelet → orta çizgi → boy |
| [`sentetik.py`](sentetik.py) | Gerçek parça yerine kullanılan sentetik sahneler: bilinen geometri, pinhole kamera, bulanıklık, gürültü, parlama |
| [`demo.py`](demo.py) | Dört ölçümü sentetik sahnelerde çalıştırır, hatayı gerçek değerle karşılaştırır (test olarak da çalışır) |
| [`canli_panel.py`](canli_panel.py) | Canlı ölçüm paneli: tarayıcıda canlı görüntü, ÖLÇ, ekranın MP4'e kaydı |

```
pip install -r requirements.txt
python demo.py                    # ölçümler + ornek_cikti/ görselleri, sınır aşılırsa çıkış kodu 1
python canli_panel.py --sentetik  # http://127.0.0.1:8780, kamera gerekmez
```

## Sentetik doğrulama

Gerçek görüntülerde "doğru" değer bilinmediği için yöntemleri, geometrisi bilinen sentetik sahnelerde sınadım. Sahneler milimetre cinsinden çizilip perspektif kameradan geçiriliyor; optik bulanıklık, sensör gürültüsü, düzensiz ışık ve parlak yüzey yansıması ekleniyor.

### 1. Düz panel: parçanın kendisiyle kalibrasyon ve halka çapları

<p align="center"><img src="ornek_cikti/panel.jpg" width="820"></p>

| Halka | Nominal | Gerçek | Ölçülen | Hata | Merkez hatası |
|---|---|---|---|---|---|
| A1 | Ø180 | 180,15 | 180,143 | −0,007 | 0,007 |
| A2 | Ø120 | 119,90 | 119,899 | −0,001 | 0,010 |
| B1 | Ø130 | 130,72 | 130,727 | +0,007 | 0,015 |
| C1 | Ø140 | 140,10 | 140,108 | +0,008 | 0,010 |
| C2 | Ø90 | 90,05 | 90,058 | +0,008 | 0,003 |

B1 halkası teknik resimden 0,72 mm büyük çizildi; sistem onu tolerans dışı (kırmızı) olarak yakalıyor.

### 2. Döner parça: parlak yüzeyde eksenel ölçüler

<p align="center"><img src="ornek_cikti/profil.jpg" width="640"></p>

| Ölçü | Gerçek (mm) | Ölçülen (mm) | Hata |
|---|---|---|---|
| L1 uç → düz yüzey sonu | 10,00 | 9,997 | −0,003 |
| L2 düz yüzey → kanal | 2,50 | 2,498 | −0,002 |
| L3 kanal genişliği | 1,20 | 1,215 | +0,015 |
| L4 uç → bilezik | 20,00 | 19,995 | −0,005 |
| L5 bilezik boyu | 4,00 | 4,001 | +0,001 |
| L6 kanal → gövde | 11,50 | 11,501 | +0,001 |
| Mil çapı | 5,00 | 4,999 | −0,001 |

Düz yüzeydeki parlamalar kenarı yer yer 0,45 mm içeride gösteriyor (üstteki açık çentikler). İlk denemede bu, üst kenar doğrusunu 5° saptırıp ölçüleri 0,1 mm kaydırdı; eksen RANSAC ile, basamaklar ise önce kaba profilden sonra yüzün kendisinde alt-piksel profillerle bulununca hata 0,015 mm'nin altına indi.

### 3. Kablo demeti: renk tanıma

<p align="center"><img src="ornek_cikti/kablo_renk.jpg" width="820"></p>

8 kablonun 8'i doğru renkte; şeritli "sarı/yeşil" ve "beyaz/mavi" ayrı tanınıyor. Gölge, açıklık değerine az ağırlık veren bir arka plan testiyle zeminde kalıyor.

### 4. Kablo boyu: referans karttan ölçek ve eğim

<p align="center"><img src="ornek_cikti/kablo_boy.jpg" width="640"></p>

| Kablo | Gerçek (mm) | Ölçülen (mm) | Hata |
|---|---|---|---|
| kırmızı | 190,58 | 190,32 | −0,25 |
| mavi | 198,04 | 198,13 | +0,09 |

Kamera masaya 4,8° eğik bakıyor; eğim ve ölçek yalnızca kartın dört köşesinden çıkıyor (köşe geri izdüşüm hatası 0,14 px). Kartın yüzü kaydedilmeden önce griye boyanıyor.

### Canlı ölçüm paneli

<p align="center"><img src="ornek_cikti/arayuz.jpg" width="820"></p>

Gerçek projede kullandığım panelin sadeleştirilmiş hâli; burada sentetik görüntüyle çalışıyor. Tarayıcıdaki görüntü ile kaydedilen video aynı karelerden oluşuyor; müşteriye gösterilecek canlı ölçüm videosu bu şekilde tek tuşla çekildi.

## Mühendislik notları

- **Ölçek referansı:** İlk denemede kablo boyunu bozuk parayla ölçeklemeye çalıştım; paranın yuvarlatılmış ve parlak kenarı çapı %2 büyük gösterdi. Dört köşesi keskin, kalınlığı 0,76 mm olan standart ölçülü bir karta geçince ölçek hatası %0,05'e indi.
- **Parlak metal:** Arkadan aydınlatmada yansıma kenarı yalnızca içeri kaydırabilir. Bu yüzden kenar dışarıdan gelen ilk koyulaşmada aranıyor, kısa çukurlar kayan maksimumla siliniyor, platolar üst yüzdelikten alınıyor.
- **Eğik bakış:** Kadrajın kenarına konan parçada, yüzlerin eğik görünmesi basamakları ~0,3 mm kaydırdı; parça ortaya konunca kayboldu. Kalıcı çözüm: parçayı merkezde tutan fikstür ya da telesentrik lens.
- **Yön etkisi:** Panel 180° çevrildiğinde bazı halka çapları 0,3–0,4 mm değişti; görüntünün iki yanında küçük bir ölçek farkı olduğunu gösterdi. İki yönlü kalibrasyon önerildi.
- **Yanlış rakam yerine "ölçülemedi":** Basamak sırası, kanal genişliği, çap gibi denetimler tutmazsa sistem sayı vermiyor, nedenini söylüyor.
- **Testin testi:** Sentetik panelde ilk sonuçlarda %0,1'lik sabit bir hata çıktı. Kaynağı ölçüm kodu değil, test görüntüsünü çizen OpenCV fonksiyonlarının yarım piksellik kaymasıydı; sahneler işaretli mesafe fonksiyonlarıyla yeniden çizilince hata 0,01 mm'nin altına indi.
