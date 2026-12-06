# Sunum

`Hackathon_3D_Burun_Sunum_Sablonu.pptx`: organizatörün takım sunum şablonu. 5 dakika, 7 içerik slaytı; ilk slayt kullanım notu, sunumdan önce silinir. Her slaytın konuşmacı notunda ne söyleneceği yazıyor. Puanlar: A benzerlik 40, B araçlar 30, C karşılaştırma 20, D sunum ve teknik derinlik 10.

`NoseMe_sunum_ornek.pptx`: şablonun bu taslakla doldurulmuş örneği. Kullanım slaytı çıkarıldı, süre etiketleri prova için duruyor. Doldurulan alanlar düz metin, açık kalanlar (takım adları, Kişi 1 süresi, Kişi 1 fotoğrafları ve modelleri, en çok süren adım, kendi eğittiğimiz model, iletişim) yeşil kesik çizgili kutuda.

Aşağıdakiler slayt slayt fikir taslağı. Sayılar `docs/DECISIONS.md`, `docs/EVAL.md` ve `docs/LICENSES.md`'den. Köşeli parantezler hâlâ açık. Gönüllü fotoğrafları ve Kişi 1 görüntüleri bu dosyaya ve repoya hiç girmez; slayta sunumdan hemen önce, yerelde konur.

## 1. Kapak (15 sn)

- Tek cümle: **"Telefonla çekilmiş birkaç fotoğraftan, saniyeler içinde, ten dokulu ve burnu milimetreyle düzenlenebilen 3D kafa. Fotoğraflar bilgisayardan çıkmaz."**
- Kişi 1 süresi: ekran kaydından okunur (yükleme anı → düzenlenebilir model). Hesaplama, iki profil fotoğrafıyla, kafa başına yaklaşık 9 sn (RTX 5080 Laptop).
- Fikir: kapakta Kişi 1'in döner modeli yerine sade marka; model ilk kez 3. slaytta görünsün.

## 2. Çözümümüz nasıl çalışıyor (45 sn)

| Adım | Ne |
|---|---|
| 1 Girdi | 3 zorunlu fotoğraf (ön, sağ ve sol 45°), önerilen 2 profil (90°), istenirse ek fotoğraf ve video kareleri (en fazla 12, açılara yayılmış) |
| 2 Hizalama | MediaPipe Face Landmarker, 468 nokta; FLAME'e kendi yoğun eşlememiz |
| 3 3D şekil | SMIRK (tek fotoğraftan FLAME) + VGGT (fotoğraflardan geometri) ile inceltme; boyu iris belirler; 90° profillerle burun profili |
| 4 Ten dokusu | Fotoğraflardan dokuya pişirme, BiSeNet ile yüz bölütleme; görünmeyen yerler kişinin kendi derisinden dolar (saç, kulak, çene altı) |
| 5 Burun araçları | 6 temel + 6 ek araç; FLAME burun bölgesinde ağırlıklı deformasyon, mm ve derece |
| 6 Dışa aktarma | Dokulu GLB ya da OBJ + doku, değişiklik JSON'u |

- **Neden bu yol** (jürinin en çok sorduğu): ölçerek seçtik. 18 kişilik NoW gerçek taramalarında yüz hatası (ölçek düzeltilmiş / gerçek boy, mm): yalnız nokta oturtma 1,24 / 1,52 → SMIRK 1,00 / 1,22 → **SMIRK + VGGT 0,82 / 1,16**. MICA da denendi: biçimde aynı, boyda daha iyi, ama alınmadı (DECISIONS 36). VGGT tek başına 1,31.
- **Bizim eklediklerimiz**: yoğun nokta eşlemesi, çok açılı oturtma, profil burun aşaması, doku ve saç, araçlar, arayüz.
- **Kendi eğittiğimiz model**: [ML'e sor] Varsayılanda yok; test sırasında kişiye özel eğitim yok.

## 3. Kişi 1: fotoğraf ve model yan yana (45 sn, 40 puan)

- Modeli her fotoğrafın **kendi kamerasından** çizelim: oturtma her fotoğrafın kamerasını zaten buluyor. Açı, kırpma ve odak birebir aynı olur, jüri farkı yalnız modelde görür.
- Dördüncü kare: sağ profil (90°), burnun en iyi oturduğu açı.
- Kusuru biz söyleyelim: [ör. kulağın arkası tek ton; saç]. Not: kusuru önce görmek puan getirir.

## 4. Canlı demo (90 sn, 30 + 20 puan)

- 2-3 aracı iyi gösterelim: **Burun sırtı kemeri**, **Burun ucu kalkıklığı**, **Burun ucu çıkıklığı**. Her araç kamerayı kendi açısına çevirir (kemer ve uç profilden, genişlik önden, kanat tabanı alttan).
- Öncesi / sonrası: aynı kamerayla yan yana ve kaydırmalı, 6 standart görünüm, basamaklı fark haritası.
- Artı: **İyileştir** (Kadın / Erkek / Genel bant, 8 ölçüm, kaç ölçümün bantta olduğu), A4 rapor sayfası, dışa aktarma.
- Yedek: aynı akışın ekran kaydı ikinci sekmede.

## 5. Hız ve donanım (30 sn)

- Çalıştığı yer: kendi bilgisayarımız, bulut yok.
- Donanım: NVIDIA RTX 5080 Laptop GPU, 16 GB. [CPU, RAM]
- Süre: Kişi 1 [ekran kaydından]; hesaplama yaklaşık 9 sn (profillerle), profilsiz yaklaşık 1,5-3 sn.
- En çok süren adım: [ML'den: aşama süreleri `report.json` `stages` içinde].
- Video: evet, fotoğraflarla birlikte; en faydalı kareler seçilir.

## 6. Sınırlar, lisanslar, kişisel veri (30 sn)

- Çözemediklerimiz: [ör. kulağın arkası ve dış kenarı tek ton], [ör. profil fotoğrafı yoksa burun ucu daha az doğru], [ör. saç].
- Lisans tablosu README ile aynı: FLAME 2023 Open (CC-BY-4.0, ticari evet), FLAME 2020 ve türevleri (MPI, hayır), SMIRK ağırlıkları (hayır), VGGT-1B (CC BY-NC, hayır), BiSeNet (CelebAMask-HQ, hayır), MediaPipe (Apache-2.0, evet), three.js (MIT, evet). NoW yalnız ölçüm için, üründe yok.
- Kişisel veri: her şey bu bilgisayarda işlenir, hiçbir bulut modeli yüz görmez (DECISIONS 6). "Verilerimi sil" ile hemen, en geç 12 saatte kendiliğinden silinir.

## 7. Kapanış (15 sn)

- Daha fazla süremiz olsa: 1) kulak ve saç dokusu, 2) ticari kullanıma açık sürüm (VGGT-1B-Commercial, yalnız FLAME 2023), 3) [ör. burnu tek başına öğrenen bir model / telefonda canlı çekim].
- Repo: github.com/itsmete/NoseMe

## Jüri soruları için hazırlık

- **mm değerini nasıl doğruladınız**: araçlar milimetreyi modelin kendi ölçüsüyle verir (tools.json); şekil hatası 18 gerçek taramada ölçüldü; 60 sentetik kafada uç çıkıklığı hatası (EVAL.md).
- **En çok süre nerede**: [aşama süreleri].
- **Kendiniz ne eklediniz**: yukarıdaki liste.
- **Yüz fotoğraflarını nasıl korudunuz**: yerel işlem, silme, repoya ve buluta hiç girmedi.
