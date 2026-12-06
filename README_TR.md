# NoseMe

English: [README.md](README.md)

Telefonla çekilmiş üç fotoğraftan, kişiye özel ve dokulu bir 3D kafa. Burun milimetre ve derece cinsinden araçlarla
düzenlenir, öncesi ve sonrası karşılaştırılır. Marmara Bölgesi Yapay Zekâ Hackathonu (5-6 Aralık 2026) için
yapıldı.

Durum: geliştirme sürüyor. Aşağıdaki kurulum adımları iş kayıtları (issue) kapandıkça büyür.

## Buradan başlayın

1. `RULES.md` dosyasını okuyun. Bu repodaki her insan ve ajan için bağlayıcıdır.
2. `scripts/setup-hooks.sh` betiğini bir kez çalıştırın. `master` için yumuşak korumayı açar.
3. ML ortamını kurun (aşağıda Kurulum), sonra uygulamayı başlatın (aşağıda Uygulamayı çalıştırma).

## Kurulum

Python 3.12, uv ve güncel sürücülü bir NVIDIA GPU (CUDA 13.0 paketleri; RTX 5080 sm_120'dir).

1. uv'yi sudo olmadan kurun (sistemin pip'i dışarıdan yönetiliyor):

   ```bash
   python3 -m venv ~/.local/share/uv-bootstrap
   ~/.local/share/uv-bootstrap/bin/pip install uv==0.13.11
   ln -sf ~/.local/share/uv-bootstrap/bin/uv ~/.local/bin/uv
   ```

2. ML ortamını kurun. `uv sync --extra cu130` sanal ortam için yaklaşık 7 GB ister; dosyalar ortak uv
   önbelleğinden sabit bağlantıyla gelir, böylece her çalışma ağacı torch'u yeniden kopyalamaz. Yalnız CPU (CI):
   `uv sync --extra cpu`. İki seçenek birlikte kullanılamaz.

   ```bash
   uv sync --extra cu130
   ```

3. Giriş gerektirmeyen model dosyalarını indirin (yaklaşık 100 MB, sha256 ile denetlenir):

   ```bash
   scripts/fetch_assets.sh
   ```

4. FLAME'i elle yerleştirin. <https://flame.is.tue.mpg.de/> adresinde oturum açın, FLAME 2023'ü (Open sürümü)
   indirin ve `flame2023_Open.pkl` dosyasını `assets/flame/flame2023_Open.pkl` olarak kopyalayın. `assets/`
   Git dışındadır. Bir klasörü birkaç çalışma ağacı arasında paylaşmak için betik ve doktor için
   `NOSEME_ASSETS=/klasörün/yolu` ayarlayın.
5. FLAME'den yoğun nokta eşlemesini üretin (birkaç saniye sürer; gerçek boru hattının açılması için gereken
   `assets/flame/mediapipe_dense_embedding.npz` dosyasını yazar):

   ```bash
   uv run python scripts/build_mediapipe_embedding.py
   ```

   Bu dosya olmadan `warmup()` başarısız olur ve `/healthz` hiçbir zaman hazır duruma geçmez (#268).
6. Her şeyi denetleyin:

   ```bash
   uv run python -m noseme_ml.doctor --require-gpu
   ```

   torch, CUDA ve GPU bilgilerini yazar, GPU'da bir matris çarpımı ve bir `scatter_add` çalıştırır, MediaPipe
   ile OpenCV'yi denetler ve her model dosyasını nereden alınacağıyla birlikte OK ya da MISSING diye listeler.
   Eksik dosyalar denetimi başarısız saymaz.
7. Testler: `uv run pytest -q -m "not gpu and not assets"` (CI'ın çalıştırdığı). Yerelde ayrıca
   `uv run pytest -q -m "gpu or assets"` çalıştırın.
8. Yüz biçimi SMIRK'ten gelir, VGGT'nin yüzün 3D noktalarıyla inceltilir (ticari olmayan kullanım,
   `docs/LICENSES.md`). Dosyaları `assets/` içindeyse varsayılan olarak kullanılır; VGGT'nin dosyaları yoksa
   biçim yalnız SMIRK'ten, SMIRK'in dosyaları da yoksa nokta oturtmasından gelir. `NOSEME_SHAPE=fit`, `smirk` ya
   da `vggt` bu seçimi geçersiz kılar. Şunları elle yerleştirin: `assets/smirk/weights/SMIRK_em1.pt` (SMIRK
   README'sindeki Google Drive bağlantısı), `assets/flame/FLAME2020/generic_model.pkl` (FLAME sitesinden
   FLAME 2020) ve `assets/vggt/weights/model.safetensors` (Hugging Face'te `facebook/VGGT-1B`, yaklaşık 5 GB).
   VGGT'nin kodunu klonlayın ve `timm`'i ortamın ve `uv.lock`'un dışında, bunların yanına koyun:

   ```bash
   git clone https://github.com/facebookresearch/vggt assets/vggt/repo
   uv pip install --no-deps --target assets/smirk/pylib timm==0.9.16 huggingface_hub safetensors pyyaml
   uv pip install --no-deps --target assets/vggt/pylib einops
   ```

   VGGT bir CUDA GPU ister (GPU'da yaklaşık 3 GB daha). Doktor bu dosyaları listeler ve kullanılan yüz biçimi
   kaynağını yazar. Eksik olan ya da yüklenemeyen her şeyi boru hattı bir kez söyler ve aynı sırayla geri
   düşer. `report.json` kaynağı `versions.shape` alanında yazar.

## Nasıl çalışır

1. **Fotoğraflar.** Web uygulaması üç zorunlu fotoğraf (ön ve iki 45°) ile isteğe bağlı profilleri, ek
   fotoğrafları ve kısa bir videoyu alır. Her fotoğraf önce tarayıcıda (MediaPipe: tek yüz, açı, netlik), sonra
   sunucuda yeniden denetlenir (`docs/API.md`).
2. **Kafa biçimi.** Kafa bir FLAME ağıdır. SMIRK biçimini fotoğraflardan tahmin eder, VGGT'nin yüzün 3D
   noktaları onu inceltir (`docs/DECISIONS.md` satır 32, 33 ve 36); boyut irisden gelir (satır 34). 90° profil
   fotoğrafları varsa bir burun adımı, burnu gözlerin arasındaki kökten uca kadar fotoğraftaki profil çizgisine
   oturtur (satır 35). SMIRK'in ya da VGGT'nin dosyaları yoksa boru hattı nokta oturtmasına geri düşer.
3. **Doku.** Fotoğraflar kafanın UV haritasına izdüşürülür ve harmanlanır. Yüz bölütleme saçı, gözlüğü ve arka
   planı derinin dışında tutar. Fotoğrafların göstermediği yerler aynı kişinin benzer derisinden doldurulur
   (karar 26).
4. **Burun araçları.** Milimetre ve derece cinsinden 12 araç, ağırlıklı bir burun bölgesini hareket ettirir
   (`docs/ML_INTERFACE.md`, `docs/AESTHETICS.md`). Editör değişikliği canlı gösterir; karşılaştırma ekranı
   öncesini ve sonrasını, işaretli bir fark haritasını ve ölçüleri gösterir.
5. **Dışa aktarma.** `changes.json` ile birlikte GLB ya da OBJ kafa ve PNG ya da PDF olarak A4 bir "Pafta".

Her şey tek bir bilgisayarda çalışır. Hiçbir yüz fotoğrafı bu bilgisayardan çıkmaz (karar 6).

## Uygulamayı çalıştırma

Kurulumdan sonra:

```bash
cd web && npm ci && npm run vision && npm run build && cd ..
uv run python -m noseme_api
```

`http://<bilgisayarın adresi>:8000` adresini açın; aynı Wi-Fi'daki bir telefon da çalışır. API, derlenmiş web
uygulamasını `/` adresinde sunar. Web geliştirmek için `web/` içinde çalışan bir API'ye karşı `npm run dev`, ya da
API olmadan `npm run dev:mock` çalıştırın (`web/README.md`, `api/README.md`). Yüklemeler `data/` içinde durur ve
son değişikliklerinden 12 saat sonra silinir. Etkinliğin sonunda `uv run python -m noseme_api.purge` çalıştırın.

## Donanım

Tek bir dizüstü bilgisayarda geliştirildi ve sınandı: NVIDIA RTX 5080 Laptop GPU (16 GB), Linux, CUDA 13.0
paketleri. SMIRK ve VGGT yüklü API süreci GPU'da yaklaşık 6-7 GB bellek tutar (VGGT olmadan yaklaşık 4,5 GB).
Kod başka cihazlara taşınabilir kalır (karar 11). Yalnız CPU ile testler çalışır, ama demo için çok yavaştır.

## Modeller ve lisanslar

Her model, ağırlık ve veri setinin lisansı için `docs/LICENSES.md` dosyasına bakın.

**Bu proje ticari değildir.** Şu parçalar yalnız araştırma ya da ticari olmayan kullanıma izin verir:

- SMIRK'in tahmin ettiği FLAME 2020 (MPI). FLAME'den türetilen maskeler, şablon ve nokta eşlemesi de aynı
  şekilde ele alınır.
- FLAME 2020 ile eğitilmiş SMIRK ağırlıkları.
- VGGT-1B ağırlıkları (CC BY-NC 4.0). Erişimi onaya bağlı `VGGT-1B-Commercial` sürümü bu kısıtı kaldırır.
- CelebAMask-HQ ile eğitilmiş BiSeNet yüz bölütleme ağırlıkları.
- NoW doğrulama seti (MPI): yalnız biçim hatasını ölçmek için kullanıldı. Hiçbir zaman Git'te ya da üründe
  yer almaz.

Temel kafa modeli FLAME 2023 Open, CC-BY-4.0 lisanslıdır.

## Sınırlar

- **En büyük hata boyutta.** Bir fotoğraf setinde cetvel yoktur; kafanın boyutu irisden gelir ve yalnız kısmen
  doğrudur (`docs/EVAL.md`). Gerçek taramalarla ayarlanmış sabit bir düzeltme işe yaramadı ve kullanılmıyor
  (karar 34).
- **Ölçülmüş biçim hatası.** 3D taraması olan 18 gerçek kişide (NoW doğrulama seti), ölçekle hizalanmış ortanca
  taramadan ağa hata: nokta oturtmasında 1,24 mm, SMIRK'te 1,00 mm, kullanılan biçim olan SMIRK ile VGGT'de
  0,82 mm (kafanın kendi boyunda 1,52, 1,22 ve 1,10 mm). Sentetik kafalar bizi bir kez yanılttı: orada kazanan
  bir ayar gerçek taramalarda kazanmadı.
- **Doku.** Hiçbir fotoğrafın göstermediği yerler (çene altı, kulak arkası, saçın altındaki kafa derisi)
  doldurulur, görülmez. Saç, kafanın üzerinde bir yaklaşımdır; tel tel değildir.
- **Burun düzenlemeleri geometriktir.** Araçlar yüzeyi belirli miktarlarda hareket ettirir; bir ameliyat
  sonucunu ya da doku davranışını tahmin etmez. Estetik bantlar hedef değil, yol göstericidir (karar 30).

## Emeği geçenler

Mete Cakir ve TM yaptı. Kodlama yardımcıları: Claude Code (Anthropic). Son metin: takım belirleyecek.
