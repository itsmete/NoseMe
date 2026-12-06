// All UI text in one place (docs/DECISIONS.md row 10). Turkish. Messages from the API are shown as they come.
import type { DropReason } from "./analysis/drop";
import type { Slot } from "./types";

/** A view name inside a sentence, lower case the Turkish way: "Kameraya ön açısıyla bakın", not "Ön". */
export const midSentence = (label: string) => label.toLocaleLowerCase("tr-TR");

export const slotText: Record<Slot, { label: string; hint: string }> = { // web/design/strings.tr.json upload.slots
  front: { label: "Ön", hint: "Yüz kameraya dönük" },
  right45: { label: "Sağ çapraz", hint: "Sağ yanak görünür, yaklaşık 45°" },
  left45: { label: "Sol çapraz", hint: "Sol yanak görünür, yaklaşık 45°" },
  right90: { label: "Sağ profil", hint: "Tam yandan, 90°" },
  left90: { label: "Sol profil", hint: "Tam yandan, 90°" },
  video: { label: "Kısa video", hint: "5 ile 10 sn, baş sağdan sola döner" },
};

export const t = {
  title: "NoseMe",
  // Upload screen, web/design/strings.tr.json upload.*
  uploadTitle: "Üç fotoğraf yükleyin",
  uploadLead: "Önden ve iki yandan çekilmiş üç fotoğraf yeter. Profil fotoğrafları ve kısa bir video sonucu iyileştirir.",
  usable: "Kullanılabilir",
  notOk: "Uygun değil",
  tipsTitle: "İyi bir çekim için",
  tips: ["Gün ışığı ya da eşit, yumuşak ışık", "Nötr ifade, ağız kapalı", "Alın açık, gözlük yok",
    "Yüz kadrajın büyük kısmını kaplasın", "Telefon göz hizasında"],
  // The limits as chips (web/design/strings.tr.json upload.limits, #183).
  limitPhoto: "Fotoğraf",
  limitVideo: "Video",
  maxSize: (mb: number) => `Maks ${mb} MB`,
  maxLen: (s: number) => `Maks ${s} sn`,
  missing: (done: number, total: number) => `${done}/${total} zorunlu fotoğraf`,
  fix: "Kırmızı işaretli fotoğrafı değiştirin",
  ready: "Hazır. Fotoğraflar tamam.", // no time promise (DECISIONS row 22, design #226)
  connecting: "Sunucuya bağlanılıyor…",
  required: "Zorunlu",
  optional: "İsteğe bağlı",
  optionalLead: "Hazır pozlar, kısa bir video ya da her açıdan istediğiniz kadar fotoğraf. Açılarını ölçer, en farklı açıları modelde kullanırız.",
  suggested: "Hazır poz", // on an empty profile tile (#331)
  pick: "Fotoğraf seç",
  pickVideo: "Video seç",
  replace: "Değiştir",
  remove: "Kaldır",
  uploading: "Yükleniyor",
  checking: "Kontrol ediliyor",
  ok: "Uygun",
  start: "Modeli oluştur",
  // Step by step, the upload screen's default view (strings.tr.json upload.guided, drafts/upload.html).
  guided: {
    step: (n: number, total: number) => `${n} / ${total}`,
    titles: { front: "Önden bir fotoğraf", right45: "Sağ çaprazdan bir fotoğraf", left45: "Sol çaprazdan bir fotoğraf",
      right90: "Sağ profilden bir fotoğraf", left90: "Sol profilden bir fotoğraf" } as Record<string, string>,
    optional: "isteğe bağlı",
    skip: "Atla",
    profileWhy: "Zorunlu değil, ama burnun profilini çok daha doğru yapar. Çekmek istemezseniz atlayabilirsiniz.",
    askCam: "Kamerayı açalım mı?",
    openCam: "Kamerayı aç",
    fromFolder: "Klasörden seç",
    next: "Sonraki",
    readyTitle: "Fotoğraflar hazır",
    // While a 90° profile is empty (DECISIONS 35): the side that is missing, or both.
    noProfile: { both: "Profil yok: burun profili daha az doğru olur.", right90: "Sağ profil yok: burun profili daha az doğru olur.",
      left90: "Sol profil yok: burun profili daha az doğru olur." },
    readyLead: "Modeli şimdi oluşturabilir ya da isteğe bağlı fotoğraf ekleyebilirsiniz.",
    more: "Daha fazlasını ekle",
    oneByOne: "Teker teker bak",
    stepByStep: "Adım adım ekle",
    help: "Nasıl çekilir?",
    back: "Geri",
    video: "Videodan al",
    videoHint: "Ya da başınızı sağdan sola yavaşça çevirdiğiniz kısa bir video seçin; pozları videodan biz buluruz.",
    or: "Ya da",
    videoCard: "Başınızı sağdan sola yavaşça çevirdiğiniz kısa bir video. Pozları videodan biz buluruz.",
    frame: "Kare seç",
    camOff: "Kamerayı kapat",
    camDenied: "Bu tarayıcı kameraya erişemiyor. Klasörden seçebilirsiniz.",
  },
  deleteAll: "Verilerimi sil",
  deleteConfirm: "Fotoğraflar, model ve tüm değişiklikler silinecek. Bu geri alınamaz.",
  deleteDo: "Sil",
  // The deleted state after "Verilerimi sil" (strings.tr.json states.deleted, #731 c).
  deletedState: { title: "Verileriniz silindi", text: "Fotoğraflar, model ve tüm değişiklikler bu bilgisayardan silindi.", action: "Yeniden başla" },
  // Full-screen states (strings.tr.json states, web/design/drafts/states.html).
  states: {
    notFound: { title: "Kayıt bulunamadı", text: "Silinmiş ya da süresi dolmuş olabilir. Fotoğraflar en geç 12 saat sonra kendiliğinden silinir.", action: "Baştan başla" },
    queueFull: { title: "Sistem şu an dolu", text: "Önünüzde bekleyen modeller var. Yer açılınca kendiliğinden başlar, bu sayfayı açık tutun.", waiting: "Yer bekleniyor", action: "Şimdi dene" },
    offline: { title: "Bağlantı koptu", text: "Sunucuya ulaşılamıyor. Bağlantı gelince kaldığınız yerden devam edersiniz, hiçbir şey kaybolmaz.", waiting: "Bağlantı bekleniyor", action: "Tekrar dene" },
    loadFailed: { title: "Model açılamadı", text: "Dosya eksik ya da bozuk olabilir. Modeli yeniden oluşturabilirsiniz.", action: "Modeli yeniden oluştur" },
    deleted: { title: "Verileriniz silindi", text: "Fotoğraflar, model ve tüm değişiklikler bu bilgisayardan silindi.", action: "Yeniden başla" },
  },
  tooBigPhoto: (mb: string) => `Bu fotoğraf ${mb} MB. Yüklemeden önce küçültelim mi?`,
  tooBigVideo: (sec: number, size: string, maxSec: number, maxMb: number) =>
    `Video ${sec > 0 ? `${sec} sn, ` : ""}${size}. En fazla ${maxSec} sn ve ${maxMb} MB olabilir. İlk ${maxSec} saniyesini kesip yükleyelim mi?`,
  // Too large or too long: a line on the tile and the "Yönet" menu (upload.* in strings.tr.json, #183).
  tooLargeLabel: "Çok büyük",
  tooLongLabel: "Çok uzun",
  tooLargeShort: (mb: string, max: number) => `${mb} MB. Sınır ${max} MB.`,
  tooLongShort: (sec: number, max: number) => `${sec} sn. Sınır ${max} sn.`,
  tooLongVideo: (sec: number, max: number) => `Bu video ${sec} sn. İlk ${max} saniyesini kullanalım mı?`,
  manage: "Yönet",
  shrinkNote: (mb: number) => `${mb} MB altına iner. Yüz ayrıntısı korunur.`, // main's review on #190: true for any result
  clipNote: (max: number) => `Videonun ilk ${max} saniyesi kullanılır.`,
  chooseOther: "Başka fotoğraf seç",
  chooseOtherVideo: "Başka video seç",
  chooseOtherNote: "Bu dosya yüklenmez.",
  removeNote: "Bu alan boş kalır.",
  compress: "Küçült ve yükle",
  compressVideo: "Sıkıştır ve yükle",
  bigVideo: (mb: string) => `Bu video ${mb} MB. Süresini koruyarak sıkıştıralım mı?`,
  // The work in the browser and its failure (upload.work, upload.notSent in strings.tr.json, #199).
  work: { shrink: "Küçültülüyor", compress: "Video sıkıştırılıyor", clip: "Video kırpılıyor" },
  workProgress: (done: number, total: number) => `${done} / ${total} sn · Bu sekmeyi açık tutun.`,
  notSent: "Yüklenmedi",
  compressNote: "Süre korunur, görüntü biraz küçülür.",
  clip: "Kırp ve yükle",
  cancel: "Vazgeç",
  compressFailed: "Bu fotoğraf tarayıcıda küçültülemedi. Daha küçük bir fotoğraf seçin.",
  compressVideoFailed: "Bu video tarayıcıda sıkıştırılamadı. Daha küçük bir video seçin ya da videosuz devam edin; video isteğe bağlı.",
  clipUnsupported: "Bu tarayıcı videoyu kırpamıyor. Daha kısa bir video seçin ya da videosuz devam edin; video isteğe bağlı.",
  clipFailed: "Bu video tarayıcıda kırpılamadı. Daha kısa bir video seçin ya da videosuz devam edin; video isteğe bağlı.",
  wrongType: (types: string) => `Bu dosya türü desteklenmiyor. ${types} yükleyin.`,
  progressTitle: "Model hazırlanıyor",
  modelReady: "Model hazır", // processing.done without the period, as the #184 draft shows it
  keepOpen: "Bu sayfayı kapatmayın. Hazır olunca model açılır.",
  opening: "Model açılıyor", // handoff.opening: the line once done, before the editor opens by itself (#245)
  // Home (web/design/strings.tr.json "home")
  home: {
    "title": "Ameliyattan önce, kendi yüzünüzde görün.",
    "lead": "Telefonla çekilmiş üç fotoğraftan, ten dokusuyla size ait 3B bir kafa oluşur. Burnu milimetreyle düzenleyin, öncesini ve sonrasını aynı açılardan karşılaştırın.",
    "start": "Başla",
    "facts": [
      { "value": "3", "label": "fotoğraf yeter" },
      { "value": "3B", "label": "ten dokusuyla model" },
      { "value": "0,1 mm", "label": "hassas düzenleme" },
    ],
    "how": "Nasıl çalışır",
    "steps": [
      {
        "title": "Üç fotoğraf çekin",
        "text": "Önden ve iki yandan, telefonla, gün ışığında. Profil fotoğrafları burnu iyileştirir; ek fotoğraf ve kısa video isteğe bağlı.",
        "tags": ["Ön", "Sağ çapraz", "Sol çapraz"]
      },
      {
        "title": "Size ait 3B model",
        "text": "Yüzünüzün biçimi ve ten dokusu fotoğraflardan size ait bir 3B kafaya dönüşür. Model bu bilgisayarda oluşur."
      },
      {
        "title": "Düzenleyin, karşılaştırın",
        "text": "Kemer, uç, kanatlar: her araç milimetre ya da derece ile. Öncesi ve sonrası aynı açıdan, ölçüm çizgileri ve fark haritasıyla."
      }
    ],
    "howTitle": "Üç adımda, kendi yüzünüzde.",
    "demoTool": "Burun sırtı kemeri",
    "notes": [
      {
        "title": "Bu bir simülasyondur",
        "text": "Model ameliyat sonucunun tahmini değildir; şişlik ve iyileşme modelde yoktur. Gördüklerinizi cerrahınızla konuşun."
      },
      {
        "title": "Fotoğraflarınız bu bilgisayarda kalır",
        "text": "Hiçbir fotoğraf ya da model internete gönderilmez. İşiniz bitince tek tıkla silinir, en geç 12 saat sonra kendiliğinden silinir."
      }
    ],
    "closing": "Kendi yüzünüzde görün."
  },
  steps: { photos: "Fotoğraflar", model: "Model", edit: "Düzenle", compare: "Karşılaştır" },
  failedTitle: "Model hazırlanamadı",
  retry: "Fotoğraflara dön",
  queuedLine: (n: number) => `Sırada bekliyor. Sıranız: ${n}.`,
  tryAgain: "Tekrar dene",
  theme: { toDark: "Koyu tema", toLight: "Açık tema" },
  presetsTitle: "Hazır stiller",
  presets: { straight: "Düz sırt", lifted: "Kalkık uç", refined: "İnce uç", smaller: "Küçük burun" },
  noWebgl: "Bu tarayıcı 3B modeli gösteremiyor. WebGL açık bir tarayıcıda (Chrome, Edge ya da Safari) açın.",
  editorTitle: "Burnunuzu düzenleyin",
  modelLoadFailed: "Model açılamadı. Lütfen tekrar deneyin.",
  undo: "Geri al",
  // Tool panel (#139, web/design/drafts/tool-panel.html), from strings.tr.json "editor" and "tools".
  toolsTitle: "Burun araçları",
  // İyileştir (DECISIONS row 30, strings.tr.json editor.improve*).
  improve: "İyileştir",
  improveLead: "Araçları en az değişiklikle seçtiğiniz aralığa getirir, burun sırtını düzleştirir.",
  improveBand: (lo: number, hi: number) => `Nazolabial açı ${lo}–${hi}°`,
  improveGeneral: "Cinsiyetten bağımsız aralıklar",
  coreTools: "Temel araçlar",
  extraTools: "Ek araçlar",
  resetAll: "Tümünü sıfırla",
  resetOne: "Sıfırla",
  idealBand: (n: number, total: number) => `Ölçüler bu aralıkta en iyi (${n} / ${total})`,
  peek: "Orijinal görüntü",
  origLine: "Orijinal çizgi",
  peekHint: "Basılı tutun, orijinal burun görünür.",
  toCompare: "Karşılaştır",
  // The verbs follow the "Positive value means" column of docs/ML_INTERFACE.md section 5 (#26); if a sign flips, flip its two labels.
  toolEnds: {
    dorsal_hump: { min: "Azalt", max: "Artır" },
    tip_projection: { min: "Geri çek", max: "Öne çıkar" },
    tip_rotation: { min: "İndir", max: "Kaldır" },
    tip_width: { min: "İncelt", max: "Genişlet" },
    alar_base_width: { min: "Daralt", max: "Genişlet" },
    dorsum_width: { min: "Daralt", max: "Genişlet" },
    radix_height: { min: "Alçalt", max: "Yükselt" },
    nose_length: { min: "Kısalt", max: "Uzat" },
    columella_show: { min: "Gizle", max: "Göster" },
    alar_flare: { min: "Kapat", max: "Aç" },
    deviation_fix: { min: "Azalt", max: "Düzelt" },
    supratip_break: { min: "Azalt", max: "Derinleştir" },
  } as Record<string, { min: string; max: string }>,
  views: "Standart görünümler",
  sheetTitle: "Pafta: orijinal ve sonrası",
  sheetNoChanges: "Değişiklik yok.",
  sheetPageTitle: "Orijinal ve sonrası", // strings.tr.json sheet.*
  sheetCase: "Vaka",
  sheetDate: "Tarih",
  sheetChanges: "Değişiklikler",
  sheetMeasures: "Ölçümler",
  sheetIdeal: "İdeal", // the measure table's column over the ideal range
  sheetCaveat: "İdeal aralıklar yaşa, cinsiyete ve kökene göre değişir.",
  sheetFooter: "NoseMe görsel simülasyonudur, ameliyat sonucunun tahmini değildir. Ölçümler modelden alınmıştır.",
  diffMap: "Fark haritası", // strings.tr.json compare.diffMap
  diffLegend: "Değişim, mm",
  diffIn: "İçeri", // DECISIONS row 21: the sign of the change (compare.diffIn / diffOut, #216)
  diffOut: "Dışarı",
  exportTitle: "Dışa aktar",
  sheetButton: "Pafta indir",
  // The Pafta page (strings.tr.json sheet, app.back; drafts/sheet.html, #367).
  sheetPage: { back: "Geri dön", rendering: "Görünümler çiziliyor", print: "Yazdır", pdf: "PDF olarak kaydet" },
  toolsChanged: (n: number) => `${n} araç değişti`,
  // The export sheet (strings.tr.json export, drafts/compare.html openSheet, #367).
  exportSheet: {
    glb: "GLB", glbHint: "Tek dosya, dokusu içinde. Çoğu 3B görüntüleyici açar.",
    obj: "OBJ ve doku", objHint: "Model, malzeme ve doku ayrı dosyalarda.",
    contains: "İçinde", changesFile: "Değişiklik listesi (JSON)", changesNone: "Değişiklik yok. Yalnız model iner.",
    download: "İndir", noCopy: "Dosya bu bilgisayara iner. Sunucu bir kopya tutmaz.",
    sheetTitle: "Pafta", sheetHint: "6 görünümün orijinali ve sonrası tek sayfada", png: "PNG", pdf: "PDF",
  },
  exportHint: "Düzenlenmemiş model dokusuyla birlikte ve yaptığınız değişikliklerin listesi bir zip dosyasında iner.",
  exporting: "Dosya hazırlanıyor…",
  exported: "İndirme başladı.",
  compare: "Orijinal ve sonrası",
  sideBySide: "Yan yana",
  curtainMode: "Perde",
  before: "Orijinal",
  after: "Sonrası",
  curtain: "Perde çizgisi: solda orijinal, sağda sonrası",
  toolsEmpty: "Bu model için burun aracı yok. Modeli yine de döndürüp inceleyebilirsiniz.",
  toolsMismatch: "Burun araçları bu modele uymuyor, bu yüzden kapalı. Modeli yine de döndürüp inceleyebilirsiniz.",
  // Several photos at once and the wrong-slot suggestion (upload.many, upload.relocate in strings.tr.json, #196).
  moveAsk: (to: string) => `Bu fotoğraf ${midSentence(to)} gibi görünüyor. Oraya taşıyalım mı?`,
  swapAsk: (to: string) => `Bu fotoğraf ${midSentence(to)} gibi görünüyor. İki fotoğrafın yerini değiştirelim mi?`,
  move: "Taşı",
  swap: "Yer değiştir",
  keep: "Olduğu gibi kalsın",
  moving: "Taşınıyor",
  dropTitle: "Birden çok fotoğrafınız mı var? Hepsini buraya bırakın, yerlerini baş açısına göre önerelim.",
  dropHere: "Bırakın, yerlerini biz önerelim",
  dropTitleN: (n: number) => `${n} fotoğraf incelendi`,
  dropLead: "Her fotoğrafı baş açısına göre bir alana koyduk. Değiştirmek için alanı seçin.",
  dropSkip: "Yüklenmesin",
  dropAngle: (slot: string, deg: number) => `${slot} · ${deg}°`,
  dropSkippedTitle: "Yerleştirilemedi",
  pickMany: "Fotoğrafları seç",
  dropReading: "Fotoğraflar inceleniyor",
  dropConfirm: (n: number) => `Yerleştir ve yükle (${n})`,
  dropNone: "Hiçbir fotoğraf bir alana yerleştirilemedi.",
  dropReason: {
    duplicate: "Aynı dosya iki kez seçildi.",
    notPhoto: "Fotoğraf değil.",
    unreadable: "Bu tarayıcı fotoğrafı okuyamadı. Tek tek yükleyin.",
    noModel: "Açılar bu bilgisayarda okunamadı. Fotoğrafları tek tek yükleyin.",
    noFace: "Yüz bulunamadı. Tam profilse profil alanına tek tek yükleyin.",
    unsure: "Baş açısı hiçbir alana net uymuyor. Tek tek yükleyin.",
    taken: "O alanda zaten fotoğraf var.",
    sharper: "Aynı açıdan daha net bir fotoğraf var.",
  } satisfies Record<DropReason, string>,
  fromVideo: "Videodan kare seç", // strings.tr.json assist.*
  fromVideoTitle: (slot: string) => `Videodan kare seç: ${slot}`,
  fromVideoLead: (slot: string) => `Videoda ${midSentence(slot)} açısına en yakın kare seçildi. Kaydırarak başka bir kare seçebilirsiniz.`,
  frameAngle: (deg: number, target: number) => `Baş açısı ${deg}°, hedef ${target}°`,
  frameScrub: "Videodaki kare", // the frame slider's name for screen readers (#388)
  videoStays: "Video olduğu gibi yüklenir, bu kare ayrıca eklenir.",
  netLost: "Bağlantı koptu",
  netLostText: "Fotoğraf yüklenemedi. Dosya sizde duruyor, tekrar deneyebilirsiniz.",
  netLostRemoveText: "Fotoğraf kaldırılamadı. Sunucuda duruyor, tekrar deneyebilirsiniz.",
  searching: "Videoda kare aranıyor",
  searchCount: (n: number, total: number) => `${n} / ${total} kare okundu`,
  useFrame: "Bu kareyi kullan",
  noFrameTitle: "Uygun kare yok",
  noFrame: (slot: string) => `Videoda ${midSentence(slot)} açısına uyan net bir kare bulunamadı. Bir fotoğraf seçin.`,
  videoUnreadableTitle: "Video açılamadı",
  videoUnreadable: "Video bu tarayıcıda açılamadı. Bir fotoğraf seçin.",
  takePhoto: "Fotoğraf çek", // strings.tr.json upload.takePhoto
  camSteady: "Kıpırdamadan durun, görüntü bulanık.",
  camProfile: "Yavaşça tam yana dönün. Yüz okunamasa da “Çek”e basabilirsiniz.", // assist.guide.profile (#355)
  camHold: "Böyle kalın.",
  camNoFace: "Yüzünüz görünmüyor. Kameraya dönün ve biraz yaklaşın.", // assist.guide.noFace: the camera in the card
  useShot: "Kullan",
  retake: "Yeniden çek",
  camDenied: "Bu tarayıcı kameraya erişemiyor. Dosyadan seçebilirsiniz.",
  // Capture guide, web/design/strings.tr.json capture.* (retake, use and cancel are above).
  capShot: (n: number, total: number) => `${n} / ${total}`,
  capGuides: { front: "Telefona düz bakın. Yüzünüz çerçeveyi doldursun.",
    right45: "Başınızı yavaşça sola çevirin, sağ yanağınız görünsün.",
    left45: "Başınızı yavaşça sağa çevirin, sol yanağınız görünsün.",
    right90: "Başınızı tam sola çevirin, sağ yanınız görünsün.",
    left90: "Başınızı tam sağa çevirin, sol yanınız görünsün.",
    extra: "Başınızı biraz çevirin, sonra çekin. Her açı işe yarar." } as Record<string, string>,
  capViews: { front: "Ön", right45: "Sağ 45°", left45: "Sol 45°" } as Record<string, string>, // strings.tr.json views
  capLight: "Işık eşit",
  capCenter: "Yüz ortada",
  capAngle: (now: string, target: number) => `Açı ${now}°, hedef ${target}°`,
  capOtherSide: (target: number) => `Diğer yöne dönün, hedef ${target}°`,
  capOne: "Tek kişi", // capture.checks.oneFace
  capAnyAngle: "Her açı olur", // capture.checks.anyAngle: an extra takes any angle
  capFullProfile: "Tam profil", // capture.checks.fullProfile: said, never failed (design #342)
  // The guide line says the one thing to do next (TM's phone test, 6 Dec).
  tipOne: "Karede yalnız siz olun.",
  tipDark: "Daha aydınlık bir yere geçin.",
  tipBright: "Çok parlak, biraz gölgeye geçin.",
  tipCloser: "Ekrana biraz yaklaşın.",
  tipMove: (side: "sola" | "sağa") => `Biraz ${side} kayın.`,
  tipTurn: (side: "sola" | "sağa") => `Başınızı biraz daha ${side} çevirin.`,
  tipOtherSide: (side: "sola" | "sağa") => `Diğer yöne, ${side} dönün.`,
  tipFullProfile: "Tam profildesiniz. Sabit durun ve “Çek”e basın.",
  capShutter: "Çek",
  capGallery: "Galeriden seç",
  capCamera: "Kamera görüntüsü",
  networkError: "Sunucuya ulaşılamadı. Bağlantınızı kontrol edin.",
  unexpectedError: "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.",
  // Aesthetic analysis (#110), word for word from web/design/strings.tr.json "analysis" and "compare".
  analysisTitle: "Estetik analiz",
  inRange: (total: number, n: number) => `${total} ölçümden ${n} tanesi ideal aralıkta`,
  band: "Aralık",
  bands: { general: "Genel", female: "Kadın", male: "Erkek" },
  beforeCount: (n: number) => `Orijinal ${n}`,
  ideal: (range: string) => `İdeal ${range}`,
  caveatShort: "Aralıklar kişiye göre değişir. Bu bir simülasyondur.", // under the compare panel (#186)
  measures: {
    nasofrontal: "Alın-burun açısı", nasolabial: "Burun-dudak açısı", nasofacial: "Burun-yüz açısı",
    nasomental: "Burun-çene açısı", goode: "Goode oranı", eline: "E çizgisi, üst dudak",
    chin: "Çene, sıfır meridyeni", alarIntercanthal: "Kanat genişliği / göz arası",
  },
  measureNotes: {
    overRotated: "Burun ucu fazla kalkık görünebilir.",
    overProjected: "Burun ucu fazla çıkık görünebilir.",
    lowRadix: "Burun kökü fazla alçak görünebilir.",
  },
  rawTitle: "Ölçüler",
  rawMeasures: { tipProjection: "Burun ucu çıkıklığı", noseLength: "Burun uzunluğu", alarBase: "Kanat tabanı genişliği" },
  noChange: "Henüz değişiklik yok. Düzenleme ekranında bir araç kullanın.",
  backToEdit: "Düzenlemeye dön",
  measureLines: "Ölçüm çizgileri",
  balance: "Profil dengesi",
  // Extra photos from any angle (DECISIONS row 25, upload.extras in strings.tr.json, #249).
  extras: {
    title: "Ek fotoğraflar",
    lead: "Her açıdan, istediğiniz kadar. Açılarını ölçer, en farklı açıları modelde kullanırız.", // at most 12 views (DECISIONS row 29)
    count: (n: number) => `${n} ek fotoğraf`,
    add: "Fotoğraf ekle",
    addHint: "Her açı işe yarar. Birden çok seçebilirsiniz.",
    measuring: "Açı ölçülüyor",
    front: "Önden",
    right: (d: number) => `Yaklaşık ${d}° sağ`,
    left: (d: number) => `Yaklaşık ${d}° sol`,
    below: "Alttan",
    belowHint: "Alttan, burun deliklerini gösteren bir fotoğraf burnun alt şeklini iyileştirebilir.",
    noFace: "Yüz bulunamadı",
    noAngle: "Açı ölçülemedi",
    duplicate: "Neredeyse aynısı var",
    unused: "Bu fotoğraf modelde kullanılmaz.",
    removeOne: (name: string) => `Kaldır: ${name}`,
    asExtra: "Ek fotoğraf",
    video: "Videonun net karelerinden açısı farklı olanları da kullanırız.",
    camTitle: "Ek fotoğraflar",
    camLead: "Başınızı biraz çevirin, sonra çekin. Her açı işe yarar.",
    camDone: "Gerekli fotoğraflar tamam. İsterseniz başka açılardan da çekin.",
    camCount: (n: number) => `${n} ek`,
    finish: "Bitti",
  },
};
