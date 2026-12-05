// All UI text in one place (docs/DECISIONS.md row 10). Turkish. Messages from the API are shown as they come.
import type { Slot, Stage } from "./types";

// Stage names for the list on the progress screen. The line under the bar is the API's own `message`.
export const stageText: Record<Stage, string> = {
  qc: "Fotoğraf kontrolü",
  landmarks: "Yüz noktaları",
  fit: "Kafa modeli",
  nose: "Burun",
  texture: "Ten dokusu",
  tools: "Burun araçları",
  export: "Kayıt",
};

export const slotText: Record<Slot, { label: string; hint: string }> = {
  front: { label: "Önden", hint: "Kameraya düz bakın." },
  right45: { label: "Sağ çapraz", hint: "Başınızı sola çevirin, sağ yanağınız görünsün (45°)." },
  left45: { label: "Sol çapraz", hint: "Başınızı sağa çevirin, sol yanağınız görünsün (45°)." },
  right90: { label: "Sağ profil", hint: "Tam yandan, sağ tarafınız (90°)." },
  left90: { label: "Sol profil", hint: "Tam yandan, sol tarafınız (90°)." },
  video: { label: "Video", hint: "Başınızı yavaşça sağdan sola çevirin." },
};

export const t = {
  title: "NoseMe",
  tagline: "Üç fotoğraftan kişiye özel 3B baş modeli",
  privacy: "Fotoğraflarınız yalnızca bu bilgisayarda işlenir, hiçbir yere gönderilmez.",
  connecting: "Sunucuya bağlanılıyor…",
  required: "Zorunlu fotoğraflar",
  optional: "İsteğe bağlı (sonucu iyileştirir)",
  pick: "Fotoğraf seç",
  pickVideo: "Video seç",
  replace: "Değiştir",
  remove: "Kaldır",
  uploading: "Yükleniyor…",
  checking: "Kontrol ediliyor…",
  ok: "Uygun",
  start: "Modeli oluştur",
  startHint: "Üç zorunlu fotoğrafı yükleyin ve kırmızı uyarıları düzeltin.",
  deleteAll: "Verilerimi sil",
  deleteConfirm: "Bütün fotoğraflarınız ve model silinsin mi?",
  deleted: "Verileriniz silindi.",
  tooBigPhoto: (mb: number, max: number) =>
    `Fotoğraf ${mb} MB, en fazla ${max} MB olabilir. Küçültüp yükleyelim mi?`,
  tooBigVideo: (sec: number, mb: number, maxSec: number, maxMb: number) =>
    `Video ${sec > 0 ? `${sec} sn, ` : ""}${mb} MB. En fazla ${maxSec} sn ve ${maxMb} MB olabilir. İlk ${maxSec} saniyesini kesip yükleyelim mi?`,
  compress: "Küçült ve yükle",
  compressVideo: "Sıkıştır ve yükle",
  bigVideo: (mb: number, maxMb: number) => `Video ${mb} MB, en fazla ${maxMb} MB olabilir. Süresini koruyarak sıkıştıralım mı?`,
  working: (what: string, done: number, total: number) => `${what} ${done} / ${total} sn. Bu sekmeyi açık tutun.`,
  compressingVideo: "Video sıkıştırılıyor…",
  clippingVideo: "Video kesiliyor…",
  clip: "Kes ve yükle",
  cancel: "Vazgeç",
  compressing: "Küçültülüyor…",
  compressFailed: "Bu fotoğraf tarayıcıda küçültülemedi. Daha küçük bir fotoğraf seçin.",
  clipUnsupported: "Bu tarayıcı videoyu kesemiyor. Daha kısa bir video seçin ya da videosuz devam edin; video isteğe bağlı.",
  clipFailed: "Bu video tarayıcıda kesilemedi. Daha kısa bir video seçin ya da videosuz devam edin; video isteğe bağlı.",
  wrongType: (types: string) => `Bu dosya türü desteklenmiyor. ${types} yükleyin.`,
  progressTitle: "Modeliniz hazırlanıyor",
  elapsed: (s: string) => `Geçen süre: ${s}`,
  failedTitle: "Model hazırlanamadı",
  retry: "Fotoğraflara dön",
  tryAgain: "Tekrar dene",
  doneTitle: "Model hazır.",
  openEditor: "Düzenleyiciye geç",
  networkError: "Sunucuya ulaşılamadı. Bağlantınızı kontrol edin.",
  unexpectedError: "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.",
};
