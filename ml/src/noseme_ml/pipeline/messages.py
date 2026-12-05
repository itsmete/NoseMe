"""Plain Turkish messages of ``ReconstructionError``, safe to show to the user. All of them live here."""

# Keys are the stages, in the order of docs/ML_INTERFACE.md section 2.
STAGE_FAILED = {
    "qc": "Fotoğraflar kontrol edilemedi. Lütfen yeniden deneyin.",
    "landmarks": "Fotoğraflardaki yüz noktaları bulunamadı. Lütfen yeniden deneyin.",
    "fit": "Baş modeli fotoğraflara oturtulamadı. Lütfen fotoğrafları yeniden çekip deneyin.",
    "nose": "Burun bölgesi hazırlanamadı. Lütfen yeniden deneyin.",
    "texture": "Cilt dokusu oluşturulamadı. Lütfen yeniden deneyin.",
    "tools": "Burun araçları hazırlanamadı. Lütfen yeniden deneyin.",
    "export": "Çıktı dosyaları yazılamadı. Lütfen yeniden deneyin.",
}
STAGES = tuple(STAGE_FAILED)

# {view} is the label of qc.messages.VIEW_LABEL with a capital first letter.
FIT_PHOTO_UNUSABLE = "{view} fotoğrafı bir yüz olarak kullanılamadı. Bu fotoğrafı yeniden çekin."
