import cv2
import numpy as np
import os

INPUT_KLASOR = "inputs"
ANA_CIKTI_KLASORU = "Augmenteds" 
GORUNTULER = {".jpg", ".jpeg", ".png"}

KLASORLER = {
    "aydinlik": "Brightness",
    "kontrast": "Contrast",
    "gurultu":  "Noise",
    "dondurme": "Rotation",
    "cevirme":  "Flip"
}

def setup_folders():
    if not os.path.exists(ANA_CIKTI_KLASORU):
        os.makedirs(ANA_CIKTI_KLASORU)
    
    for anahtar, klasor_adi in KLASORLER.items():
        tam_yol = os.path.join(ANA_CIKTI_KLASORU, klasor_adi)
        if not os.path.exists(tam_yol):
            os.makedirs(tam_yol)

def save_img(img, orjin_isim, son_ek, alt_klasor):
    dosya_adi = f"{orjin_isim}_{son_ek}.jpg"
    kayit_yolu = os.path.join(ANA_CIKTI_KLASORU, alt_klasor, dosya_adi)
    cv2.imwrite(kayit_yolu, img)

def augment_img(img, dosyaadi):
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)

    parlak = cv2.convertScaleAbs(img, alpha=1.0, beta=65)
    save_img(parlak, dosyaadi, "aydinlik", KLASORLER["aydinlik"])
    
    koyu = cv2.convertScaleAbs(img, alpha=1.0, beta=-65)
    save_img(koyu, dosyaadi, "karanlik", KLASORLER["aydinlik"])

    yuksek_kont = cv2.convertScaleAbs(img, alpha=2, beta=20)
    save_img(yuksek_kont, dosyaadi, "yuksek_kont", KLASORLER["kontrast"])

    gurultu = np.zeros(img.shape, dtype=np.uint8)
    cv2.randn(gurultu, (0,0,0), (60,60,60))
    gurultulu = cv2.add(img, gurultu)
    save_img(gurultulu, dosyaadi, "gurultulu", KLASORLER["gurultu"])
    
    yatay = cv2.flip(img, 0)
    save_img(yatay, dosyaadi, "yatay", KLASORLER["cevirme"])
    
    for aci in range(0, 361, 45):
        M = cv2.getRotationMatrix2D(center, aci, 1.0)
        dondurulmus = cv2.warpAffine(img, M, (w, h))
        save_img(dondurulmus, dosyaadi, f"rot_{aci}", KLASORLER["dondurme"])

def main():
    setup_folders()

    if not os.path.exists(INPUT_KLASOR):
        print(f"[HATA] '{INPUT_KLASOR}' klasörü yok.")
        return

    dosyalar = os.listdir(INPUT_KLASOR)
    count = 0

    print(f"Başlıyoruz")

    for dosya in dosyalar:
        if not dosya.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        yol = os.path.join(INPUT_KLASOR, dosya)
        img = cv2.imread(yol)

        if img is None:
            continue

        isim = os.path.splitext(dosya)[0]
        augment_img(img, isim)
        
        count += 1
        print(f" {dosya} işlendi.")

    print(f"\n TAMAMDIRR")
    print(f"Toplam {count} işlendi.")
    print(f"Dosyalar '{ANA_CIKTI_KLASORU}' de")

if __name__ == "__main__":
    main()