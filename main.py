import cv2
import numpy as np
import os

INPUT = "inputs"
OUTPUT = "images_newW"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def setup_folders():
    if not os.path.exists(OUTPUT):
        os.makedirs(OUTPUT)
        print(f"[BİLGİ] '{OUTPUT}' oluşturdum:)")

def augment_image(image, filename_prefix):

    bright_img = cv2.convertScaleAbs(image, alpha=1.0, beta=70)
    save_image(bright_img, filename_prefix, "aydinlik")

    dark_img = cv2.convertScaleAbs(image, alpha=1.0, beta=-70)
    save_image(dark_img, filename_prefix, "karanlik")

    high_cont = cv2.convertScaleAbs(image, alpha=1.3, beta=20)
    save_image(high_cont, filename_prefix, "kontrast")

    flip_img = cv2.flip(image, 1)
    save_image(flip_img, filename_prefix, "yatay")

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, 25, 1.0) 
    rotated_img = cv2.warpAffine(image, M, (w, h))
    save_image(rotated_img, filename_prefix, "dondurme")

    noise = np.zeros(image.shape, dtype=np.uint8)
    cv2.randn(noise, (0,0,0), (75,75,75)) 
    noisy_img = cv2.add(image, noise)
    save_image(noisy_img, filename_prefix, "gurultu")

def save_image(img, original_name, suffix):
    
    filename = f"{original_name}_{suffix}.jpg"
    path = os.path.join(OUTPUT, filename)
    cv2.imwrite(path, img)

def main():
    setup_folders()
    
    files = os.listdir(INPUT)
    
    print(f"--- İşlem Başlıyor: {INPUT} içindeki dosyalar taranıyor ---")
    
    count = 0
    for file in files:
        ext = os.path.splitext(file)[1].lower()
        if ext not in VALID_EXTENSIONS:
            continue
            
        file_path = os.path.join(INPUT, file)
        image = cv2.imread(file_path)
        
        if image is None:
            print(f"[HATA] Dosya okunamadı: {file}")
            continue

        filename_prefix = os.path.splitext(file)[0]

        augment_image(image, filename_prefix)
        count += 1
        print(f"[OK] İşlenen dosya: {file}")

    print(f"\n--- TAMAMLANDI ---")
    print(f"Toplam {count} adet fotoğraf işlendi.")
    print(f"Yeni foto '{OUTPUT}' klasörüne kaydedildi.")

if __name__ == "__main__":
    main()