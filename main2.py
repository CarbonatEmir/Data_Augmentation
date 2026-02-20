import cv2
import numpy as np
import os

INPUT_DEGERI = "inputs"
ANA_KLASOR = "Augmentations"

KLASORLER = {
    "parlak" :"Brightness"
    "koyu" :"Brightness"
    "gurultu" : "Noise"
    "dondur" :"Rotation"
    "yuksekkont":"Contrast"
    "yatay":"Rotation"
}
GORUNTULER = {".jpg",".jpeg",".png"}

def setup_folders():
    if not os.path.exists(ANA_KLASOR):
        os.makedirs(ANA_KLASOR)
        print(f"[bilgi]'{ANA_KLASOR}' tamamdır ")

    for anahtar, klasor_adi in KLASORLER.items():
        tam_yol = os.path.join(ANA_KLASOR, klasor_adi)
        if not os.path.exists(tam_yol):
            os.makedirs(tam_yol)

def augment_img(img, dosyaadi):

    parlak = cv2.convertScaleAbs(img,alpha=1.2,beta=65)
    save_img(parlak,dosyaadi,"Aydinlik")

    koyu = cv2.convertScaleAbs(img,alpha=1.2,beta=-65)
    save_img(koyu,dosyaadi,"Karanlik")
    
    yuksekkont = cv2.convertScaleAbs(img,alpha=1.5,beta=20)
    save_img(yuksekkont,dosyaadi,"Yuksek Kontrast")

    yatay = cv2.flip(img,1)
    save_img(yatay,dosyaadi,"Yatay")

    (h,w) = img.shape[:2]
    center = (w //2, h//2)
    M = cv2.getRotationMatrix2D(center,25,1.0)
    dondur=cv2.warpAffine(img, M, (w,h))
    save_img(dondur,dosyaadi,"Dondurulmus")

    gurultu = np.zeros(img.shape, dtype=np.uint8)
    cv2.randn(gurultu, (0,0,0), (90,90,90))
    gurultulu= cv2.add(img,gurultu)
    save_img(gurultulu,dosyaadi,"Gurultulu")

def save_img(img, orjin, fix):
    dosyaadi=f"{orjin}_{fix}.jpg"
    path = os.path.join(ANA_KLASOR,dosyaadi)
    cv2.imwrite(path,img)

def main():
    setup_folders()

    dosyalar= os.listdir(INPUT_DEGERI)   

    print(f"İşlem: {INPUT_DEGERI} dosyalar") 

    count = 0
    for dosya in dosyalar:
        ext = os.path.splitext(dosya)[1].lower()
        if ext not in GORUNTULER:
            continue

        dosyayolu = os.path.join(INPUT_DEGERI,dosya)
        img = cv2.imread(dosyayolu)

        if img is None:
            print(f"[HATA] Okunamadı{dosya}")
            continue

        dosyaadi = os.path.splitext(dosya)[0]
        augment_img(img,dosyaadi)
        count +=1
        print(f"işlenen {dosya}")

    print(f"\n Tamamdırrrr")
    print(f"Toplam {count}adet")
    print(f"Yeniler {ANA_KLASOR}")

if __name__ == "__main__":
    main()    