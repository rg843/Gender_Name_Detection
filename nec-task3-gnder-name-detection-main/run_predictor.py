import traceback
import os
import cv2
from gender_predictor import (
    predict_gender_from_image,
    predict_gender_from_name,
)


def main():
    base = os.path.dirname(__file__)
    sample = os.path.join(base, "data", "registered_faces", "kanoj", "face_1772188817918512.jpg")
    if not os.path.exists(sample):
        print("Sample image not found:", sample)
        return

    img = cv2.imread(sample)
    if img is None:
        print("Failed to read image:", sample)
        return

    try:
        g_img, c_img = predict_gender_from_image(img)
    except Exception:
        print("Error during image gender prediction:")
        traceback.print_exc()
        g_img, c_img = None, 0.0

    try:
        g_name, c_name = predict_gender_from_name("Kanoj")
    except Exception:
        print("Error during name gender prediction:")
        traceback.print_exc()
        g_name, c_name = None, 0.0

    print("Image prediction:", g_img, c_img)
    print("Name prediction:", g_name, c_name)


if __name__ == "__main__":
    main()
