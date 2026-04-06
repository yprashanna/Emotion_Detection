"""
Downloads best_roberta.pt from Google Drive into the model/ folder.
Just run:  python download_model.py
"""

import os
import sys

DRIVE_FILE_ID = "1UaJu6MwojegSfPjU6V_YaGqhTGGnPrIY"
OUTPUT_PATH   = os.path.join(os.path.dirname(__file__), "best_roberta.pt")


def install_gdown():
    import subprocess
    print("Installing gdown...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])


def download():
    if os.path.exists(OUTPUT_PATH):
        size_mb = os.path.getsize(OUTPUT_PATH) / 1e6
        print(f"Model already exists at {OUTPUT_PATH}  ({size_mb:.0f} MB) — skipping download.")
        return

    try:
        import gdown
    except ImportError:
        install_gdown()
        import gdown

    url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
    print(f"Downloading model weights (~1.2 GB) ...")
    print(f"Saving to: {OUTPUT_PATH}\n")

    gdown.download(url, OUTPUT_PATH, quiet=False)

    if os.path.exists(OUTPUT_PATH):
        size_mb = os.path.getsize(OUTPUT_PATH) / 1e6
        print(f"\nDone. File saved: {OUTPUT_PATH}  ({size_mb:.0f} MB)")
    else:
        print("\nSomething went wrong — file not found after download.")
        print("Try downloading manually from:")
        print("https://drive.google.com/file/d/1UaJu6MwojegSfPjU6V_YaGqhTGGnPrIY/view?usp=drivesdk")
        sys.exit(1)


if __name__ == "__main__":
    download()
