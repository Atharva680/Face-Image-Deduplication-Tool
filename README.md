# 🧹 Face Image Deduplication Tool

A **robust face image deduplication utility** that scans image folders, detects faces, removes duplicates using **perceptual hashing (pHash)**, and organizes results into clean directories.

Built for **dataset cleaning, face recognition preprocessing, and ML pipelines**.

---

## 🚀 Features

* 👤 Detects images **with faces only**
* ❌ Separates **non-face images**
* ♻️ Deduplicates face images using **pHash (Hamming distance)**
* ✂️ Optional **face cropping**
* 📁 Clean folder organization (unique / duplicates / non-faces)
* 🔁 Copy or move files
* 🧪 Dry-run mode (safe preview)
* 🧠 Multi-backend face detection:

  * **MediaPipe** (preferred)
  * **face_recognition**
  * **OpenCV Haar Cascade** (fallback)

---

## 📂 Project Structure (Example)

```
project/
│
├── captures/          # Raw input images
├── faces_unique/      # Unique face images (output)
├── duplicates/        # Duplicate face images
├── no_faces/          # Images without faces
│
├── face_deduplicate.py
└── README.md
```

---

## 🧠 How It Works

1. **Scan Source Folder**

   * Reads all supported image formats

2. **Face Detection**

   * Uses MediaPipe → face_recognition → OpenCV (fallback)
   * Ignores images without faces

3. **Perceptual Hashing**

   * Computes **pHash** for each face image
   * Measures **Hamming distance** to detect duplicates

4. **Deduplication**

   * Keeps **only one image per duplicate group**
   * Moves/copies duplicates to a separate folder

5. **Optional Face Cropping**

   * Crops detected face region with margin
   * Saves clean face-only images

---

## 🖼️ Supported Image Formats

```
.jpg  .jpeg  .png  .bmp  .tiff  .webp
```

---

## 📦 Installation

### 1️⃣ Basic Dependencies

```bash
pip install pillow imagehash numpy
```

### 2️⃣ Recommended (Better Accuracy)

```bash
pip install face_recognition
```

### 3️⃣ Optional (Fallback Detection)

```bash
pip install opencv-python
```

### 4️⃣ Best Performance (Preferred)

```bash
pip install mediapipe
```

---

## ▶️ Usage

### Basic Run

```bash
python face_deduplicate.py
```

### Full Example

```bash
python face_deduplicate.py \
  --src ./captures \
  --dst ./faces_unique \
  --duplicates ./duplicates \
  --non-faces ./no_faces \
  --move \
  --crop \
  --hash-threshold 6
```

---

## ⚙️ Command-Line Options

| Argument           | Description                          |
| ------------------ | ------------------------------------ |
| `--src`            | Source folder with images            |
| `--dst`            | Destination for unique faces         |
| `--duplicates`     | Folder for duplicate images          |
| `--non-faces`      | Folder for images without faces      |
| `--hash-threshold` | pHash Hamming distance (default: 6)  |
| `--hash-size`      | Hash size for pHash (default: 16)    |
| `--move`           | Move files instead of copy           |
| `--crop`           | Crop face before saving              |
| `--dry-run`        | Preview actions without file changes |

---

## 📊 Example Output

```
Summary:
Total images scanned: 1200
Face images found: 820
Non-face images: 240
Duplicates found: 410
Unique face images kept: 410
```

---

## 🧪 Dry Run (Safe Mode)

Preview all actions **without modifying files**:

```bash
python face_deduplicate.py --dry-run
```

---

## 🎯 Use Cases

* Face recognition dataset cleanup
* ML / AI preprocessing pipelines
* Removing CCTV frame duplicates
* Preparing clean employee face datasets
* Improving face recognition accuracy
* Data hygiene before model training

---

## 🔒 Reliability & Design Choices

* Ensemble face detection (MediaPipe → FR → OpenCV)
* Perceptual hashing (robust to resize / lighting)
* Safe fallbacks and error handling
* Deterministic, repeatable results

---

## 🔮 Future Enhancements

* GPU acceleration
* Face embedding–based deduplication
* Similarity report (CSV / JSON)
* Parallel processing
* GUI / Web interface

---

## 👨‍💻 Author

**Atharva Shinde**
AI / Computer Vision Developer
Focused on **dataset quality, accuracy, and production reliability**

