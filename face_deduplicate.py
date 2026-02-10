"""
face_deduplicate.py

- Detects images with faces and ignores images without faces
- Deduplicates face images using a perceptual hash (pHash) and keeps only one per duplicate group
- Moves or copies results into dedicated folders

Usage example:
    python face_deduplicate.py --src ./captures --dst ./faces_unique --duplicates ./duplicates --non-faces ./no_faces --move --crop --hash-threshold 6

Requires (recommended):
    pip install pillow imagehash numpy
    Optional (recommended): pip install face_recognition  # more robust face detection
    Fallback: OpenCV is used if face_recognition isn't available: pip install opencv-python

"""

import argparse
import os
import shutil
from pathlib import Path
from PIL import Image
import imagehash
import sys


# Try to import face_recognition, mediapipe, otherwise will fall back to OpenCV
try:
    import face_recognition
    FR_AVAILABLE = True
except Exception:
    FR_AVAILABLE = False

try:
    import mediapipe as mp
    MP_AVAILABLE = True
    # instantiate a long-lived detector to avoid repeated overhead
    try:
        _mp_face_detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
    except Exception:
        _mp_face_detector = None
except Exception:
    MP_AVAILABLE = False
    _mp_face_detector = None

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def has_face_face_recognition(path):
    try:
        img = face_recognition.load_image_file(path)
        locs = face_recognition.face_locations(img, model='hog')
        return len(locs) > 0, locs
    except Exception:
        return False, []


def has_face_opencv(path):
    try:
        img = cv2.imread(str(path))
        if img is None:
            return False, []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        # convert to (top, right, bottom, left) like face_recognition for consistency
        locs = []
        for (x, y, w, h) in rects:
            top, left, bottom, right = y, x, y + h, x + w
            locs.append((top, right, bottom, left))
        return len(locs) > 0, locs
    except Exception:
        return False, []


def has_face_mediapipe(path):
    """Detect faces with MediaPipe (returns locations in (top,right,bottom,left))"""
    try:
        if _mp_face_detector is None:
            return False, []
        if not CV2_AVAILABLE:
            import cv2
        img = cv2.imread(str(path))
        if img is None:
            return False, []
        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = _mp_face_detector.process(rgb)
        if not results or not getattr(results, 'detections', None):
            return False, []
        locs = []
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            x = bbox.xmin
            y = bbox.ymin
            bw = bbox.width
            bh = bbox.height
            left = max(0, int(x * w))
            top = max(0, int(y * h))
            right = min(w, int((x + bw) * w))
            bottom = min(h, int((y + bh) * h))
            locs.append((top, right, bottom, left))
        return len(locs) > 0, locs
    except Exception:
        return False, []


def detect_face(path):
    # Ensemble: prefer MediaPipe, then face_recognition, then OpenCV Haar cascade
    if MP_AVAILABLE:
        found, locs = has_face_mediapipe(path)
        if found:
            return True, locs
    if FR_AVAILABLE:
        found, locs = has_face_face_recognition(path)
        if found:
            return True, locs
    if CV2_AVAILABLE:
        return has_face_opencv(path)
    # No detector available
    raise RuntimeError('No face detector available. Install mediapipe, face_recognition, or opencv-python.')


def compute_hash(path, hash_size=16):
    try:
        img = Image.open(path).convert('RGB')
        return imagehash.phash(img, hash_size=hash_size)
    except Exception:
        return None


def hamming_distance(h1, h2):
    return (h1 - h2)


def crop_face_and_save(src, dst, locs, margin=0.25):
    # locs: list of (top, right, bottom, left)
    # Crop using first face
    try:
        with Image.open(src) as im:
            w, h = im.size
            t, r, b, l = locs[0]
            # expand by margin
            fw = r - l
            fh = b - t
            cx1 = max(0, int(l - margin * fw))
            cy1 = max(0, int(t - margin * fh))
            cx2 = min(w, int(r + margin * fw))
            cy2 = min(h, int(b + margin * fh))
            crop = im.crop((cx1, cy1, cx2, cy2))
            crop.save(dst)
            return True
    except Exception:
        return False


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def main():
    parser = argparse.ArgumentParser(description='Keep only unique face images')
    parser.add_argument('--src', default='./captures', help='Source folder with images (default: ./captures)')
    parser.add_argument('--dst', default='./faces_unique', help='Destination folder for unique face images (default: ./faces_unique)')
    parser.add_argument('--duplicates', default='./duplicates', help='Folder where duplicate images are moved (default: ./duplicates)')
    parser.add_argument('--non-faces', default='./no_faces', help='Folder where non-face images are moved (default: ./no_faces)')
    parser.add_argument('--hash-threshold', type=int, default=6, help='Hamming distance threshold for pHash duplicates (default: 6)')
    parser.add_argument('--move', action='store_true', help='Move files instead of copying (default: copy)')
    parser.add_argument('--crop', action='store_true', help='Crop to face area in saved image (default: keep full image)')
    parser.add_argument('--dry-run', action='store_true', help='Do not perform file operations; just report actions')
    parser.add_argument('--hash-size', type=int, default=16, help='Hash size for pHash (default 16)')
    args = parser.parse_args()

    # Ensure default folders exist and turn values into Path objects
    src = ensure_dir(args.src)
    dst = ensure_dir(args.dst)
    duplicates_dir = ensure_dir(args.duplicates) if args.duplicates else None
    nonfaces_dir = ensure_dir(args.non_faces) if args.non_faces else None

    # If no face detector is available inform user and exit
    if not FR_AVAILABLE and not CV2_AVAILABLE:
        print('Warning: Neither face_recognition nor OpenCV is available. Install one of them for detection. Example: pip install opencv-python')
        sys.exit(1)

    kept_hashes = []  # list of (hash, path)

    counts = {'total': 0, 'faces': 0, 'non_faces': 0, 'duplicates': 0, 'kept': 0}

    for root, dirs, files in os.walk(src):
        for name in files:
            counts['total'] += 1
            path = Path(root) / name
            if path.suffix.lower() not in IMAGE_EXTS:
                continue

            try:
                face_found, locs = detect_face(str(path))
            except RuntimeError as e:
                print('Fatal:', e)
                sys.exit(1)

            if not face_found:
                counts['non_faces'] += 1
                if nonfaces_dir:
                    if args.dry_run:
                        print(f'[DRY] Non-face -> {path} -> {nonfaces_dir}')
                    else:
                        shutil.move(str(path), str(nonfaces_dir / path.name)) if args.move else shutil.copy2(str(path), str(nonfaces_dir / path.name))
                continue

            counts['faces'] += 1
            im_hash = compute_hash(str(path), hash_size=args.hash_size)
            if im_hash is None:
                print('Could not compute hash for', path)
                continue

            is_duplicate = False
            for kept_h, kept_path in kept_hashes:
                if hamming_distance(im_hash, kept_h) <= args.hash_threshold:
                    is_duplicate = True
                    counts['duplicates'] += 1
                    if duplicates_dir:
                        if args.dry_run:
                            print(f'[DRY] Duplicate -> {path} -> {duplicates_dir}')
                        else:
                            shutil.move(str(path), str(duplicates_dir / path.name)) if args.move else shutil.copy2(str(path), str(duplicates_dir / path.name))
                    break

            if is_duplicate:
                continue

            # New unique face image
            counts['kept'] += 1
            kept_hashes.append((im_hash, str(path)))

            dst_name = path.name
            dst_path = dst / dst_name

            # if cropping requested, generate a crop file
            if args.crop:
                if args.dry_run:
                    print(f'[DRY] Crop face and save {path} -> {dst_path}')
                else:
                    ok = crop_face_and_save(str(path), str(dst_path), locs)
                    if not ok:
                        # fallback: copy full image
                        shutil.move(str(path), str(dst_path)) if args.move else shutil.copy2(str(path), str(dst_path))
            else:
                if args.dry_run:
                    print(f'[DRY] Copy/Move {path} -> {dst_path}')
                else:
                    shutil.move(str(path), str(dst_path)) if args.move else shutil.copy2(str(path), str(dst_path))

    print('\nSummary:')
    print('Total images scanned:', counts['total'])
    print('Face images found:', counts['faces'])
    print('Non-face images:', counts['non_faces'])
    print('Duplicates found:', counts['duplicates'])
    print('Unique face images kept:', counts['kept'])


if __name__ == '__main__':
    main()
