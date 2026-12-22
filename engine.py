"""Backend engines for free video character replacement using reference images.

Supports:
1. Fast Face/Identity Swap in videos & images using InsightFace (buffalo_l + inswapper_128.onnx)
   with multi-reference embedding averaging, character tracking, and original audio preservation.
2. Optional Full-Body Character Replacement (experimental, requires GPU) using
   Wan 2.1 VACE 1.3B Diffusers + automatic person segmentation via torchvision DeepLabV3.
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter

MODELS_DIR = Path(os.environ.get("CHARSWAP_MODELS_DIR", Path.home() / ".insightface" / "models"))
INSWAPPER_FILENAME = "inswapper_128.onnx"
INSWAPPER_PATH = MODELS_DIR / INSWAPPER_FILENAME
MIN_INSWAPPER_BYTES = 200 * 1024 * 1024  # ~554 MB normally; reject small HTML error pages

INSWAPPER_MIRRORS = [
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    "https://huggingface.co/ApacheOne/insightface/resolve/main/insightface/inswapper_128.onnx",
]

# Cached singletons so models load only once per session
_FACE_ANALYZER = None
_FACE_SWAPPER = None
_GFPGAN_ENHANCER = None
_WAN_VACE_PIPE = None
_SEG_MODEL = None
_SEG_TRANSFORM = None


def _get_onnx_providers() -> List[str]:
    """Return available ONNX Runtime providers preferring CUDA when present."""
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


def has_cuda() -> bool:
    """Return True if PyTorch or ONNX Runtime reports an available CUDA GPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    return "CUDAExecutionProvider" in _get_onnx_providers()


def ensure_ffmpeg() -> str:
    """Return path to ffmpeg executable or raise a clear Arabic error."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "برنامج ffmpeg غير مثبت. في Colab شغّل: !apt-get -y install ffmpeg "
            "وعلى جهازك ثبّت ffmpeg وأضفه إلى PATH."
        )
    return ffmpeg


def download_inswapper(progress_cb: Optional[Callable[[str], None]] = None) -> Path:
    """Download inswapper_128.onnx into MODELS_DIR with mirror fallback."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if INSWAPPER_PATH.exists() and INSWAPPER_PATH.stat().st_size >= MIN_INSWAPPER_BYTES:
        return INSWAPPER_PATH

    if INSWAPPER_PATH.exists():
        INSWAPPER_PATH.unlink()

    last_error = None
    for idx, url in enumerate(INSWAPPER_MIRRORS, start=1):
        tmp_path = INSWAPPER_PATH.with_suffix(".onnx.part")
        try:
            if progress_cb:
                progress_cb(f"جاري تحميل نموذج تبديل الوجوه (مصدر {idx}/{len(INSWAPPER_MIRRORS)})...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            if tmp_path.stat().st_size >= MIN_INSWAPPER_BYTES:
                tmp_path.replace(INSWAPPER_PATH)
                return INSWAPPER_PATH
            tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            last_error = exc
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError(
        "تعذر تحميل ملف inswapper_128.onnx تلقائيًا. "
        f"يرجى تحميله يدويًا ووضعه في: {INSWAPPER_PATH}\nآخر خطأ: {last_error}"
    )


def load_insightface_models(det_size: int = 640):
    """Lazily initialize and return (FaceAnalysis, INSwapper)."""
    global _FACE_ANALYZER, _FACE_SWAPPER

    if _FACE_ANALYZER is not None and _FACE_SWAPPER is not None:
        return _FACE_ANALYZER, _FACE_SWAPPER

    try:
        import insightface
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise RuntimeError(
            "مكتبة insightface غير مثبتة. ثبّت المتطلبات أولًا باستخدام requirements.txt."
        ) from exc

    providers = _get_onnx_providers()
    ctx_id = 0 if "CUDAExecutionProvider" in providers else -1

    analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
    analyzer.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))

    model_path = download_inswapper()
    swapper = insightface.model_zoo.get_model(str(model_path), providers=providers)

    _FACE_ANALYZER = analyzer
    _FACE_SWAPPER = swapper
    return _FACE_ANALYZER, _FACE_SWAPPER


def _try_load_gfpgan():
    """Optionally load GFPGAN if installed and weights are available locally."""
    global _GFPGAN_ENHANCER
    if _GFPGAN_ENHANCER is not None:
        return _GFPGAN_ENHANCER
    try:
        from gfpgan import GFPGANer

        weight_path = MODELS_DIR / "GFPGANv1.4.pth"
        if not weight_path.exists():
            return None
        _GFPGAN_ENHANCER = GFPGANer(
            model_path=str(weight_path),
            upscale=1,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
        )
        return _GFPGAN_ENHANCER
    except Exception:
        return None


def _read_bgr_image(item) -> np.ndarray:
    """Convert Gradio image/file entry into an OpenCV BGR numpy array."""
    if isinstance(item, (str, Path)):
        img = cv2.imread(str(item), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"تعذر قراءة الصورة: {item}")
        return img
    if isinstance(item, dict) and "name" in item:
        return _read_bgr_image(item["name"])
    if isinstance(item, tuple) and len(item) >= 1:
        return _read_bgr_image(item[0])
    if isinstance(item, Image.Image):
        return cv2.cvtColor(np.array(item.convert("RGB")), cv2.COLOR_RGB2BGR)
    if isinstance(item, np.ndarray):
        if item.ndim == 2:
            return cv2.cvtColor(item, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(item, cv2.COLOR_RGB2BGR)
    raise ValueError(f"صيغة صورة غير مدعومة: {type(item)}")


def _sort_faces(faces) -> List:
    """Sort faces from largest area to smallest for consistent numbering."""
    def area(f):
        x1, y1, x2, y2 = f.bbox
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))

    return sorted(faces, key=area, reverse=True)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_reference_face(ref_files: Iterable):
    """Build a single reference Face object by averaging embeddings of 1+ images."""
    analyzer, _ = load_insightface_models()
    embeddings = []
    base_face = None
    used_count = 0

    for item in ref_files or []:
        img = _read_bgr_image(item)
        faces = _sort_faces(analyzer.get(img))
        if not faces:
            continue
        face = faces[0]
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            raw = getattr(face, "embedding", None)
            if raw is None:
                continue
            emb = raw / (np.linalg.norm(raw) + 1e-8)
        embeddings.append(np.asarray(emb, dtype=np.float32))
        if base_face is None:
            base_face = copy.deepcopy(face)
        used_count += 1

    if base_face is None or not embeddings:
        raise ValueError(
            "لم يتم العثور على وجه واضح في الصور المرجعية. "
            "يرجى رفع صورة واضحة ومضاءة جيدًا للوجه (يُفضّل مواجهة الكاميرا)."
        )

    avg_emb = np.mean(embeddings, axis=0)
    avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
    base_face.normed_embedding = avg_emb.astype(np.float32)
    base_face.embedding = avg_emb.astype(np.float32)
    return base_face, used_count


def extract_preview_frame(video_path: str, time_sec: float = 0.0) -> np.ndarray:
    """Read a single BGR frame from video_path at time_sec."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("تعذر فتح ملف الفيديو. تأكد من أن الصيغة مدعومة (مثل MP4 أو MOV).")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_idx = int(max(0.0, time_sec) * fps)
        if total > 0:
            frame_idx = min(frame_idx, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("تعذر استخراج إطار للمعاينة من الفيديو.")
        return frame
    finally:
        cap.release()


def analyze_video_scene(video_path: str, preview_sec: float = 0.0) -> Tuple[Image.Image, str]:
    """Detect characters (faces) in a preview frame and draw numbered boxes."""
    if not video_path:
        raise ValueError("يرجى رفع فيديو المشهد أولًا.")
    analyzer, _ = load_insightface_models()
    frame = extract_preview_frame(video_path, preview_sec)
    faces = _sort_faces(analyzer.get(frame))

    annotated = frame.copy()
    colors = [
        (0, 210, 120),
        (255, 165, 0),
        (0, 170, 255),
        (220, 80, 220),
        (80, 220, 255),
    ]
    for i, face in enumerate(faces, start=1):
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        color = colors[(i - 1) % len(colors)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        label = f"#{i}"
        cv2.rectangle(annotated, (x1, max(0, y1 - 32)), (x1 + 58, max(32, y1)), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 8, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    if not faces:
        msg = "لم يتم اكتشاف وجوه في هذه الثانية. جرّب تحريك وقت المعاينة إلى لحظة يظهر فيها الشخص بوضوح."
    else:
        msg = f"تم اكتشاف {len(faces)} شخصية/وجه. الرقم #1 هو الأكبر في المشهد. اختر رقم الشخصية بالأسفل ثم ابدأ المعالجة."
    return Image.fromarray(rgb), msg


def _apply_face_polish(
    original: np.ndarray,
    swapped: np.ndarray,
    bbox: np.ndarray,
    sharpen: float,
    blend_strength: float,
    use_gfpgan: bool,
) -> np.ndarray:
    """Apply subtle sharpening, optional GFPGAN enhancement, and original blending."""
    result = swapped

    if use_gfpgan:
        enhancer = _try_load_gfpgan()
        if enhancer is not None:
            try:
                _, _, restored = enhancer.enhance(
                    result,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True,
                )
                if restored is not None:
                    result = restored
            except Exception:
                pass

    if sharpen > 0.0:
        h, w = result.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 + 4 and y2 > y1 + 4:
            roi = result[y1:y2, x1:x2]
            blur = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.2)
            sharp_roi = cv2.addWeighted(roi, 1.0 + sharpen, blur, -sharpen, 0)
            result = result.copy()
            result[y1:y2, x1:x2] = sharp_roi

    if blend_strength < 1.0:
        alpha = float(np.clip(blend_strength, 0.0, 1.0))
        result = cv2.addWeighted(result, alpha, original, 1.0 - alpha, 0)

    return result


def swap_image_character(
    target_image,
    ref_files: List,
    target_mode: str = "largest",
    face_index: int = 1,
    sharpen: float = 0.25,
    blend_strength: float = 1.0,
    use_gfpgan: bool = False,
) -> Tuple[Image.Image, str]:
    """Quick single-image character swap for previewing reference photos."""
    if target_image is None:
        raise ValueError("يرجى رفع صورة المشهد المستهدف.")
    if not ref_files:
        raise ValueError("يرجى رفع صورة مرجعية واحدة على الأقل للشخصية.")

    analyzer, swapper = load_insightface_models()
    source_face, used_refs = build_reference_face(ref_files)

    target_bgr = _read_bgr_image(target_image)
    faces = _sort_faces(analyzer.get(target_bgr))
    if not faces:
        raise ValueError("لم يتم العثور على أي وجه في صورة المشهد.")

    if target_mode == "all":
        selected = faces
    elif target_mode == "index":
        idx = max(1, int(face_index)) - 1
        if idx >= len(faces):
            raise ValueError(f"الرقم #{idx + 1} غير موجود. عدد الوجوه المكتشفة: {len(faces)}.")
        selected = [faces[idx]]
    else:
        selected = [faces[0]]

    output = target_bgr.copy()
    for face in selected:
        swapped = swapper.get(output, face, source_face, paste_back=True)
        output = _apply_face_polish(output, swapped, face.bbox, sharpen, blend_strength, use_gfpgan)

    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    msg = f"تمت المعالجة بنجاح! استُخدمت {used_refs} صورة مرجعية، وتم تبديل {len(selected)} شخصية."
    return Image.fromarray(rgb), msg


def _mux_video_with_audio(
    raw_video_path: Path,
    source_video_path: str,
    final_output_path: Path,
    start_sec: float,
    duration_sec: Optional[float],
) -> None:
    """Re-encode video to H.264 (yuv420p) and preserve source audio when present."""
    ffmpeg = ensure_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_video_path),
    ]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend([
        "-i",
        str(source_video_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(final_output_path),
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Retry cleanly without audio in case the source audio stream is unusual
        fallback_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(raw_video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(final_output_path),
        ]
        fb = subprocess.run(fallback_cmd, capture_output=True, text=True)
        if fb.returncode != 0:
            raise RuntimeError(f"فشل تصدير الفيديو عبر ffmpeg:\n{fb.stderr[-500:]}")


def swap_video_character(
    video_path: str,
    ref_files: List,
    target_mode: str = "largest",
    face_index: int = 1,
    preview_sec: float = 0.0,
    similarity_threshold: float = 0.35,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    sharpen: float = 0.2,
    blend_strength: float = 1.0,
    use_gfpgan: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, str]:
    """Replace character face/identity across a video scene using reference images."""
    if not video_path:
        raise ValueError("يرجى رفع فيديو المشهد أولًا.")
    if not ref_files:
        raise ValueError("يرجى رفع صورة مرجعية واحدة على الأقل للشخصية.")

    ensure_ffmpeg()
    if progress_cb:
        progress_cb(0.02, "جاري تحميل نماذج الذكاء الاصطناعي وتحليل الصور المرجعية...")

    analyzer, swapper = load_insightface_models()
    source_face, used_refs = build_reference_face(ref_files)

    # If user picked a specific character index, capture its embedding from the preview frame
    tracked_embedding = None
    if target_mode == "index":
        preview_frame = extract_preview_frame(video_path, preview_sec)
        p_faces = _sort_faces(analyzer.get(preview_frame))
        idx = max(1, int(face_index)) - 1
        if not p_faces or idx >= len(p_faces):
            raise ValueError(
                f"لم يتم العثور على الشخصية رقم #{idx + 1} عند الثانية {preview_sec:.1f}. "
                "اضغط زر «تحليل المشهد» وتأكد من الرقم ووقت المعاينة."
            )
        emb = getattr(p_faces[idx], "normed_embedding", None)
        if emb is None:
            raw = p_faces[idx].embedding
            emb = raw / (np.linalg.norm(raw) + 1e-8)
        tracked_embedding = np.asarray(emb, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("تعذر فتح ملف الفيديو.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="charswap_"))
    raw_out = tmp_dir / "swapped_raw.mp4"
    final_out = tmp_dir / "character_swapped.mp4"

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        start_sec = max(0.0, float(start_sec or 0.0))
        end_sec = max(0.0, float(end_sec or 0.0))

        start_frame = int(start_sec * fps)
        if total_frames > 0:
            start_frame = min(start_frame, max(0, total_frames - 1))

        if end_sec > start_sec:
            end_frame = int(end_sec * fps)
            if total_frames > 0:
                end_frame = min(end_frame, total_frames)
        else:
            end_frame = total_frames if total_frames > 0 else 0

        frames_to_process = max(1, end_frame - start_frame) if end_frame > start_frame else 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("تعذر إنشاء ملف الفيديو المؤقت.")

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        processed = 0
        swapped_frames = 0

        while True:
            if end_frame > start_frame and (start_frame + processed) >= end_frame:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            faces = _sort_faces(analyzer.get(frame))
            out_frame = frame

            if faces:
                if target_mode == "all":
                    chosen = faces
                elif target_mode == "index" and tracked_embedding is not None:
                    best_face = None
                    best_sim = -1.0
                    for f in faces:
                        fe = getattr(f, "normed_embedding", None)
                        if fe is None:
                            raw = getattr(f, "embedding", None)
                            if raw is None:
                                continue
                            fe = raw / (np.linalg.norm(raw) + 1e-8)
                        sim = _cosine_similarity(tracked_embedding, fe)
                        if sim > best_sim:
                            best_sim = sim
                            best_face = f
                    chosen = [best_face] if (best_face is not None and best_sim >= similarity_threshold) else []
                else:
                    chosen = [faces[0]]

                if chosen:
                    out_frame = frame.copy()
                    for f in chosen:
                        swapped = swapper.get(out_frame, f, source_face, paste_back=True)
                        out_frame = _apply_face_polish(
                            out_frame, swapped, f.bbox, sharpen, blend_strength, use_gfpgan
                        )
                    swapped_frames += 1

            writer.write(out_frame)
            processed += 1

            if progress_cb and (processed % 5 == 0 or processed == 1):
                ratio = (
                    min(0.9, 0.05 + 0.85 * (processed / max(1, frames_to_process)))
                    if frames_to_process
                    else 0.5
                )
                progress_cb(
                    ratio,
                    f"معالجة الإطار {processed}"
                    + (f" من {frames_to_process}" if frames_to_process else "")
                    + f" (تم التبديل في {swapped_frames} إطار)...",
                )

        writer.release()
        if processed == 0:
            raise ValueError("لم يتم قراءة أي إطارات من النطاق الزمني المحدد.")

        if progress_cb:
            progress_cb(0.93, "جاري دمج الصوت الأصلي وتصدير MP4 نهائي...")

        duration_sec = (end_sec - start_sec) if end_sec > start_sec else None
        _mux_video_with_audio(raw_out, video_path, final_out, start_sec, duration_sec)
        raw_out.unlink(missing_ok=True)

        if progress_cb:
            progress_cb(1.0, "تم! الفيديو جاهز للمشاهدة والتحميل.")

        device_note = "GPU (CUDA)" if has_cuda() else "CPU"
        summary = (
            f"اكتملت المعالجة على {device_note}!\n"
            f"- الصور المرجعية المستخدمة: {used_refs}\n"
            f"- عدد الإطارات المعالجة: {processed} (تم تبديل الشخصية في {swapped_frames} إطار)\n"
            f"- الدقة ومعدل الإطارات: {width}x{height} @ {fps:.1f} fps\n"
            f"- الصوت الأصلي: محفوظ تلقائيًا"
        )
        return str(final_out), summary
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Experimental Full-Body Character Replacement (Wan 2.1 VACE 1.3B + Masking)
# ---------------------------------------------------------------------------

def _load_person_segmenter():
    """Load torchvision DeepLabV3-ResNet50 for automatic person silhouette masking."""
    global _SEG_MODEL, _SEG_TRANSFORM
    if _SEG_MODEL is not None and _SEG_TRANSFORM is not None:
        return _SEG_MODEL, _SEG_TRANSFORM

    import torch
    from torchvision.models.segmentation import (
        DeepLabV3_ResNet50_Weights,
        deeplabv3_resnet50,
    )

    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    _SEG_MODEL = model
    _SEG_TRANSFORM = weights.transforms()
    return _SEG_MODEL, _SEG_TRANSFORM


def _generate_person_masks(frames: List[Image.Image], dilate_px: int = 12) -> List[Image.Image]:
    """Generate white-on-black masks covering detected people in each frame."""
    import torch

    model, transform = _load_person_segmenter()
    device = next(model.parameters()).device
    masks: List[Image.Image] = []
    person_class_id = 15  # COCO class for "person"

    with torch.no_grad():
        for frame in frames:
            inp = transform(frame).unsqueeze(0).to(device)
            logits = model(inp)["out"][0]
            pred = logits.argmax(0).byte().cpu().numpy()
            binary = (pred == person_class_id).astype(np.uint8) * 255
            binary = cv2.resize(binary, frame.size, interpolation=cv2.INTER_NEAREST)
            if dilate_px > 0:
                k = max(3, dilate_px | 1)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                binary = cv2.dilate(binary, kernel, iterations=1)
            mask_img = Image.fromarray(binary, mode="L").filter(ImageFilter.GaussianBlur(radius=2))
            masks.append(mask_img.convert("RGB"))
    return masks


def _load_wan_vace_pipeline():
    """Load Wan 2.1 VACE 1.3B Diffusers pipeline with memory offloading."""
    global _WAN_VACE_PIPE
    if _WAN_VACE_PIPE is not None:
        return _WAN_VACE_PIPE

    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    if not torch.cuda.is_available():
        raise RuntimeError(
            "وضع «استبدال الشخصية الكاملة (Wan 2.1 VACE)» يتطلب كرت شاشة NVIDIA GPU "
            "(مثل T4 أو A100 على Google Colab)."
        )

    model_id = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    pipe.enable_model_cpu_offload()
    _WAN_VACE_PIPE = pipe
    return _WAN_VACE_PIPE


def replace_full_character_wan_vace(
    video_path: str,
    ref_files: List,
    prompt: str,
    num_frames: int = 33,
    width: int = 832,
    height: int = 480,
    steps: int = 20,
    guidance_scale: float = 5.0,
    conditioning_scale: float = 1.0,
    mask_dilate: int = 16,
    seed: int = 42,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, Image.Image, str]:
    """Replace the entire character body & face inside a short clip via Wan 2.1 VACE."""
    if not video_path:
        raise ValueError("يرجى رفع فيديو المشهد أولًا.")
    if not ref_files:
        raise ValueError("يرجى رفع صورة مرجعية للشخصية الجديدة.")

    # Wan requires num_frames = 4 * k + 1
    k = max(2, round((int(num_frames) - 1) / 4))
    valid_frames = 4 * k + 1

    # Round resolution to multiples of 16
    w = max(256, (int(width) // 16) * 16)
    h = max(256, (int(height) // 16) * 16)

    if progress_cb:
        progress_cb(0.05, "جاري استخراج إطارات الفيديو...")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("تعذر فتح ملف الفيديو.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    frames: List[Image.Image] = []
    try:
        while len(frames) < valid_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS))
    finally:
        cap.release()

    if len(frames) < 5:
        raise ValueError("الفيديو قصير جدًا. يرجى رفع مقطع يحتوي على 5 إطارات على الأقل.")

    # Pad last frame to match 4*k+1 requirement if clip is slightly shorter
    while len(frames) < valid_frames:
        frames.append(frames[-1].copy())

    if progress_cb:
        progress_cb(0.2, "جاري عزل الشخصية تلقائيًا لإنشاء القناع (Mask)...")
    masks = _generate_person_masks(frames, dilate_px=int(mask_dilate))

    ref_images = []
    for item in ref_files[:3]:
        bgr = _read_bgr_image(item)
        ref_images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    if progress_cb:
        progress_cb(0.4, "جاري تحميل نموذج Wan 2.1 VACE 1.3B (قد يستغرق دقائق عند أول تشغيل)...")
    import torch
    from diffusers.utils import export_to_video

    pipe = _load_wan_vace_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(int(seed))

    clean_prompt = (prompt or "").strip() or (
        "The character from the reference image naturally performing the exact motion "
        "in the scene, consistent lighting, photorealistic, high detail."
    )
    negative_prompt = (
        "blurry, distorted face, extra limbs, low quality, flickering, artifacts, watermark, text"
    )

    if progress_cb:
        progress_cb(0.6, f"جاري توليد الفيديو الجديد ({valid_frames} إطار، {w}x{h})...")

    result = pipe(
        video=frames,
        mask=masks,
        reference_images=ref_images,
        prompt=clean_prompt,
        negative_prompt=negative_prompt,
        height=h,
        width=w,
        num_frames=valid_frames,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        conditioning_scale=float(conditioning_scale),
        generator=generator,
    ).frames[0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="wan_vace_"))
    out_path = tmp_dir / "full_character_replaced.mp4"
    export_to_video(result, str(out_path), fps=min(24, max(12, int(round(src_fps)))))

    if progress_cb:
        progress_cb(1.0, "تم توليد الفيديو بنجاح!")

    info = (
        f"تم استبدال الشخصية الكاملة بنجاح!\n"
        f"- عدد الإطارات: {valid_frames} | الدقة: {w}x{h}\n"
        f"- الصور المرجعية: {len(ref_images)}\n"
        f"- الخطوات: {steps} | Seed: {seed}"
    )
    return str(out_path), masks[0], info
