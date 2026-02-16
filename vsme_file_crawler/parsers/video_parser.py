"""
Video parser using PySceneDetect for scene detection
and Whisper for audio transcription.
Produces hierarchical UniversalFileChunk v2 chunks.
"""

import uuid
from pathlib import Path
from typing import Generator, Optional, List, Dict

from vsme_file_crawler.config import CONFIG
from vsme_file_crawler.parsers.base_parser import BaseParser
from vsme_file_crawler.models.chunk import UniversalFileChunk
from vsme_file_crawler.models.metadata import FileMetadata

# Optional imports for video processing
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Try importing PySceneDetect
try:
    from scenedetect import SceneManager
    from scenedetect.detectors import ContentDetector
    from scenedetect.video_manager import VideoManager
except ImportError:
    SceneManager = None

# Try importing Whisper
try:
    import whisper
except ImportError:
    whisper = None

import base64
from io import BytesIO

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

config = CONFIG
openai_client = None
if HAS_OPENAI and config.is_azure_openai_configured():
    openai_client = OpenAI(
        api_key=config.azure_openai_key,
        base_url=config.azure_openai_api_base,
    )

def frame_to_base64(frame) -> str:
    if not HAS_PIL:
        return ""
    img = Image.fromarray(frame)
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def analyze_scene_with_openai(frame) -> Dict[str, str]:
    """
    Uses OpenAI vision model to generate:
    - visual_summary
    - visual_keywords
    """
    if not openai_client:
        return {"visual_summary": "Vision analysis not available", "visual_keywords": ""}
    
    image_b64 = frame_to_base64(frame)

    response = openai_client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You analyze video frames.\n"
                    "If text is visible, DO NOT transcribe it.\n"
                    "Describe visuals, diagrams, UI, charts, actions.\n"
                    "Return concise output."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Analyze this video scene image.\n"
                            "Return:\n"
                            "1. A 2–3 sentence summary\n"
                            "2. 5–10 keywords"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        },
                    },
                ],
            },
        ],
        max_tokens=300,
    )

    text = response.choices[0].message.content.strip()

    return {
        "visual_summary": text,
    }

def extract_scene_keyframe(
    video_path: Path,
    start_sec: float,
    end_sec: float
) -> Optional[np.ndarray]:
    if not HAS_CV2:
        return None
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    mid_time = (start_sec + end_sec) / 2
    cap.set(cv2.CAP_PROP_POS_MSEC, mid_time * 1000)

    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    return frame


def ocr_frame(frame: np.ndarray) -> str:
    if not HAS_CV2 or not HAS_TESSERACT:
        return ""
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray)

    text = pytesseract.image_to_string(pil_img)
    return text.strip()



class VideoParser(BaseParser):

    FILE_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def __init__(
        self,
        whisper_model: str = "base",
        scene_threshold: float = 27.0,
        min_scene_len: float = 1.0,
    ):
        self.whisper_model_name = whisper_model
        self.scene_threshold = scene_threshold
        self.min_scene_len = min_scene_len

        # Lazy load whisper model
        self.whisper_model = whisper.load_model(whisper_model) if whisper else None

    # -------------------------------------------------------------------------
    # Main parse
    # -------------------------------------------------------------------------
    def parse(self, file_path: Path, metadata: FileMetadata) -> Generator[UniversalFileChunk, None, None]:

        # Fallback: missing SceneDetect
        if SceneManager is None:
            yield self._fallback_scene(file_path, metadata)
            return

        # Fallback: missing Whisper
        if self.whisper_model is None:
            yield self._fallback_whisper(file_path, metadata)
            return

        # Root chunk for video file
        root_chunk_id = str(uuid.uuid4())

        root_chunk = UniversalFileChunk(
            chunk_id=root_chunk_id,
            root_id=file_path,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="video",
            path=str(file_path),
            range=None,  # videos will have multiple scene ranges

            text_content="",
            summary=None,
            entities=[],
            tags=["video_root"],
            sensitive=False,
            embedding_id=None,

            chunk_metadata={
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
                "parser": "video",
                "whisper_model": self.whisper_model_name,
            },

            children=[],
            schema_version="v2"
        )

        yield root_chunk

        # Process each scene
        for scene_index, (start_sec, end_sec, frame_start, frame_end) in enumerate(self._detect_scenes(file_path)):

            if end_sec - start_sec < self.min_scene_len:
                continue

            scene_chunk = self._transcribe_scene(
                    file_path=file_path,
                    metadata=metadata,
                    root_chunk_id=root_chunk_id,
                    scene_index=scene_index,
                    start=start_sec,
                    end=end_sec,
                    frame_start=frame_start,
                    frame_end=frame_end,
                )

            yield scene_chunk

    # -------------------------------------------------------------------------
    # Scene detection
    # -------------------------------------------------------------------------
    def _detect_scenes(self, file_path: Path) -> List[tuple]:
        video_manager = VideoManager([str(file_path)])
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=self.scene_threshold))

        video_manager.start()
        scene_manager.detect_scenes(video_manager)

        scene_list = scene_manager.get_scene_list()

        fps = video_manager.get_framerate()

        scenes = []
        for start, end in scene_list:
            start_sec = start.get_seconds()
            end_sec = end.get_seconds()

            # Compute frame numbers
            start_frame = int(start_sec * fps)
            end_frame = int(end_sec * fps)

            scenes.append((
                start_sec,
                end_sec,
                start_frame,
                end_frame
            ))

        video_manager.release()
        return scenes

    # -------------------------------------------------------------------------
    # Transcription for single scene
    # -------------------------------------------------------------------------
    def _transcribe_scene(
        self,
        file_path: Path,
        metadata: FileMetadata,
        root_chunk_id: str,
        scene_index: int,
        start: float,
        end: float,
        frame_start: int,
        frame_end: int,
    ) -> UniversalFileChunk:

        # ---------------- AUDIO ----------------
        whisper_result = self.whisper_model.transcribe(
            str(file_path),
            verbose=False,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        audio_text = whisper_result.get("text", "").strip()

        # ---------------- VISUAL OCR ----------------
        frame = extract_scene_keyframe(file_path, start, end)
        ocr_text = ""
        openai_summary = ""

        if frame is not None:
            ocr_text = ocr_frame(frame)

            # ---------------- OPENAI FALLBACK ----------------
            if not ocr_text:
                try:
                    openai_result = analyze_scene_with_openai(frame)
                    openai_summary = openai_result.get("visual_summary", "")
                except Exception as e:
                    openai_summary = f"[OPENAI VISION ERROR] {str(e)}"

        # ---------------- MERGE CONTENT ----------------
        parts = []

        if audio_text:
            parts.append(f"[AUDIO TRANSCRIPT]\n{audio_text}")

        if ocr_text:
            parts.append(f"[VISUAL TEXT]\n{ocr_text}")

        if openai_summary:
            parts.append(f"[VISUAL SUMMARY]\n{openai_summary}")

        if not parts:
            parts.append("[NO AUDIO OR VISUAL INFORMATION DETECTED]")

        combined_text = "\n\n".join(parts)

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=file_path,
            parent_chunk_id=root_chunk_id,
            level=(metadata.level or 0) + 1,
            chunk_index=scene_index,
            chunk_type="video_scene",
            path=f"{file_path}/scene-{scene_index}",

            range={
                "start_time": start,
                "end_time": end,
                "frame_start": frame_start,
                "frame_end": frame_end,
            },

            text_content=combined_text,
            summary=openai_summary if openai_summary else None,
            entities=[],
            tags=[
                "video_scene",
                "audio_present" if audio_text else "audio_missing",
                "ocr_present" if ocr_text else "ocr_missing",
                "openai_vision_used" if openai_summary else "openai_vision_unused",
            ],
            sensitive=False,
            embedding_id=None,

            chunk_metadata={
                "scene_index": scene_index,
                "scene_start_time": start,
                "scene_end_time": end,
                "duration_seconds": end - start,
                "audio_detected": bool(audio_text),
                "ocr_detected": bool(ocr_text),
                "openai_vision_used": bool(openai_summary),
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
            },

            children=[],
            schema_version="v2",
        )

    # -------------------------------------------------------------------------
    # Fallback: Missing SceneDetect
    # -------------------------------------------------------------------------
    def _fallback_scene(self, file_path: Path, metadata: FileMetadata):
        fallback_text = (
            "[VIDEO PARSER WARNING]\n"
            "scenedetect is not installed.\n"
            "Install using: pip install scenedetect\n"
            "Scene detection skipped."
        )

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=file_path,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="text",
            path=f"{file_path}/0",
            range=None,
            text_content=fallback_text,
            summary=None,
            entities=[],
            tags=["fallback", "scene_detect_missing"],
            sensitive=False,
            embedding_id=None,
            chunk_metadata={
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
            },
            children=[],
            schema_version="v2",
        )

    # -------------------------------------------------------------------------
    # Fallback: Missing Whisper
    # -------------------------------------------------------------------------
    def _fallback_whisper(self, file_path: Path, metadata: FileMetadata):

        fallback_text = (
            "[VIDEO PARSER WARNING]\n"
            "Whisper is not installed.\n"
            "Install using: pip install openai-whisper\n"
            "Audio transcription skipped."
        )

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=file_path,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="text",
            path=f"{file_path}/0",
            range=None,
            text_content=fallback_text,
            summary=None,
            entities=[],
            tags=["fallback", "whisper_missing"],
            sensitive=False,
            embedding_id=None,
            chunk_metadata={
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
            },
            children=[],
            schema_version="v2",
        )
