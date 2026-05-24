# YOLOv8 Live Detection Backend
# Save this as: C:\Users\Admin\Downloads\yolo\backend\backend.py
import os
import cv2
import numpy as np
import base64
import json
import time
from datetime import datetime
from typing import List, Dict
from pathlib import Path
import asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# ============ CONFIGURATION ============
BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
CUSTOM_MODEL_PATH = BASE_DIR / "model.safetensors"
FALLBACK_MODEL_PATH = BASE_DIR / "yolov8n.pt"

print(f"Looking for model at: {CUSTOM_MODEL_PATH}")
print(f"Model exists: {CUSTOM_MODEL_PATH.exists()}")

if not FALLBACK_MODEL_PATH.exists():
    print("ERROR: yolov8n.pt fallback not found!")
    print(f"Expected at: {FALLBACK_MODEL_PATH}")
    exit(1)

# ============ FASTAPI APP ============
app = FastAPI(
    title="YOLOv8 Live Detection",
    description="Real-time object detection with YOLOv8",
    version="1.0.0"
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ YOLO DETECTOR ============
class YOLODetector:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = None
        self.loaded_model_path = None
        self.class_names = self.get_coco_classes()
        self.load_model()
    
    def get_coco_classes(self):
        """COCO dataset 80 classes"""
        return [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        ]
    
    def load_model(self):
        """Load a supported YOLO model or fall back to the bundled baseline."""
        try:
            print(f"Loading model from: {self.model_path}")

            if self.model_path.suffix.lower() != ".pt":
                print(
                    f"Model format '{self.model_path.suffix}' is not supported by Ultralytics. "
                    f"Using fallback model: {FALLBACK_MODEL_PATH.name}"
                )
                self.model = YOLO(str(FALLBACK_MODEL_PATH))
                self.loaded_model_path = FALLBACK_MODEL_PATH
                print(f"Model loaded from fallback: {self.loaded_model_path}")
            else:
                self.model = YOLO(str(self.model_path))
                self.loaded_model_path = self.model_path
                print("Model loaded directly")
            
            # Quick test
            test_img = np.zeros((100, 100, 3), dtype=np.uint8)
            self.model(test_img, verbose=False)
            print("Model test passed!")
            
        except Exception as e:
            print(f"Model loading error: {e}")
            print(f"Using default YOLOv8n as fallback: {FALLBACK_MODEL_PATH}")
            self.model = YOLO(str(FALLBACK_MODEL_PATH))
            self.loaded_model_path = FALLBACK_MODEL_PATH
            self.class_names = self.model.names
    
    def detect(self, image: np.ndarray, confidence: float = 0.5):
        """Detect objects in image"""
        try:
            results = self.model(image, conf=confidence, iou=0.5, verbose=False)
            
            detections = []
            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    label = self.class_names[cls] if cls < len(self.class_names) else f"class_{cls}"
                    
                    detections.append({
                        "label": label,
                        "confidence": conf,
                        "bbox": [x1, y1, x2, y2],
                        "class_id": cls,
                        "width": x2 - x1,
                        "height": y2 - y1
                    })
            
            return detections, results
            
        except Exception as e:
            print(f"Detection error: {e}")
            return [], None

# Initialize detector
detector = YOLODetector(CUSTOM_MODEL_PATH)

# ============ WEBSOCKET MANAGER ============
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"New connection. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"Connection closed. Total: {len(self.active_connections)}")

manager = ConnectionManager()

# ============ HELPER FUNCTIONS ============
def decode_image(base64_str: str) -> np.ndarray:
    """Convert base64 to OpenCV image"""
    try:
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        
        img_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return img if img is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    except:
        return np.zeros((480, 640, 3), dtype=np.uint8)

# ============ API ROUTES ============
@app.get("/")
async def root():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)

    return {
        "status": "running",
        "service": "YOLOv8 Live Detection",
        "configured_model": CUSTOM_MODEL_PATH.name,
        "loaded_model": detector.loaded_model_path.name if detector.loaded_model_path else None,
        "model_loaded": detector.model is not None
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "connections": len(manager.active_connections)
    }

# ============ WEBSOCKET ENDPOINT ============
@app.websocket("/ws/detect")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    
    try:
        while True:
            # Get frame from frontend
            data = await websocket.receive_text()
            msg = json.loads(data)
            
            if msg.get("type") == "frame":
                start = time.time()
                
                # Decode image
                img = decode_image(msg["frame"])
                conf = msg.get("confidence", 0.5)
                
                # Detect objects
                detections, _ = detector.detect(img, conf)
                proc_time = (time.time() - start) * 1000
                fps = 1000 / proc_time if proc_time > 0 else 0
                
                # Send response
                await websocket.send_json({
                    "type": "detections",
                    "data": detections,
                    "count": len(detections),
                    "processing_time": round(proc_time, 2),
                    "fps": round(fps, 1)
                })
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)

# ============ START SERVER ============
if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*50)
    print("YOLOv8 Live Detection Backend")
    print("="*50)
    print(f"Configured model: {CUSTOM_MODEL_PATH.name}")
    print(f"Loaded model: {detector.loaded_model_path.name if detector.loaded_model_path else 'unknown'}")
    print(f"Status: {'Loaded' if detector.model else 'Failed'}")
    print(f"WebSocket: ws://localhost:8000/ws/detect")
    print(f"HTTP: http://localhost:8000")
    print("="*50 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )