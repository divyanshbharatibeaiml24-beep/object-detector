// YOLOv8 Web Detection - Frontend Application
class YOLODetectionApp {
    constructor() {
        // DOM Elements
        this.videoElement = document.getElementById('videoElement');
        this.canvasElement = document.getElementById('canvasElement');
        this.ctx = this.canvasElement.getContext('2d');
        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.screenshotBtn = document.getElementById('screenshotBtn');
        this.fullscreenBtn = document.getElementById('fullscreenBtn');
        this.flipCameraBtn = document.getElementById('flipCamera');
        this.clearDetectionsBtn = document.getElementById('clearDetections');
        this.confidenceSlider = document.getElementById('confidenceSlider');
        this.confidenceText = document.getElementById('confidenceText');
        this.classFilter = document.getElementById('classFilter');
        this.cameraSelect = document.getElementById('cameraSelect');
        this.resolutionSelect = document.getElementById('resolutionSelect');
        
        // Status Elements
        this.connectionStatus = document.getElementById('connectionStatus');
        this.statusDot = this.connectionStatus.querySelector('.status-dot');
        this.statusText = this.connectionStatus.querySelector('.status-text');
        this.fpsValue = document.getElementById('fpsValue');
        this.objectCount = document.getElementById('objectCount');
        this.processingTime = document.getElementById('processingTime');
        this.totalDetections = document.getElementById('totalDetections');
        this.fpsStat = document.getElementById('fpsStat');
        this.confidenceValue = document.getElementById('confidenceValue');
        this.currentDetections = document.getElementById('currentDetections');
        this.trackedDetections = document.getElementById('trackedDetections');
        this.backendStatus = document.getElementById('backendStatus');
        this.latencyValue = document.getElementById('latencyValue');
        
        // Modals
        this.screenshotModal = document.getElementById('screenshotModal');
        this.logsModal = document.getElementById('logsModal');
        this.screenshotCanvas = document.getElementById('screenshotCanvas');
        this.screenshotCtx = this.screenshotCanvas.getContext('2d');
        this.logsContainer = document.getElementById('logsContainer');
        
        // State Variables
        this.stream = null;
        this.ws = null;
        this.isDetecting = false;
        this.isConnected = false;
        this.cameras = [];
        this.currentCameraId = null;
        this.shouldFlip = false;
        this.detectionHistory = [];
        this.logs = [];
        this.frameCount = 0;
        this.lastFpsTime = performance.now();
        this.currentFps = 0;
        this.classes = [];
        this.filteredClasses = new Set(['all']);
        
        // Detection Colors
        this.colors = [
            '#FF3838', '#FF9D97', '#FF701F', '#FFB21D', '#CFD231',
            '#48F90A', '#92CC17', '#3DDB86', '#1A9334', '#00D4BB',
            '#2C99A8', '#00C2FF', '#344593', '#6473FF', '#0018EC',
            '#8438FF', '#520085', '#CB38FF', '#FF95C8', '#FF37C7'
        ];
        
        // COCO Class Names (YOLOv8 default)
        this.CLASS_NAMES = [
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
        ];
        
        // Initialize
        this.init();
    }
    
    async init() {
        this.log('System initialized', 'info');
        this.setupEventListeners();
        await this.loadCameraList();
        this.populateClassFilter();
        this.startFpsCounter();
        this.updateUI();
    }
    
    setupEventListeners() {
        // Control Buttons
        this.startBtn.addEventListener('click', () => this.startDetection());
        this.stopBtn.addEventListener('click', () => this.stopDetection());
        this.screenshotBtn.addEventListener('click', () => this.captureScreenshot());
        this.fullscreenBtn.addEventListener('click', () => this.toggleFullscreen());
        this.flipCameraBtn.addEventListener('click', () => this.flipCamera());
        this.clearDetectionsBtn.addEventListener('click', () => this.clearDetections());
        
        // Settings
        this.confidenceSlider.addEventListener('input', (e) => {
            const value = e.target.value / 100;
            this.confidenceText.textContent = value.toFixed(2);
            this.confidenceValue.textContent = value.toFixed(2);
        });
        
        this.classFilter.addEventListener('change', (e) => {
            this.filteredClasses = new Set(
                Array.from(e.target.selectedOptions).map(opt => opt.value)
            );
            this.log(`Class filter updated: ${Array.from(this.filteredClasses).join(', ')}`, 'info');
        });
        
        // Camera Settings
        this.cameraSelect.addEventListener('change', (e) => {
            if (e.target.value) {
                this.switchCamera(e.target.value);
            }
        });
        
        this.resolutionSelect.addEventListener('change', () => {
            if (this.isDetecting) {
                this.restartCamera();
            }
        });
        
        // Color Options
        document.querySelectorAll('.color-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                document.querySelectorAll('.color-btn').forEach(b => b.classList.remove('active'));
                e.target.closest('.color-btn').classList.add('active');
            });
        });
        
        // Modal Controls
        document.querySelectorAll('.close-modal').forEach(btn => {
            btn.addEventListener('click', () => this.closeModals());
        });
        
        document.getElementById('downloadScreenshot').addEventListener('click', () => {
            this.downloadScreenshot();
        });
        
        document.getElementById('clearLogs').addEventListener('click', () => {
            this.clearLogs();
        });
        
        // Help and Logs buttons
        document.getElementById('helpBtn').addEventListener('click', () => {
            alert('YOLOv8 Live Detection Help:\n\n1. Click "Start Detection" to begin\n2. Adjust confidence threshold as needed\n3. Filter specific object classes\n4. Use camera settings to switch cameras\n5. Click screenshot to capture current frame');
        });
        
        document.getElementById('logsBtn').addEventListener('click', () => {
            this.showLogsModal();
        });
        
        // Handle window resize
        window.addEventListener('resize', () => {
            if (this.videoElement.srcObject) {
                this.resizeCanvas();
            }
        });
        
        // Handle page unload
        window.addEventListener('beforeunload', () => {
            this.stopDetection();
        });
    }
    
    async loadCameraList() {
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            this.cameras = devices.filter(device => device.kind === 'videoinput');
            
            this.cameraSelect.innerHTML = '';
            this.cameras.forEach((camera, index) => {
                const option = document.createElement('option');
                option.value = camera.deviceId;
                option.text = camera.label || `Camera ${index + 1}`;
                this.cameraSelect.appendChild(option);
            });
            
            if (this.cameras.length > 0) {
                this.currentCameraId = this.cameras[0].deviceId;
                this.cameraSelect.value = this.currentCameraId;
            }
            
            this.log(`Found ${this.cameras.length} camera(s)`, 'success');
        } catch (error) {
            this.log(`Error loading cameras: ${error.message}`, 'error');
        }
    }
    
    populateClassFilter() {
        this.classFilter.innerHTML = '<option value="all" selected>All Classes</option>';
        this.CLASS_NAMES.forEach((className, index) => {
            const option = document.createElement('option');
            option.value = index.toString();
            option.text = `${index}: ${className}`;
            this.classFilter.appendChild(option);
        });
    }
    
    async startDetection() {
        try {
            this.log('Starting detection...', 'info');
            
            // Get camera constraints
            const resolution = this.resolutionSelect.value.split('x');
            const constraints = {
                video: {
                    deviceId: this.currentCameraId ? { exact: this.currentCameraId } : undefined,
                    width: { ideal: parseInt(resolution[0]) },
                    height: { ideal: parseInt(resolution[1]) },
                    facingMode: this.shouldFlip ? 'user' : 'environment'
                },
                audio: false
            };
            
            // Get camera stream
            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.videoElement.srcObject = this.stream;
            
            // Wait for video to be ready
            await new Promise((resolve) => {
                this.videoElement.onloadedmetadata = () => {
                    this.resizeCanvas();
                    resolve();
                };
            });
            
            // Connect to WebSocket
            this.connectWebSocket();
            
            // Update UI state
            this.startBtn.disabled = true;
            this.stopBtn.disabled = false;
            this.setConnectionStatus('Connecting...', 'warning');
            
            this.log('Camera started successfully', 'success');
            
        } catch (error) {
            this.log(`Error starting camera: ${error.message}`, 'error');
            alert('Cannot access camera. Please check permissions and make sure no other application is using the camera.');
            this.stopDetection();
        }
    }
    
    connectWebSocket() {
        const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const backendHost = window.location.host || 'localhost:8000';
        this.ws = new WebSocket(`${wsProtocol}//${backendHost}/ws/detect`);
        
        this.ws.onopen = () => {
            this.log('Connected to backend server', 'success');
            this.isConnected = true;
            this.isDetecting = true;
            this.setConnectionStatus('Connected', 'success');
            this.backendStatus.textContent = 'Connected';
            this.backendStatus.style.color = '#2ed573';
            
            // Start sending frames
            this.sendFrames();
        };
        
        this.ws.onmessage = (event) => {
            const startTime = performance.now();
            
            try {
                const data = JSON.parse(event.data);
                
                if (data.type === 'detections') {
                    this.processDetections(data);
                    
                    // Calculate latency
                    const latency = performance.now() - startTime;
                    this.latencyValue.textContent = `${Math.round(latency)} ms`;
                } else if (data.type === 'error') {
                    this.log(`Server error: ${data.error}`, 'error');
                }
            } catch (error) {
                this.log(`Error parsing message: ${error.message}`, 'error');
            }
        };
        
        this.ws.onerror = (error) => {
            this.log(`WebSocket error: ${error.message}`, 'error');
            this.setConnectionStatus('Connection Error', 'error');
            this.backendStatus.textContent = 'Error';
            this.backendStatus.style.color = '#ff4757';
        };
        
        this.ws.onclose = () => {
            this.log('Disconnected from backend', 'warning');
            this.isConnected = false;
            this.isDetecting = false;
            this.setConnectionStatus('Disconnected', 'error');
            this.backendStatus.textContent = 'Disconnected';
            this.backendStatus.style.color = '#ff4757';
        };
    }
    
    async sendFrames() {
        if (!this.isDetecting || !this.isConnected || this.ws.readyState !== WebSocket.OPEN) {
            return;
        }
        
        // Increment frame counter for FPS calculation
        this.frameCount++;
        
        // Draw video frame to canvas
        this.ctx.save();
        if (this.shouldFlip) {
            this.ctx.translate(this.canvasElement.width, 0);
            this.ctx.scale(-1, 1);
        }
        this.ctx.drawImage(this.videoElement, 0, 0, this.canvasElement.width, this.canvasElement.height);
        this.ctx.restore();
        
        // Convert canvas to base64
        const imageData = this.canvasElement.toDataURL('image/jpeg', 0.8);
        
        // Send to backend
        this.ws.send(JSON.stringify({
            type: 'frame',
            frame: imageData,
            confidence: parseFloat(this.confidenceText.textContent)
        }));
        
        // Schedule next frame (limit to ~10 FPS to avoid overwhelming backend)
        setTimeout(() => this.sendFrames(), 100);
    }
    
    processDetections(data) {
        // Update statistics
        this.processingTime.textContent = `${data.processing_time} ms`;
        this.objectCount.textContent = data.count;
        this.currentDetections.textContent = data.count;
        
        // Update total detections
        const currentTotal = parseInt(this.totalDetections.textContent) || 0;
        this.totalDetections.textContent = currentTotal + data.count;
        
        // Clear previous drawings
        this.ctx.clearRect(0, 0, this.canvasElement.width, this.canvasElement.height);
        
        // Draw video frame
        this.ctx.save();
        if (this.shouldFlip) {
            this.ctx.translate(this.canvasElement.width, 0);
            this.ctx.scale(-1, 1);
        }
        this.ctx.drawImage(this.videoElement, 0, 0, this.canvasElement.width, this.canvasElement.height);
        this.ctx.restore();
        
        // Draw detections
        const filteredDetections = data.data.filter(det => {
            return this.filteredClasses.has('all') || 
                   this.filteredClasses.has(det.class_id.toString());
        });
        
        filteredDetections.forEach(detection => {
            this.drawDetection(detection);
            this.addDetectionToHistory(detection);
        });
        
        // Update detections list in UI
        this.updateDetectionsList(filteredDetections);
    }
    
    drawDetection(detection) {
        const [x1, y1, x2, y2] = detection.bbox;
        const label = detection.label || `Class ${detection.class_id}`;
        const confidence = detection.confidence;
        const classId = detection.class_id;
        
        // Choose color based on class
        const color = this.colors[classId % this.colors.length];
        
        // Draw bounding box
        this.ctx.strokeStyle = color;
        this.ctx.lineWidth = 3;
        this.ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        
        // Draw label background
        const text = `${label} ${(confidence * 100).toFixed(1)}%`;
        const textWidth = this.ctx.measureText(text).width;
        
        this.ctx.fillStyle = color;
        this.ctx.fillRect(x1, y1 - 25, textWidth + 10, 25);
        
        // Draw label text
        this.ctx.fillStyle = 'white';
        this.ctx.font = 'bold 14px Arial';
        this.ctx.fillText(text, x1 + 5, y1 - 7);
        
        // Draw class ID
        this.ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
        this.ctx.font = '12px Arial';
        this.ctx.fillText(`ID: ${classId}`, x1 + 5, y1 + 15);
    }
    
    addDetectionToHistory(detection) {
        const timestamp = Date.now();
        this.detectionHistory.push({
            ...detection,
            timestamp
        });
        
        // Keep only last 1000 detections
        if (this.detectionHistory.length > 1000) {
            this.detectionHistory = this.detectionHistory.slice(-1000);
        }
        
        this.trackedDetections.textContent = this.detectionHistory.length;
    }
    
    updateDetectionsList(detections) {
        const detectionsList = document.getElementById('detectionsList');
        
        if (detections.length === 0) {
            detectionsList.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-search"></i>
                    <p>No objects detected</p>
                    <small>Try adjusting confidence threshold</small>
                </div>
            `;
            return;
        }
        
        // Sort by confidence (highest first)
        detections.sort((a, b) => b.confidence - a.confidence);
        
        // Update list
        detectionsList.innerHTML = detections.slice(0, 10).map(det => {
            const color = this.colors[det.class_id % this.colors.length];
            return `
                <div class="detection-item" style="border-left-color: ${color}">
                    <div class="detection-header">
                        <span class="detection-label">${det.label || `Class ${det.class_id}`}</span>
                        <span class="detection-confidence">${(det.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="detection-info">
                        Position: ${det.bbox.map(v => Math.round(v)).join(', ')}<br>
                        Class ID: ${det.class_id} | Area: ${Math.round((det.width || 0) * (det.height || 0))}px²
                    </div>
                </div>
            `;
        }).join('');
    }
    
    stopDetection() {
        this.log('Stopping detection...', 'info');
        
        this.isDetecting = false;
        this.isConnected = false;
        
        // Close WebSocket
        if (this.ws) {
            this.ws.close();
            this.ws = null;
        }
        
        // Stop camera stream
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        
        // Clear canvas
        this.ctx.clearRect(0, 0, this.canvasElement.width, this.canvasElement.height);
        
        // Update UI
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
        this.setConnectionStatus('Disconnected', 'error');
        this.backendStatus.textContent = 'Disconnected';
        this.backendStatus.style.color = '#ff4757';
        
        this.log('Detection stopped', 'warning');
    }
    
    async switchCamera(deviceId) {
        this.currentCameraId = deviceId;
        
        if (this.isDetecting) {
            await this.restartCamera();
        }
        
        this.log(`Switched to camera: ${deviceId}`, 'info');
    }
    
    async restartCamera() {
        if (this.isDetecting) {
            this.stopDetection();
            await new Promise(resolve => setTimeout(resolve, 500));
            await this.startDetection();
        }
    }
    
    flipCamera() {
        this.shouldFlip = !this.shouldFlip;
        this.log(`Camera flip: ${this.shouldFlip ? 'Front' : 'Back'}`, 'info');
        
        if (this.isDetecting) {
            this.restartCamera();
        }
    }
    
    resizeCanvas() {
        this.canvasElement.width = this.videoElement.videoWidth;
        this.canvasElement.height = this.videoElement.videoHeight;
    }
    
    captureScreenshot() {
        if (!this.videoElement.srcObject) {
            alert('Please start detection first');
            return;
        }
        
        // Set screenshot canvas size
        this.screenshotCanvas.width = this.canvasElement.width;
        this.screenshotCanvas.height = this.canvasElement.height;
        
        // Draw current frame with detections
        this.screenshotCtx.drawImage(this.canvasElement, 0, 0);
        
        // Show modal
        this.screenshotModal.classList.add('active');
        
        this.log('Screenshot captured', 'success');
    }
    
    downloadScreenshot() {
        const link = document.createElement('a');
        link.download = `yolo-detection-${Date.now()}.png`;
        link.href = this.screenshotCanvas.toDataURL('image/png');
        link.click();
        
        this.log('Screenshot downloaded', 'success');
    }
    
    toggleFullscreen() {
        if (!document.fullscreenElement) {
            this.videoElement.requestFullscreen().catch(err => {
                this.log(`Error entering fullscreen: ${err.message}`, 'error');
            });
        } else {
            document.exitFullscreen();
        }
    }
    
    clearDetections() {
        this.detectionHistory = [];
        this.trackedDetections.textContent = '0';
        
        const detectionsList = document.getElementById('detectionsList');
        detectionsList.innerHTML = `
            <div class="empty-state">
                <i class="fas fa-search"></i>
                <p>No objects detected yet</p>
                <small>Start detection to see objects here</small>
            </div>
        `;
        
        this.log('Detection history cleared', 'info');
    }
    
    setConnectionStatus(text, type) {
        this.statusText.textContent = text;
        this.statusDot.className = 'status-dot';
        
        switch (type) {
            case 'success':
                this.statusDot.classList.add('connected');
                break;
            case 'warning':
                this.statusDot.style.background = '#ffa500';
                break;
            case 'error':
                this.statusDot.style.background = '#ff4757';
                break;
            default:
                this.statusDot.style.background = '#ffa500';
        }
    }
    
    startFpsCounter() {
        const calculateFps = () => {
            const now = performance.now();
            const elapsed = now - this.lastFpsTime;
            
            if (elapsed >= 1000) {
                this.currentFps = Math.round((this.frameCount * 1000) / elapsed);
                this.fpsValue.textContent = this.currentFps;
                this.fpsStat.textContent = this.currentFps;
                this.frameCount = 0;
                this.lastFpsTime = now;
            }
            
            requestAnimationFrame(calculateFps);
        };
        
        calculateFps();
    }
    
    log(message, type = 'info') {
        const timestamp = new Date().toLocaleTimeString();
        const logEntry = {
            timestamp,
            message,
            type
        };
        
        this.logs.push(logEntry);
        
        // Keep only last 100 logs
        if (this.logs.length > 100) {
            this.logs = this.logs.slice(-100);
        }
        
        // Update logs display if modal is open
        if (this.logsModal.classList.contains('active')) {
            this.updateLogsDisplay();
        }
        
        // Console log
        console.log(`[${timestamp}] ${type.toUpperCase()}: ${message}`);
    }
    
    updateLogsDisplay() {
        this.logsContainer.innerHTML = this.logs.map(log => `
            <div class="log-entry ${log.type}">
                <span class="log-time">[${log.timestamp}]</span>
                <span class="log-message">${log.message}</span>
            </div>
        `).join('');
        
        // Scroll to bottom
        this.logsContainer.scrollTop = this.logsContainer.scrollHeight;
    }
    
    showLogsModal() {
        this.updateLogsDisplay();
        this.logsModal.classList.add('active');
    }
    
    clearLogs() {
        this.logs = [];
        this.updateLogsDisplay();
        this.log('Logs cleared', 'info');
    }
    
    closeModals() {
        this.screenshotModal.classList.remove('active');
        this.logsModal.classList.remove('active');
    }
    
    updateUI() {
        // Update any dynamic UI elements
        requestAnimationFrame(() => this.updateUI());
    }
}

// Initialize application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.app = new YOLODetectionApp();
    console.log('🚀 YOLOv8 Live Detection App Initialized!');
});