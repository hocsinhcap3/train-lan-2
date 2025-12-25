"""
NHẬN DIỆN NGÔN NGỮ KÝ HIỆU A-Z - CHỈ LOAD MODEL, KHÔNG TRAIN
Phiên bản: Chỉ load file .h5 để demo
"""

import cv2
import numpy as np
import os
import sys
import time
import json
from collections import deque
from datetime import datetime

# ==================== KIỂM TRA VÀ IMPORT THƯ VIỆN ====================
print("="*70)
print("🤖 NHẬN DIỆN NGÔN NGỮ KÝ HIỆU - CHẾ ĐỘ DEMO")
print("="*70)

# Kiểm tra và import TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    print("✅ TensorFlow/Keras đã sẵn sàng")
    TF_AVAILABLE = True
except ImportError as e:
    print("❌ Lỗi import TensorFlow:", e)
    print("👉 Chạy lệnh: pip install tensorflow")
    TF_AVAILABLE = False
    sys.exit(1)

# Kiểm tra và import MediaPipe
try:
    import mediapipe as mp
    print("✅ MediaPipe đã sẵn sàng")
    
    # Xác định phiên bản MediaPipe
    if hasattr(mp, 'solutions'):
        MP_TYPE = 'solutions'
        print("   📦 Sử dụng Solutions API")
    else:
        MP_TYPE = 'tasks'
        print("   📦 Sử dụng Tasks API")
        
    MP_AVAILABLE = True
except ImportError as e:
    print("❌ Lỗi import MediaPipe:", e)
    print("👉 Chạy lệnh: pip install mediapipe")
    MP_AVAILABLE = False
    sys.exit(1)

# ==================== CẤU HÌNH HỆ THỐNG ====================
CONFIG = {
    # Cấu hình model
    'model_input_size': 28,
    'num_classes': 26,  # A-Z
    
    # Cấu hình MediaPipe
    'min_detection_confidence': 0.7,
    'min_tracking_confidence': 0.7,
    'num_hands': 1,
    
    # Cấu hình xử lý
    'hand_padding': 30,
    'confidence_threshold': 0.6,  # Giảm ngưỡng cho demo
    'smoothing_window': 5,
    'show_landmarks': True,
    'show_fps': True,
}

# Path file model - CHỈ LOAD, KHÔNG TRAIN
MODEL_SAVE_PATH = "sign_language_model.h5"
CONFIG_SAVE_PATH = "model_config.json"

# Labels A-Z
LABELS = [chr(i) for i in range(65, 91)]

# ==================== LOAD MODEL TỪ FILE ====================
def load_model_only():
    """CHỈ LOAD MODEL TỪ FILE, KHÔNG TRAIN"""
    print("\n📥 ĐANG LOAD MODEL TỪ FILE...")
    
    # Kiểm tra file model tồn tại
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"❌ KHÔNG TÌM THẤY FILE MODEL: {MODEL_SAVE_PATH}")
        print("👉 File model cần có tên: sign_language_model.h5")
        print("👉 Đặt file trong cùng thư mục với script này")
        sys.exit(1)
    
    try:
        # Load model từ file
        print(f"🔧 Đang load model từ: {MODEL_SAVE_PATH}")
        model = keras.models.load_model(MODEL_SAVE_PATH)
        
        # Kiểm tra số lớp của model
        num_classes = model.layers[-1].output_shape[-1]
        print(f"✅ Đã load model thành công")
        print(f"   • Số lớp: {num_classes}")
        print(f"   • Kích thước input: {model.input_shape}")
        
        # Kiểm tra config nếu có
        if os.path.exists(CONFIG_SAVE_PATH):
            try:
                with open(CONFIG_SAVE_PATH, 'r') as f:
                    config_data = json.load(f)
                if 'current_epoch' in config_data:
                    print(f"   • Epochs đã train: {config_data['current_epoch']}")
                if 'last_updated' in config_data:
                    print(f"   • Lần train cuối: {config_data['last_updated']}")
            except:
                pass
        
        return model
        
    except Exception as e:
        print(f"❌ LỖI KHI LOAD MODEL: {e}")
        print("👉 Kiểm tra file model có đúng định dạng .h5 không")
        print("👉 Có thể file model bị hỏng hoặc không tương thích")
        sys.exit(1)

# ==================== TIỀN XỬ LÝ ẢNH TAY ====================
def preprocess_hand_image(hand_roi):
    """Tiền xử lý ảnh vùng tay để đưa vào model"""
    if hand_roi.size == 0:
        return None
    
    try:
        # 1. Chuyển sang grayscale
        gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
        
        # 2. Làm mờ để giảm nhiễu
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 3. Áp dụng adaptive threshold
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # 4. Tìm contour lớn nhất (bàn tay)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if contours:
            # Lấy contour lớn nhất
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Tạo mask từ contour
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [largest_contour], -1, 255, -1)
            
            # Áp dụng mask
            hand_masked = cv2.bitwise_and(gray, gray, mask=mask)
        else:
            hand_masked = gray
        
        # 5. Cân bằng histogram
        hand_masked = cv2.equalizeHist(hand_masked)
        
        # 6. Resize về 28x28
        resized = cv2.resize(hand_masked, (28, 28), interpolation=cv2.INTER_AREA)
        
        # 7. Đảo màu nếu cần (giống MNIST: nền đen, chữ trắng)
        if np.mean(resized) > 128:
            resized = 255 - resized
        
        # 8. Chuẩn hóa về [0, 1]
        normalized = resized.astype('float32') / 255.0
        
        # 9. Reshape cho model
        return normalized.reshape(1, 28, 28, 1)
        
    except Exception as e:
        print(f"⚠️ Lỗi tiền xử lý: {e}")
        return None

# ==================== HỆ THỐNG NHẬN DIỆN ====================
class SignLanguageRecognizer:
    """Lớp chính nhận diện ngôn ngữ ký hiệu"""
    
    def __init__(self, model, mp, mp_type):
        self.model = model
        self.mp = mp
        self.mp_type = mp_type
        
        # Khởi tạo detector tay
        self.detector = self._init_hand_detector()
        
        # Biến theo dõi
        self.prediction_history = deque(maxlen=CONFIG['smoothing_window'])
        self.fps_history = deque(maxlen=30)
        self.frame_count = 0
        self.start_time = time.time()
        self.last_prediction_time = time.time()
        
        # Màu sắc hiển thị
        self.COLORS = {
            'high_confidence': (0, 255, 0),    # Xanh lá
            'medium_confidence': (0, 255, 255), # Vàng
            'low_confidence': (0, 165, 255),    # Cam
            'landmarks': (255, 0, 0),          # Xanh dương
            'text': (255, 255, 255),           # Trắng
            'fps': (255, 255, 0)               # Vàng chanh
        }
    
    def _init_hand_detector(self):
        """Khởi tạo MediaPipe hand detector"""
        if self.mp_type == 'solutions':
            # Phiên bản cũ (solutions)
            return mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=CONFIG['num_hands'],
                min_detection_confidence=CONFIG['min_detection_confidence'],
                min_tracking_confidence=CONFIG['min_tracking_confidence']
            )
        else:
            # Phiên bản mới (tasks)
            try:
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision as mp_vision
                
                base_options = mp_tasks.BaseOptions(model_asset_path=None)
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=CONFIG['num_hands'],
                    min_hand_detection_confidence=CONFIG['min_detection_confidence'],
                    min_tracking_confidence=CONFIG['min_tracking_confidence']
                )
                return mp_vision.HandLandmarker.create_from_options(options)
            except:
                print("⚠️ Không thể khởi tạo Tasks API, thử Solutions API...")
                return mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=CONFIG['num_hands'],
                    min_detection_confidence=CONFIG['min_detection_confidence'],
                    min_tracking_confidence=CONFIG['min_tracking_confidence']
                )
    
    def get_hand_bounding_box(self, landmarks, img_shape):
        """Tính bounding box từ landmarks"""
        h, w = img_shape[:2]
        
        # Lấy tọa độ
        if self.mp_type == 'solutions':
            x_coords = [lm.x for lm in landmarks.landmark]
            y_coords = [lm.y for lm in landmarks.landmark]
        else:
            x_coords = [lm.x for lm in landmarks]
            y_coords = [lm.y for lm in landmarks]
        
        # Tính min/max
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Chuyển đổi sang pixel
        padding = CONFIG['hand_padding']
        x1 = max(0, int(x_min * w) - padding)
        y1 = max(0, int(y_min * h) - padding)
        x2 = min(w, int(x_max * w) + padding)
        y2 = min(h, int(y_max * h) + padding)
        
        # Đảm bảo kích thước tối thiểu
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            x_center = (x1 + x2) // 2
            y_center = (y1 + y2) // 2
            size = max(40, (x2 - x1), (y2 - y1))
            x1 = max(0, x_center - size // 2)
            x2 = min(w, x_center + size // 2)
            y1 = max(0, y_center - size // 2)
            y2 = min(h, y_center + size // 2)
        
        return x1, y1, x2, y2
    
    def smooth_prediction(self, current_label, current_confidence):
        """Làm mượt dự đoán bằng voting"""
        # Thêm dự đoán hiện tại vào lịch sử
        self.prediction_history.append((current_label, current_confidence))
        
        # Cần có đủ lịch sử
        if len(self.prediction_history) < 3:
            return None, 0
        
        # Đếm phiếu bầu
        from collections import Counter
        labels = [item[0] for item in self.prediction_history]
        confidences = [item[1] for item in self.prediction_history]
        
        # Tìm label phổ biến nhất
        label_counts = Counter(labels)
        most_common_label, most_common_count = label_counts.most_common(1)[0]
        
        # Phải chiếm đa số (>50%)
        if most_common_count > len(self.prediction_history) * 0.5:
            # Tính độ tin cậy trung bình cho label này
            relevant_confidences = [
                conf for label, conf in zip(labels, confidences)
                if label == most_common_label
            ]
            avg_confidence = np.mean(relevant_confidences)
            
            # Kiểm tra ngưỡng tin cậy
            if avg_confidence >= CONFIG['confidence_threshold']:
                return most_common_label, avg_confidence
        
        return None, 0
    
    def draw_detection(self, frame, bbox, label, confidence, landmarks=None):
        """Vẽ kết quả nhận diện lên frame"""
        x1, y1, x2, y2 = bbox
        
        # Chọn màu dựa trên độ tin cậy
        if confidence > 0.75:
            color = self.COLORS['high_confidence']
        elif confidence > 0.5:
            color = self.COLORS['medium_confidence']
        else:
            color = self.COLORS['low_confidence']
        
        # Vẽ bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Vẽ landmarks nếu bật
        if landmarks and CONFIG['show_landmarks']:
            if self.mp_type == 'solutions':
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_utils.DrawingSpec(
                        color=self.COLORS['landmarks'], thickness=2, circle_radius=3
                    ),
                    mp.solutions.drawing_utils.DrawingSpec(
                        color=(0, 255, 255), thickness=2
                    )
                )
            else:
                # Vẽ thủ công cho Tasks API
                h, w = frame.shape[:2]
                for lm in landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    cv2.circle(frame, (x, y), 3, self.COLORS['landmarks'], -1)
        
        # Vẽ nhãn và độ tin cậy
        label_text = f"{label} ({confidence:.0%})"
        
        # Tính kích thước text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )
        
        # Vẽ background cho text
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        
        # Vẽ text
        cv2.putText(
            frame, label_text,
            (x1 + 5, y1 - 5),
            font, font_scale,
            self.COLORS['text'],
            thickness
        )
        
        return frame
    
    def process_frame(self, frame):
        """Xử lý một frame ảnh"""
        # Lật frame cho tự nhiên
        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
        
        # Chuyển sang RGB cho MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        try:
            # Phát hiện tay
            if self.mp_type == 'solutions':
                results = self.detector.process(rgb_frame)
                hand_landmarks_list = results.multi_hand_landmarks if results.multi_hand_landmarks else []
            else:
                from mediapipe.tasks.python import vision as mp_vision
                mp_image = mp_vision.Image(data=rgb_frame)
                detection_result = self.detector.detect(mp_image)
                hand_landmarks_list = detection_result.hand_landmarks if detection_result.hand_landmarks else []
            
            # Xử lý từng bàn tay
            for hand_landmarks in hand_landmarks_list:
                # Lấy bounding box
                bbox = self.get_hand_bounding_box(hand_landmarks, frame.shape)
                x1, y1, x2, y2 = bbox
                
                # Crop vùng tay
                hand_roi = frame[y1:y2, x1:x2]
                
                if hand_roi.size > 0 and hand_roi.shape[0] > 20 and hand_roi.shape[1] > 20:
                    # Tiền xử lý
                    processed = preprocess_hand_image(hand_roi)
                    
                    if processed is not None:
                        # Dự đoán
                        predictions = self.model.predict(processed, verbose=0)[0]
                        pred_idx = np.argmax(predictions)
                        confidence = predictions[pred_idx]
                        
                        if pred_idx < len(LABELS):
                            current_label = LABELS[pred_idx]
                            
                            # Làm mượt dự đoán
                            final_label, final_confidence = self.smooth_prediction(
                                current_label, confidence
                            )
                            
                            # Vẽ kết quả nếu có
                            if final_label:
                                display_frame = self.draw_detection(
                                    display_frame, bbox, final_label, 
                                    final_confidence, hand_landmarks
                                )
                                
                                # Hiển thị trên console (mỗi 2 giây)
                                current_time = time.time()
                                if current_time - self.last_prediction_time > 2.0:
                                    print(f"📱 Nhận diện: {final_label} ({final_confidence:.0%})")
                                    self.last_prediction_time = current_time
        
        except Exception as e:
            # Bỏ qua lỗi nhỏ
            pass
        
        return display_frame
    
    def run(self):
        """Chạy hệ thống nhận diện chính"""
        print("\n" + "="*60)
        print("🎮 BẮT ĐẦU DEMO NHẬN DIỆN")
        print("="*60)
        print("📋 HƯỚNG DẪN:")
        print("  • Đưa tay vào khung hình webcam")
        print("  • Giữ tay ổn định để nhận diện")
        print("  • Các phím điều khiển:")
        print("    [Q/ESC] Thoát chương trình")
        print("    [L]     Bật/Tắt landmarks")
        print("    [+/-]   Tăng/Giảm ngưỡng tin cậy")
        print("    [R]     Reset lịch sử dự đoán")
        print("="*60)
        
        # Mở webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ KHÔNG THỂ MỞ WEBCAM!")
            print("👉 Kiểm tra webcam và thử lại")
            return
        
        print("✅ Webcam đã sẵn sàng")
        print("🎬 Đang bắt đầu nhận diện...")
        
        try:
            while True:
                # Đọc frame
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Không thể đọc frame từ webcam")
                    break
                
                self.frame_count += 1
                
                # Xử lý frame
                processed_frame = self.process_frame(frame)
                
                # Tính FPS
                current_time = time.time()
                fps = 1.0 / (current_time - self.start_time)
                self.start_time = current_time
                self.fps_history.append(fps)
                
                # Hiển thị FPS
                if CONFIG['show_fps'] and self.fps_history:
                    avg_fps = np.mean(self.fps_history)
                    fps_text = f"FPS: {avg_fps:.1f}"
                    cv2.putText(
                        processed_frame, fps_text,
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, self.COLORS['fps'], 2
                    )
                
                # Hiển thị thông tin mode
                mode_text = "DEMO MODE - CHỈ NHẬN DIỆN"
                cv2.putText(
                    processed_frame, mode_text,
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (100, 255, 100), 1
                )
                
                # Hiển thị ngưỡng
                threshold_text = f"Ngưỡng: {CONFIG['confidence_threshold']:.0%}"
                cv2.putText(
                    processed_frame, threshold_text,
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 200, 0), 1
                )
                
                # Hiển thị hướng dẫn
                help_text = "Q: Thoát | L: Landmarks | +/-: Điều chỉnh"
                cv2.putText(
                    processed_frame, help_text,
                    (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1
                )
                
                # Hiển thị frame
                cv2.imshow("Sign Language Recognition - DEMO", processed_frame)
                
                # Xử lý phím
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # 'q' hoặc ESC
                    print("\n👋 Đang thoát chương trình...")
                    break
                    
                elif key == ord('l'):
                    CONFIG['show_landmarks'] = not CONFIG['show_landmarks']
                    status = "BẬT" if CONFIG['show_landmarks'] else "TẮT"
                    print(f"🔧 Chế độ landmarks: {status}")
                    
                elif key == ord('+'):
                    CONFIG['confidence_threshold'] = min(0.95, CONFIG['confidence_threshold'] + 0.05)
                    print(f"⚙️ Ngưỡng tin cậy: {CONFIG['confidence_threshold']:.0%}")
                    
                elif key == ord('-'):
                    CONFIG['confidence_threshold'] = max(0.3, CONFIG['confidence_threshold'] - 0.05)
                    print(f"⚙️ Ngưỡng tin cậy: {CONFIG['confidence_threshold']:.0%}")
                    
                elif key == ord('r'):
                    self.prediction_history.clear()
                    print("🔄 Đã reset lịch sử dự đoán")
                    
                elif key == ord('s'):
                    # Lưu ảnh chụp màn hình
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"sign_demo_{timestamp}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"📸 Đã lưu ảnh: {filename}")
        
        except KeyboardInterrupt:
            print("\n⚠️ Ngắt bởi người dùng (Ctrl+C)")
        
        finally:
            # Giải phóng tài nguyên
            cap.release()
            cv2.destroyAllWindows()
            
            # Hiển thị thống kê cuối cùng
            print("\n" + "="*60)
            print("📈 THỐNG KÊ DEMO")
            print("="*60)
            print(f"   Tổng số frame xử lý: {self.frame_count}")
            print(f"   FPS trung bình: {np.mean(self.fps_history) if self.fps_history else 0:.1f}")
            print("="*60)
            print("✅ Demo đã kết thúc")

# ==================== CHƯƠNG TRÌNH CHÍNH ====================
def main():
    """Hàm chính - CHỈ LOAD, KHÔNG TRAIN"""
    print("\n🚀 ĐANG KHỞI ĐỘNG CHẾ ĐỘ DEMO...")
    
    # 1. Load model từ file (KHÔNG TRAIN)
    print("\n🔄 Bước 1/2: Load model từ file")
    model = load_model_only()
    
    # 2. Khởi tạo và chạy hệ thống nhận diện
    print("\n🔄 Bước 2/2: Khởi chạy webcam")
    recognizer = SignLanguageRecognizer(model, mp, MP_TYPE)
    recognizer.run()

# ==================== CHẠY CHƯƠNG TRÌNH ====================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        print("\n💡 KIỂM TRA:")
        print("1. Đã có file 'sign_language_model.h5' trong thư mục chưa?")
        print("2. Kiểm tra webcam có hoạt động không")
        print("3. Đảm bảo đã cài đủ thư viện")
        input("\nNhấn Enter để thoát...")