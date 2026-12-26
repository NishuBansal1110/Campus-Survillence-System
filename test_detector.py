import time
from db import MongoDatabase, encode_frame_to_webp
from detector import CampusSurveillanceDetector

print("==========================================================")
print("  Testing Campus Surveillance Detector & MongoDB Pipeline")
print("==========================================================")

db = MongoDatabase()
print(f"MongoDB Connected:   {db.is_connected} ({db.db_name})")

detector = CampusSurveillanceDetector(db=db)
print(f"Loaded Model:        {detector.model_name}")
print(f"Model Type:          {detector.model_type}")
print(f"Total Model Classes: {len(detector.model_classes)}")

print("\nStarting optimized multi-threaded stream pipeline...")
detector.start_camera(0)
time.sleep(5)

telem = detector.get_telemetry()
print("\n--- Current Telemetry ---")
print(f"Stream Active:       {telem['is_running']}")
print(f"Camera Connected:    {telem['camera_connected']}")
print(f"Stream FPS:          {telem['stream_fps']}")
print(f"Inference FPS:       {telem['inference_fps']}")
print(f"Inference Latency:   {telem['latency_ms']} ms")
print(f"Resolution:          {telem['frame_width']}x{telem['frame_height']}")
print(f"Encoded JPEG Size:   {telem['encoded_frame_kb']} KB")
print(f"Threat Active:       {telem['threat_active']}")

seq, jpeg_data = detector.wait_for_encoded_frame(-1, timeout=2.0)
print(f"Stream Broadcast:    {'SUCCESS' if jpeg_data else 'FAILED'} (seq={seq}, {len(jpeg_data) if jpeg_data else 0} bytes)")

if detector._latest_annotated_frame is not None:
    webp_bytes, w, h = encode_frame_to_webp(detector._latest_annotated_frame, quality=75, max_width=960)
    print(f"WebP Encoding:       SUCCESS ({len(webp_bytes)/1024:.1f} KB, {w}x{h})")

detector.stop_camera()
print("\nAll checks completed!")
