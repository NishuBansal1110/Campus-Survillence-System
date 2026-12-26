"""Export local PyTorch models (models/best.pt and yolov8n.pt) to ONNX for free-tier hosting.

After running this script, the deployed server only needs `onnxruntime` + `opencv-python-headless`
+ `numpy` (no PyTorch, Torchvision, or Ultralytics required at runtime).
"""

import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".ultralytics"))
os.makedirs(MODELS_DIR, exist_ok=True)


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class PyTorchOutrageUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = double_conv(4, 16)
        self.e2 = double_conv(16, 32)
        self.e3 = double_conv(32, 64)
        self.e4 = double_conv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d3 = double_conv(128 + 64, 64)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d2 = double_conv(64 + 32, 32)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d1 = double_conv(32 + 16, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        d3 = self.d3(torch.cat([self.up3(x4), x3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d3), x2], dim=1))
        d1 = self.d1(torch.cat([self.up1(d2), x1], dim=1))
        return torch.sigmoid(self.out(d1))


def export_outrage_unet():
    pt_path = os.path.join(MODELS_DIR, "best.pt")
    onnx_path = os.path.join(MODELS_DIR, "best.onnx")
    if not os.path.isfile(pt_path):
        print(f"[SKIP] {pt_path} not found.")
        return

    print(f"\n[1/2] Exporting {pt_path} -> {onnx_path}")
    model = PyTorchOutrageUNet()
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt)
    model.eval()

    dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["heatmap"],
    )
    try:
        torch.onnx.export(model, dummy, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, onnx_path, **export_kwargs)

    # Ensure single self-contained ONNX file
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Verify numerical accuracy & benchmark speed
    with torch.inference_mode():
        pt_out = model(dummy).numpy()
        model(dummy)
        t0 = time.perf_counter()
        for _ in range(15):
            model(dummy)
        pt_ms = (time.perf_counter() - t0) / 15 * 1000.0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy_np = dummy.numpy()
    ort_out = sess.run(None, {in_name: dummy_np})[0]
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, {in_name: dummy_np})
    ort_ms = (time.perf_counter() - t0) / 15 * 1000.0

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"  Size:       {os.path.getsize(pt_path)/1024/1024:.2f} MB (.pt) -> {os.path.getsize(onnx_path)/1024/1024:.2f} MB (.onnx)")
    print(f"  Max diff:   {max_diff:.6f} ({'OK' if max_diff < 1e-4 else 'CHECK'})")
    print(f"  Speed:      PyTorch {pt_ms:.1f} ms  |  ONNX Runtime {ort_ms:.1f} ms  ({pt_ms/ort_ms:.2f}x faster)")


def export_yolov8n(imgsz=416):
    candidates = [
        os.path.join(MODELS_DIR, "yolov8n.pt"),
        os.path.join(BASE_DIR, "yolov8n.pt"),
    ]
    pt_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not pt_path:
        print("[SKIP] yolov8n.pt not found.")
        return

    from ultralytics import YOLO

    onnx_target = os.path.join(MODELS_DIR, "yolov8n.onnx")
    classes_path = os.path.join(MODELS_DIR, "yolov8n_classes.json")
    print(f"\n[2/2] Exporting {pt_path} (imgsz={imgsz}) -> {onnx_target}")

    ym = YOLO(pt_path)
    # Save class label map so Ultralytics isn't needed at runtime
    names_map = {int(k): v for k, v in ym.names.items()}
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(names_map, f, indent=2)

    exported = ym.export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False, opset=17)
    if exported and os.path.abspath(exported) != os.path.abspath(onnx_target):
        if os.path.exists(onnx_target):
            os.remove(onnx_target)
        os.replace(exported, onnx_target)

    onnx_model = onnx.load(onnx_target)
    onnx.checker.check_model(onnx_model)

    # Benchmark PyTorch vs ONNX Runtime
    dummy_img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    with torch.inference_mode():
        ym.predict(dummy_img, imgsz=imgsz, verbose=False)
        t0 = time.perf_counter()
        for _ in range(10):
            ym.predict(dummy_img, imgsz=imgsz, verbose=False)
        pt_ms = (time.perf_counter() - t0) / 10 * 1000.0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_target, sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dummy_np = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    sess.run(None, {inp.name: dummy_np})
    t0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, {inp.name: dummy_np})
    ort_ms = (time.perf_counter() - t0) / 10 * 1000.0

    print(f"  Output:     {onnx_target} (input shape: {inp.shape})")
    print(f"  Classes:    {classes_path} ({len(names_map)} labels)")
    print(f"  Size:       {os.path.getsize(pt_path)/1024/1024:.2f} MB (.pt) -> {os.path.getsize(onnx_target)/1024/1024:.2f} MB (.onnx)")
    print(f"  Speed:      PyTorch {pt_ms:.1f} ms  |  ONNX Runtime {ort_ms:.1f} ms  ({pt_ms/ort_ms:.2f}x faster)")


if __name__ == "__main__":
    export_outrage_unet()
    export_yolov8n(imgsz=416)
    print("\nONNX export complete! Models are ready in models/.")
