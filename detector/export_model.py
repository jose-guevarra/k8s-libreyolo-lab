"""One-off: download the pretrained weights and convert them to ONNX."""
from pathlib import Path
from libreyolo import LibreYOLO

out = Path("/models/LibreYOLO9t.onnx")
if out.exists():
    print("already exported")
else:
    model = LibreYOLO("/models/LibreYOLO9t.pt", device="cpu")
    model.export(format="onnx", output_path=str(out))
    print("exported", out, out.stat().st_size, "bytes")
