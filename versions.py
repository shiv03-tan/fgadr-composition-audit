"""Software and hardware versions for the Methods section."""
import platform
import sys

print("Python", sys.version.split()[0], "|", platform.platform())
for mod in ("torch", "torchvision", "timm", "segmentation_models_pytorch", "albumentations", "sklearn",
            "numpy", "pandas", "scipy", "cv2"):
    try:
        m = __import__(mod)
        print(f"{mod} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{mod} not available ({e.__class__.__name__})")
try:
    import torch
    print("CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version(),
          "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
except Exception:
    pass
