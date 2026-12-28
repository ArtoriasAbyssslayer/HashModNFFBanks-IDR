"""Cut the main object out of a photo with a background-removal model run by ONNX Runtime:
on any graphics card through DirectML on Windows, otherwise on the CPU."""
import os

import cv2
import numpy as np

from utils.general import PROJECT_ROOT

MODEL_NAME = "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + MODEL_NAME
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", MODEL_NAME)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class MaskModelMissing(Exception):
    pass


def largest_part(mask):
    """Drop specks: keep only the biggest connected region, with its holes left as they are."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count <= 1:
        return mask
    return labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def check_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise MaskModelMissing(f"The mask model is missing. Download {MODEL_URL} to {path}")


def load_masker(path=MODEL_PATH, providers=("DmlExecutionProvider", "CPUExecutionProvider")):
    """A function from an RGB uint8 image to a boolean object mask of the same size."""
    check_model(path)
    import onnxruntime

    available = onnxruntime.get_available_providers()
    options = onnxruntime.SessionOptions()
    chosen = [p for p in providers if p in available]
    if chosen[0] == "DmlExecutionProvider":
        options.enable_mem_pattern = False  # not supported by DirectML
        # The optimised graph is slower there: 3.6 s against 1.5 s per photo on an RX 9060 XT
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(path, options, providers=chosen)
    model_input = session.get_inputs()[0]
    side = model_input.shape[2] if isinstance(model_input.shape[2], int) else 1024

    def mask(image):
        scaled = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA) / 255.0
        batch = ((scaled - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        logits = session.run(None, {model_input.name: batch})[-1].squeeze()
        logits = cv2.resize(logits.astype(np.float32), image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        return largest_part(logits > 0)

    mask.provider = session.get_providers()[0]
    if mask.provider != "CPUExecutionProvider":
        try:
            mask(np.zeros((64, 64, 3), np.uint8))
        except Exception as error:  # e.g. not enough graphics memory
            print(f"Masks run on the CPU, because {mask.provider} failed: {error}")
            return load_masker(path, ("CPUExecutionProvider",))
    return mask
