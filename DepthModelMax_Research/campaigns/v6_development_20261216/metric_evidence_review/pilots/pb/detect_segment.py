"""GroundingDINO (box proposals for a CLOSED vocabulary) and SAM 2.1 (instance masks) through transformers, from LOCAL directories only.

NOT YET EXECUTED. `transformers` classes were import-checked only; whether these checkpoints load and run (CPU, MPS) is untested and is the job of smoke/smoke_pb_models.py.
Offline guarantees: HF_HUB_OFFLINE=1 is set before any import, `local_files_only=True` is passed, and a missing file raises instead of downloading.
The vocabulary is the SAME for every view (it must not depend on the dataset or sensor of the view: that would be a privileged label at inference).
SAM 2.1 note: the Hub checkpoint facebook/sam2.1-hiera-large declares architecture Sam2VideoModel / model_type sam2_video; loading it with `Sam2Model` is the documented
usage in its README but has not been tested here. If it fails, the smoke test must report it and the fallback is a decision for the owner (no silent substitution).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# phrase -> size-table entry id (or None: detected and measured for the audit only; never a physical prior unless the entry becomes active)
VOCAB = {
    'person': 'person_adult_standing_height', 'door': 'door_height_us_customary', 'sheet of paper': 'paper_sheet_long_edge',
    'chair': 'chair_total_height', 'table': 'table_desk_height', 'desk': 'table_desk_height', 'kitchen counter': 'kitchen_counter_height',
    'refrigerator': 'refrigerator_height', 'bed': 'bed_length', 'monitor': 'monitor_tv_width', 'television': 'monitor_tv_width',
    'car': 'car_width', 'bus': 'bus_height', 'stop sign': 'stop_sign_width',
}
MAX_PHRASES_PER_PROMPT = 8


def prompts(vocab=VOCAB):
    ph = list(vocab)
    return [' . '.join(ph[i:i + MAX_PHRASES_PER_PROMPT]) + ' .' for i in range(0, len(ph), MAX_PHRASES_PER_PROMPT)]


def _offline():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'


class Detector:
    def __init__(self, model_dir, device='cpu', expected_files=('model.safetensors', 'config.json', 'preprocessor_config.json', 'tokenizer.json')):
        _offline()
        d = Path(model_dir)
        for f in expected_files:
            if not (d / f).exists():
                raise FileNotFoundError(d / f)
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection
        self.torch, self.device = torch, torch.device(device)
        self.processor = AutoProcessor.from_pretrained(str(d), local_files_only=True)
        self.model = GroundingDinoForObjectDetection.from_pretrained(str(d), local_files_only=True).to(self.device).eval()

    def detect(self, rgb_u8, box_threshold=0.35, text_threshold=0.25):
        from PIL import Image
        torch = self.torch
        img = Image.fromarray(rgb_u8)
        out = []
        for p in prompts():
            inputs = self.processor(images=img, text=p, return_tensors='pt').to(self.device)
            with torch.inference_mode():
                res = self.model(**inputs)
            kw = {'target_sizes': [img.size[::-1]]}
            import inspect
            sig = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
            kw['box_threshold' if 'box_threshold' in sig else 'threshold'] = box_threshold
            kw['text_threshold'] = text_threshold
            r = self.processor.post_process_grounded_object_detection(res, inputs.input_ids, **kw)[0]
            labels = r.get('text_labels', r.get('labels'))
            for box, sc, lb in zip(r['boxes'].cpu().numpy(), r['scores'].cpu().numpy(), labels):
                out.append({'label': str(lb), 'score': float(sc), 'box_xyxy': [float(x) for x in box]})
        return out


class Segmenter:
    def __init__(self, model_dir, device='cpu'):
        _offline()
        d = Path(model_dir)
        if not (d / 'model.safetensors').exists():
            raise FileNotFoundError(d / 'model.safetensors')
        import torch
        from transformers import Sam2Model, Sam2Processor
        self.torch, self.device = torch, torch.device(device)
        self.processor = Sam2Processor.from_pretrained(str(d), local_files_only=True)
        self.model = Sam2Model.from_pretrained(str(d), local_files_only=True).to(self.device).eval()

    def segment(self, rgb_u8, boxes_xyxy):
        from PIL import Image
        torch = self.torch
        if not boxes_xyxy:
            return np.zeros((0, *rgb_u8.shape[:2]), bool)
        img = Image.fromarray(rgb_u8)
        inputs = self.processor(images=img, input_boxes=[[list(map(float, b)) for b in boxes_xyxy]], return_tensors='pt').to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs['original_sizes'])[0]
        return (masks.numpy().reshape(len(boxes_xyxy), *masks.shape[-2:]) > 0)


def mask_to_grid(mask, grid_hw, factor=2):
    """Resize a full-resolution boolean mask to the fed grid (nearest) and then to the stored half-resolution grid (majority)."""
    import cv2
    from .objects import downsample_mask
    m = cv2.resize(mask.astype(np.uint8), (grid_hw[1], grid_hw[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    return downsample_mask(m, factor)
