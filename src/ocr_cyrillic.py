"""Metrika Labs PP-OCRv6 Cyrillic, ONNX recognition on PaddleOCR detections."""
from pathlib import Path
import math

import cv2
import numpy as np
import onnxruntime as ort
from paddleocr import TextDetection
from paddlex.inference.pipelines.components import CropByPolys
import yaml


def make_predictor(cfg):
    name = cfg['detector']
    detector = TextDetection(model_name=name, model_dir=f'models/{name}',
                             limit_type='max', limit_side_len=cfg['limit'],
                             device='cpu', cpu_threads=cfg['threads'], enable_mkldnn=True,
                             **cfg['det_params'])
    crop = CropByPolys(det_box_type='quad')
    folder = Path('models', cfg['recognizer'])
    vocab = yaml.safe_load((folder / 'inference.yml').read_text())['PostProcess']['character_dict']
    alphabet = [''] + vocab + [' ']
    options = ort.SessionOptions()
    options.intra_op_num_threads = cfg['threads']
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    session = ort.InferenceSession(str(folder / 'inference.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    if session.get_outputs()[0].shape[-1] != len(alphabet):
        raise ValueError('ONNX classes and the supplied CTC alphabet differ')
    input_name = session.get_inputs()[0].name

    def predict(image):
        polygons = next(iter(detector.predict(image)))['dt_polys']
        if not len(polygons):
            return
        crops = crop(image, polygons)
        ratios = [im.shape[1] / im.shape[0] for im in crops]
        order = sorted(range(len(crops)), key=ratios.__getitem__)
        for start in range(0, len(crops), cfg['batch']):
            indices = order[start:start + cfg['batch']]
            # Metrika's model card sets minimum padded width 640 and margin factor 1.5.
            width = max(cfg['min_width'], int(48 * ratios[indices[-1]] * cfg['padding']))
            width = min(width, 3200)
            batch = np.zeros((len(indices), 3, 48, width), dtype=np.float32)
            for i, j in enumerate(indices):
                w = min(width, math.ceil(48 * ratios[j]))
                pixels = cv2.resize(crops[j], (w, 48)).astype(np.float32)
                batch[i, :, :, :w] = pixels.transpose(2, 0, 1) / 127.5 - 1
            probs = session.run(None, {input_name: batch})[0]
            for j, p in zip(indices, probs, strict=True):
                ids = p.argmax(axis=-1)
                keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
                if not keep.any():
                    continue
                text = ''.join(alphabet[k] for k in ids[keep])
                conf = float(p[keep, ids[keep]].mean())
                yield polygons[j], text, conf
    return predict
