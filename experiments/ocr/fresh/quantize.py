"""Generate and validate local INT8 derivatives of Metrika Labs' Small recognizer."""
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sys

from src.ocr import CYRILLIC, file_hash
from experiments.ocr.fresh.calibration import PLAN, ROOT, manifest, unrelated
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                     QuantType, quantize_dynamic, quantize_static)
import pyarrow.parquet as pq

SOURCE = Path('models', CYRILLIC['cyr_small'])
BASE = SOURCE / 'inference.onnx'


class Crops(CalibrationDataReader):
    def __init__(self, tensor):
        self.tensor = tensor
        self.iterator = self.generate()

    def generate(self):
        from paddlex.inference.pipelines.components import CropByPolys
        crop = CropByPolys(det_box_type='quad')
        rows = json.loads(PLAN.read_text())
        if list(unrelated(rows)) != rows:
            raise ValueError('Calibration overlaps the validation set')
        images = pq.read_table(manifest(), columns=['sha256', 'image_path'])
        paths = {r['sha256']: r['image_path'] for r in images.to_pylist()}
        for entry in rows:
            path = paths[entry['sha256']]
            if file_hash(path) != entry['sha256']:
                raise ValueError('Changed calibration image')
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            polygons = np.asarray(entry['polygons'], dtype=np.int16)
            lines = crop(img, polygons)
            widths = [48 * (a.shape[1] / a.shape[0]) for a in lines]
            size = max(640, min(3200, int(1.5 * max(widths))))
            batch = np.zeros([len(lines), 3, 48, size], dtype=np.float32)
            for i, line in enumerate(lines):
                width = min(size, math.ceil(widths[i]))
                pixels = cv2.resize(line, (width, 48)).astype(np.float32)
                batch[i, :, :, :width] = pixels.transpose(2, 0, 1) / 127.5 - 1
            yield {self.tensor: batch}

    def get_next(self):
        return next(self.iterator, None)


def convert(mode):
    source = onnx.load(BASE)
    cfg = json.loads((ROOT / 'weights.json').read_text())['small']
    if file_hash(BASE) != cfg['files']['inference.onnx']['sha256']:
        raise ValueError('Unrecognized input weights')
    target = Path('models', CYRILLIC['cyr_small_' + mode])
    target.mkdir(exist_ok=True, parents=True)
    file = target / 'inference.onnx'
    temp = file.with_name('temp.onnx')
    if mode == 'dynamic':
        method = 'Dynamic per-channel QInt8 MatMul with constant B'
        quantize_dynamic(BASE, temp, weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=['MatMul'], extra_options={'MatMulConstBOnly': True})
    elif mode == 'int8':
        method = 'Static QDQ MinMax QInt8 activations, per-channel QInt8 Conv + constant MatMul'
        quantize_static(BASE, temp, Crops(source.graph.input[0].name),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                        op_types_to_quantize=['Conv', 'MatMul'], extra_options={'MatMulConstBOnly': True})
    else:
        raise ValueError(mode)
    model = onnx.load(temp)
    onnx.checker.check_model(model)
    ops = Counter(n.op_type for n in model.graph.node)
    if not (ops['MatMulInteger'] if mode == 'dynamic' else ops['QuantizeLinear']):
        raise RuntimeError('No quantized operators generated')
    temp.replace(file)
    shutil.copyfile(SOURCE / 'inference.yml', target / 'inference.yml')
    for notice in ('LICENSE', 'NOTICE'):
        shutil.copyfile(ROOT / 'licenses' / notice, target / notice)
    (target / 'MODIFICATIONS.txt').write_text(f'Local Memdex conversion, {method}.\nSource: {cfg["repo"]} @ {cfg["revision"]}\n')
    info = dict(source=cfg['repo'], revision=cfg['revision'], source_sha256=file_hash(BASE),
                onnx=onnx.__version__, onnxruntime=ort.__version__, method=method,
                calibration_sha256=file_hash(PLAN) if mode=='int8' else None,
                filename=str(file), bytes=file.stat().st_size, sha256=file_hash(file),
                operators=dict(ops), quantized_parameters=sum(math.prod(t.dims)
                    for t in model.graph.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims)>1))
    (target / 'conversion.json').write_text(json.dumps(info, indent=2) + '\n')
    print(mode, info['bytes'], info['quantized_parameters'], flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or ['dynamic', 'int8']:
        convert(name)
