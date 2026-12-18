"""Install the exact local Paddle checkpoints without replacing existing models."""
from pathlib import Path
import subprocess
import sys

REVISIONS = {
    'PP-OCRv5_server_det': 'ca867c897ecbca8873081573a802ad70d499cb94',
    'PP-OCRv5_mobile_det': '0d63e78e2b680928f6b1747d76a08db6e645efb7',
    'eslav_PP-OCRv5_mobile_rec': '7553801264d3379d8d2e854971989e5e26c22e03',
    'PP-OCRv6_tiny_det': 'd3177d4e5551463292a61e27cfca2b53e7c3fe9d',
    'PP-OCRv6_small_det': '106c97591b235f607453300d9fc8c1cad1b25488',
    'PP-OCRv6_medium_det': '8e0f56fb2ef86b461d99cfc7ac5c137738985f61',
}

if __name__ == '__main__':
    for name in sys.argv[1:] or REVISIONS:
        revision = REVISIONS[name]
        dest = Path('models', name)
        dest.mkdir(exist_ok=True, parents=True)
        for suffix in ('yml', 'json', 'pdiparams'):
            path = dest / f'inference.{suffix}'
            if not path.exists():
                source = f'https://huggingface.co/PaddlePaddle/{name}/resolve/{revision}/{path.name}'
                part = path.with_suffix(path.suffix + '.partial')
                subprocess.run(['curl', '-fsSL', '--retry', '4', '-C', '-', '-o', part, source], check=True)
                part.replace(path)
