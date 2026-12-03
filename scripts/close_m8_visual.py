"""Inventory supplied unedited captures and record bounded manual visual review."""
import json
from pathlib import Path
from PIL import Image
from src.training.inputs import sha256
from src.config import PROJECT_ROOT as ROOT

OBSERVATIONS = {
    'desktop_distilbert_positive': 'DistilBERT Positive; confidence 99.9%; probabilities Negative 0.07%, Neutral 0.05%, Positive 99.88%.',
    'desktop_rnn_positive': 'Simple RNN Positive; confidence 97.7%; probabilities Negative 1.26%, Neutral 1.05%, Positive 97.69%.',
    'desktop_bilstm_positive': 'BiLSTM Positive; confidence 99.9%; probabilities Negative 0.04%, Neutral 0.05%, Positive 99.91%.',
    'desktop_empty_error': 'Blank input and explicit Enter some text before predicting error; no prediction visible in captured region.',
    'desktop_cleaned_empty_error': 'BiLSTM with the and 123; explicit no usable words after recurrent preprocessing error at lower capture edge.',
    'desktop_comparison': 'External test table; DistilBERT 3,798/3,798 and recurrent 3,796/3,798 coverage. Explicit conditional/incomplete benchmark warning readable. Recurrent Status cells truncate.',
    'mobile_analyzer': 'Responsive toolbar explicitly shows 390 x 844; readable title, model selector and text input. Sidebar collapsed; lower controls outside captured region.',
    'mobile_prediction': 'DistilBERT Positive, 99.9% confidence, stacked latency card and all three probabilities readable; same values as desktop.',
}

def run():
    folder = ROOT / 'reports/figures/m8'
    paths = sorted(folder.glob('*'))
    assert {p.name for p in paths} == {k + '.png.png' for k in OBSERVATIONS}
    records = []
    for path in paths:
        with Image.open(path) as image:
            assert image.format == 'PNG'
            width, height = image.size
            image.verify()
        records.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                            sha256=sha256(path), width=width, height=height,
                            observation=OBSERVATIONS[path.name.removesuffix('.png.png')]))
    record = dict(status='PASS', review_date='2026-12-03', timezone='Africa/Cairo',
        provenance='User-supplied manually captured application screenshots; all eight visually reviewed in ChatGPT and inspected from actual workspace PNGs. Original bytes and filenames retained.',
        mandatory_visual_cases=8, screenshots=records,
        limitations=[
            'Minor comparison Status-column truncation; full conditional coverage warning remains readable.',
            'Static captures do not prove sidebar open/close, Model Information/About rendered navigation, stale-result transitions or absence of horizontal overflow across the whole page. Existing AppTest navigation evidence is separate.',
            '390 x 844 CSS emulation setting visible in mobile analyzer toolbar; mobile prediction dimensions associated by user report. Raster sizes are not CSS viewport sizes. Desktop CSS viewport, browser version, zoom and capture timestamps unverified.',
            'Mobile analyzer lower controls and cleaned-empty error lower edge are outside/at capture boundary; no physical device testing claimed.',
        ])
    (ROOT/'reports/manifests/m8/visual_acceptance.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print('VISUAL_PASS', len(records))

if __name__ == '__main__':
    run()
