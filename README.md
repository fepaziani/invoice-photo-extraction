# invoice-photo-extraction

Reads bad phone photos of Brazilian fiscal documents. It decides whether each one is a *nota fiscal* (DANFE) or a card sales slip, finds the page in the picture, flattens it and pulls out the total and the description.

At a consulting firm I built the original for a financial dispute: tens of thousands of invoice photos from every Brazilian state, most of them poor, where a consultant needed about a week to review 1,000 by hand. A deep learning model brought that to about ten minutes and sent the values straight into the finance entries and the forecast. Those photos belong to the client, so this repository rebuilds the pipeline from scratch on synthetic documents photographed by code, and measures it.

![Four test photos: two light, two heavy](samples/photos.jpg)

## How it works

1. **Synthetic documents** ([`docgen/render.py`](docgen/render.py)). DANFE pages with issuer, valid CNPJ, access key, barcode, item table and total; card-machine slips with merchant, payment type and amount. All names and numbers are made up.
2. **Bad photos on purpose** ([`docgen/degrade.py`](docgen/degrade.py)). Each page goes on a table, gets tilted in perspective, rotated, unevenly lit, blurred, noised, downscaled and saved as a low-quality JPEG, at three levels: light, medium and heavy.
3. **Type of document** ([`model/classifier.py`](model/classifier.py)). A small CNN (Keras, 60k parameters) looks at the whole photo at 128×128 and says nota fiscal or slip.
4. **Find and flatten the page** ([`extract/scan.py`](extract/scan.py)). OpenCV finds the largest bright region, reduces its outline to four corners, warps it to a straight rectangle, evens out the shadow and sharpens it, the way a scanner app does.

   ![Photo and flattened page](samples/flattened.jpg)

5. **Read it** ([`extract/fields.py`](extract/fields.py)). Tesseract 5 (its LSTM recogniser, Portuguese model) reads the page. The parser anchors on the labels every document prints (`VALOR TOTAL DA NOTA`, the item header, `VIA CLIENTE`), fixes the letter-for-digit swaps OCR makes on blurry photos (`l` for `1`, `O` for `0`) and falls back to the shape of an item row when the header is unreadable.

## Results

300 test photos (150 of each type, 100 per level) that the classifier never saw. Full output in [`results/metrics.json`](results/metrics.json); every miss is listed in [`results/errors.csv`](results/errors.csv).

| Level | Type right | Total right to the cent | Description close (≥ 85% similar) | Description exact |
|---|---|---|---|---|
| Light | 100% | 100% | 100% | 85% |
| Medium | 100% | 100% | 93% | 76% |
| Heavy | 100% | 91% | 44% | 28% |
| **All** | **100%** | **97%** | **79%** | **63%** |

Speed: 0.46 seconds per document on a two-core cloud machine, about 8 minutes per 1,000 documents.

How to read this:

- **The type is the easy half.** The two synthetic layouts are very different, so the CNN gets every test photo right. Real slips and invoices come in many more layouts, and accuracy would be lower.
- **The total is solid** up to heavy degradation, where it still comes out right 91% of the time.
- **Descriptions fail on heavy photos of invoices.** Item text is the smallest print on a DANFE; at the heavy level it is blurred past what OCR can read, and upscaling the page made it worse, not better (tried at 2,600 and 3,200 px). The way out is a recognition model trained on this kind of photo, which is the approach the original project took.

## Run it

```bash
pip install -r requirements.txt          # plus Tesseract with Portuguese, e.g. apt install tesseract-ocr tesseract-ocr-por
python -m docgen.make_dataset            # 2,400 training and 300 test photos in data/ (about 10 minutes)
python -m model.classifier train         # or use the trained model/classifier.keras
python evaluate.py                       # results/metrics.json and results/errors.csv
python -m extract.pipeline my_photos/ --output extracted.csv
pytest
```

## Notes

Everything here is synthetic: no real invoices, companies or client data. Rebuilt from scratch with Claude Code.
