# Vietnamese Handwritten OCR — CRNN + CTC + KenLM

Recognition of handwritten Vietnamese address lines with a CRNN model and a
KenLM language model for context-aware decoding.

The model is a **CRNN** (convolutional feature extractor + bidirectional LSTM)
trained with a **CTC** loss. At inference time, a **KenLM** n-gram language
model built from the training labels is used during beam search to correct
spelling and keep predictions consistent with Vietnamese address structure.

## Pipeline

| Stage | Description |
|---|---|
| Setup | Install dependencies, enable mixed precision on GPU |
| Dataset | Download, extract, and run quality diagnostics |
| Split | Build the character vocabulary and the train/test split |
| Data | Streaming generator with light geometric/intensity augmentation |
| Model | CRNN (7 conv blocks + 2 BiLSTM layers) with a CTC head |
| Train | Adam, checkpointing, early stopping, LR scheduling |
| LM | Train a 3-gram KenLM model from the label corpus |
| Decode | Greedy / TensorFlow beam search / KenLM beam search |
| Evaluate | CER, WER, and SER on the validation set |

## Decoders

| Decoder | Speed | Language model | Notes |
|---|---|---|---|
| `greedy_decode` | fastest | no | argmax baseline |
| `beam_decode` | fast | no | TensorFlow CTC beam search |
| `lm_decode` | slowest | yes | pyctcdecode + KenLM, most accurate |

## Getting started

The project is designed for **Google Colab** (GPU plus the Linux build tools
needed to compile KenLM), but the notebook is a plain `.ipynb` that can be
edited and version-controlled locally.

1. Open `OCR_CRNN_with_KenLM.ipynb` in Colab (or Jupyter).
2. Run Section 0 to install dependencies and check the GPU.
3. Run Section 1 onwards.

Local install:

```bash
pip install -r requirements.txt
```

## Dataset format

The dataset archive is expected to contain a `labels.txt` file (tab-separated)
next to an `images/` folder:

```
images/000001.jpg	123 Nguyen Trai, Thanh Xuan, Ha Noi
images/000002.jpg	45 Le Loi, Quan 1, TP Ho Chi Minh
```

## Configuration

External resources are read from environment variables, so no credentials or
machine-specific paths are stored in the notebook:

| Variable | Purpose | Default |
|---|---|---|
| `OCR_ARTIFACT_DIR` | Where weights / corpus / LM are stored | Google Drive on Colab, `./artifacts/` locally |
| `OCR_WORK_DIR` | Working directory for the dataset | `vietnamese_hcr` |
| `OCR_DATASET_FILE_ID` | Google Drive id of the dataset archive | bundled default |
| `OCR_WEIGHTS_FILE_ID` | Google Drive id of pretrained weights (inference) | unset (use local checkpoint) |

## Results

| Decoder | CER | WER | SER |
|---|---|---|---|
| Greedy | _fill in_ | _fill in_ | _fill in_ |
| + KenLM | _fill in_ | _fill in_ | _fill in_ |

Run Section 8 to reproduce these numbers on the validation set.

## Notes

- KenLM is built from source in Section 7 (`apt-get` + `cmake`); on Windows use
  WSL or copy a prebuilt `.klm` file into the artifact directory.
- Keras places the CTC blank token at the last index; `lm_decode` reorders the
  predictions because pyctcdecode expects the blank at index 0.
