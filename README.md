# Tiny GPT

A small personal experiment with the complete works of William Shakespeare.

This project uses SentencePiece to train a BPE tokenizer on `shakesphere.txt`, then converts the text into PyTorch token IDs.

## Files

- `tokenizer.py` - reads the source text, trains the tokenizer, and prints basic token information.
- `shakesphere.txt` - the text used for training.
- `tokenizer.model` - the trained SentencePiece model.
- `tokenizer.vocab` - the generated vocabulary.

## Setup

Create and activate the virtual environment:

```powershell
python -m venv shakesphere_gpt
.\shakesphere_gpt\Scripts\Activate.ps1
```

Install the two dependencies:

```powershell
pip install torch sentencepiece
```

## Run

```powershell
python tokenizer.py
```

The script retrains `tokenizer.model` and `tokenizer.vocab`, encodes the Shakespeare text, and prints the vocabulary size and token count.

## Notes

This is currently a tokenizer experiment, not a complete GPT implementation. The project is best suited for Windows development and experimentation.
