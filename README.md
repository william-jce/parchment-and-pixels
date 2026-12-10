# Parchment and Pixels

A computer vision and machine learning project for document binarisation, with
a focus on potentially degraded or unclear historical documents.

## Current progress

- Load and convert document images to greyscale
- Inspect image dimensions, pixel intensities and memory use
- Render greyscale images

## Getting started

- Requires Python 3.11+ and uv

Place the sample image you want to inspect into data/raw as
`data/raw/sample.png`. PDF files are not currently supported.

You can then run the following command from the project root:

```bash
uv run scripts/inspect_image.py
```

## Project status

This project is currently a work in progress.
