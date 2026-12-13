"""Run the PaddleOCR-VL 1.6 whole-page pilot on Kaggle T4."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time


DEV_PAGES = (101, 109, 115, 152, 154, 193, 205, 223)
AUDIT_PAGES = (52, 79, 85, 87, 102, 112, 120, 134, 137, 158, 180, 189, 201, 204, 237, 262)


def render(pdf, page, dpi, folder):
    prefix = folder / f"p{page:03d}-{dpi}"
    png = prefix.with_suffix(".png")
    if not png.exists():
        subprocess.run([
            "pdftoppm", "-f", str(page), "-l", str(page), "-cropbox",
            "-r", str(dpi), "-png", "-singlefile", str(pdf), str(prefix),
        ], check=True, capture_output=True)
    return png


def predict_pages(args):
    import torch
    from paddleocr import PaddleOCRVL

    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires Kaggle GPU")
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    print("Initialize PaddleOCR-VL 1.6 and PP-DocLayoutV3", flush=True)
    pipeline = PaddleOCRVL(
        pipeline_version="v1.6",
        layout_detection_model_dir=str(args.layout),
        vl_rec_model_dir=str(args.recognizer),
        device="gpu:0",
        engine="transformers",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
    )
    for page in args.pages:
        resolutions = args.dpi if args.native_300 is None else [300 if page in args.native_300 else 200]
        for dpi in resolutions:
            target = args.output / f"p{page:03d}-{dpi}.json"
            if target.exists():
                continue
            image = render(args.pdf, page, dpi, args.output)
            start = time.monotonic()
            options = {"use_chart_recognition": True, "use_ocr_for_image_block": True} if args.visual else {}
            result, = pipeline.predict(str(image), **options)
            prediction = result.json
            payload = prediction.get("res", prediction)
            blocks = [dict(
                label=b["block_label"], box=b["block_bbox"],
                text=b.get("block_content", ""), order=b.get("block_order"),
            ) for b in payload["parsing_res_list"]]
            elapsed = round(time.monotonic() - start, 3)
            target.write_text(json.dumps(dict(
                pdf=page, printed=page - 15, dpi=dpi,
                split="dev" if page in DEV_PAGES else "audit",
                seconds=elapsed, blocks=blocks,
            ), ensure_ascii=False), encoding="utf-8")
            print("PAGE", page, dpi, elapsed, dict(Counter(b["label"] for b in blocks)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--recognizer", type=Path, default=Path("/tmp/m/PaddleOCR-VL-1.6"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pages", type=int, nargs="+", default=DEV_PAGES + AUDIT_PAGES)
    parser.add_argument("--dpi", type=int, nargs="+", default=(200, 300))
    parser.add_argument("--native-300", type=int, nargs="*")
    parser.add_argument("--visual", action="store_true", help="Recognize charts and text inside image blocks")
    predict_pages(parser.parse_args())
