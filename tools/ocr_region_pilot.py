"""Read selected Paddle layout regions with Qwen3.5-4B on Kaggle GPU."""

import argparse
import json
from pathlib import Path
import time

from ocr_page_pilot import AUDIT_PAGES, DEV_PAGES


TABLE = "Chép lại bảng đúng từng ô và theo đúng thứ tự. Giữ các ô trống, đơn vị, dấu và chữ số. Dùng bảng Markdown với ký tự |. Chỉ trả về bảng."
FORMULA = "Chép nguyên văn các biểu thức trong ảnh bằng LaTeX. Giữ đúng dấu, số mũ và chỉ số dưới. Chỉ chép những gì nhìn thấy."
FIGURE = "Chép tối đa 8 dòng ngắn từ ảnh. Đồ thị: ghi tên và đơn vị hai trục, tối đa 4 cặp (x, y) đọc rõ trên đường đồ thị. Sơ đồ: ghi tên các nhãn và kết nối hoặc quan hệ hàng-cột thấy rõ. Không diễn giải. Ảnh không có chữ: ghi [không có nhãn]."


def targets(blocks):
    for index, block in enumerate(blocks):
        label = block["label"]
        content = block["text"].strip()
        if label == "chart":
            yield 0, index, FIGURE, 320
        elif "formula" in label and not content:
            yield 1, index, FORMULA, 320
        elif label == "table" and (not content or ("<table" in content and "</table>" not in content)):
            yield 2, index, TABLE, 640
        elif label in {"image", "figure", "diagram"}:
            yield 3, index, FIGURE, 320


def reread(args):
    from PIL import Image
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires Kaggle GPU")
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.float16, device_map={"": 0}, local_files_only=True,
    ).eval()
    pages = list(args.pages)
    deadline = time.monotonic() + args.max_wait
    while pages:
        ready = False
        for p in pages[:]:
            dpi = 300 if p in args.native_300 else 200
            stem = f"p{p:03d}-{dpi}"
            source = args.pages_dir / (stem + ".json")
            target = args.output / (stem + ".json")
            if target.exists():
                pages.remove(p)
                continue
            if not source.exists():
                continue
            try:
                page = json.loads(source.read_text())
            except json.JSONDecodeError:
                continue
            ready = True
            im = Image.open(args.pages_dir / (stem + ".png")).convert("RGB")
            regions = []
            for _, index, prompt, limit in sorted(targets(page["blocks"]))[:args.regions_per_page]:
                block = page["blocks"][index]
                x1, y1, x2, y2 = map(int, block["box"])
                pad = max(6, dpi // 30)
                crop = im.crop((max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad)))
                crop.thumbnail((1500, 1300))
                conversation = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
                inputs = processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True,
                    return_tensors="pt", enable_thinking=False,
                ).to("cuda")
                for key, value in inputs.items():
                    if torch.is_tensor(value) and value.is_floating_point():
                        inputs[key] = value.to(torch.float16)
                start = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, repetition_penalty=1.08, max_time=75)
                tokens = output[0][inputs["input_ids"].shape[1]:]
                elapsed = time.monotonic() - start
                regions.append(dict(
                    index=index, label=block["label"], box=block["box"],
                    text=processor.decode(tokens, skip_special_tokens=True),
                    seconds=round(elapsed, 3), tokens=len(tokens), truncated=len(tokens) >= limit or elapsed >= 75,
                ))
                print("REGION", p, dpi, index, block["label"], len(tokens), round(elapsed, 2), flush=True)
            page_result = dict(pdf=p, printed=p - 15, dpi=dpi, regions=regions)
            target.write_text(json.dumps(page_result, ensure_ascii=False), encoding="utf-8")
            pages.remove(p)
            print("DONE_PAGE", p, dpi, len(regions), flush=True)
        if pages and not ready:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing Paddle OCR pages: {pages}")
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/tmp/m/Qwen3.5-4B"))
    parser.add_argument("--pages", type=int, nargs="+", default=DEV_PAGES + AUDIT_PAGES)
    parser.add_argument("--native-300", type=int, nargs="*", default=())
    parser.add_argument("--regions-per-page", type=int, default=2)
    parser.add_argument("--max-wait", type=int, default=1200)
    reread(parser.parse_args())
