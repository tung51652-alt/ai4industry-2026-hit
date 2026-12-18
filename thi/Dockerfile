FROM python:3.13-slim-trixie
ARG LLAMA_BUILD=b12946
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 tesseract-ocr && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir 'numpy==2.1.3' 'transformers==5.20.2' 'sentence-transformers==5.7.0' 'requests==2.32.5' sentencepiece protobuf 'Pillow>=11.3,<13'
RUN mkdir -p /opt/llama \
 && curl -fLsS --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}/llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/llama.tar.gz \
 && tar -xzf /tmp/llama.tar.gz -C /opt/llama \
 && rm /tmp/llama.tar.gz \
 && ln -s "$(find /opt/llama -type f -name llama-server -print -quit)" /usr/local/bin/llama-server \
 && test -x /usr/local/bin/llama-server
ENV TESSDATA_PREFIX=/opt/hit-ocr
RUN mkdir -p "$TESSDATA_PREFIX" \
 && curl -fsSL --retry 3 https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/vie.traineddata -o "$TESSDATA_PREFIX/vie.traineddata" \
 && echo "79df64caf7bcfb2a27df5042ecb6121e196eada34da774956995747636d5bfa1  $TESSDATA_PREFIX/vie.traineddata" | sha256sum -c -
WORKDIR /app
ENV PYTHONPATH=/app/tools PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY thi/assets/models /assets/models
COPY thi/assets/gguf-source /assets/gguf-source
COPY thi/assets/mmproj-Qwen3.5-4B-BF16.gguf /assets/
COPY thi/assets/Qwen3.5-4B-Q8_0.gguf /assets/Qwen3.5-4B-Q8_0.gguf
COPY tools/calc_rag_ab.py tools/calc_rag_rules.py tools/ocr_rag_ab.py tools/rag_cache_eval.py tools/rag_cache_index.py tools/rag_pilot_eval.py tools/rag_exam_policy.py tools/rag_numeric_probe.py /app/tools/
COPY thi/app/vision_ocr.py thi/app/image_ocr.py thi/app/server.py thi/app/live_rag.py thi/app/bridge.py /app/
COPY thi/app/web /app/web
COPY ocr/book_ghep.jsonl /app/book_ghep.jsonl
COPY ocr/structured_cards.jsonl /app/structured_cards.jsonl
CMD ["python", "/app/server.py", "--host", "0.0.0.0", "--assets", "/assets", "--pages", "/app/book_ghep.jsonl", "--cards", "/app/structured_cards.jsonl", "--index", "/cache/corpus_index.zip", "--llama", "/usr/local/bin/llama-server"]
