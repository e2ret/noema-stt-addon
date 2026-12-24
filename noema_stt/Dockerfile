FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV HF_HOME=/opt/noema_stt/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    jq \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir wyoming "onnx-asr[cpu,hub]" \
    && mkdir -p /opt/noema_stt/hf_cache \
    && python3 -c "import onnx_asr; onnx_asr.load_model('gigaam-v4-e2e-ctc', quantization='int8'); onnx_asr.load_model('gigaam-v4-e2e-rnnt', quantization='int8')"

COPY wyoming_noema_stt.py /opt/noema_stt/wyoming_noema_stt.py
COPY run.sh /run.sh
RUN chmod +x /run.sh

EXPOSE 10300
CMD ["/run.sh"]
