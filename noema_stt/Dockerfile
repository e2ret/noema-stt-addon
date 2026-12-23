FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    jq \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir wyoming "onnx-asr[cpu,hub]"

COPY wyoming_noema_stt.py /opt/noema_stt/wyoming_noema_stt.py
COPY run.sh /run.sh
RUN chmod +x /run.sh

EXPOSE 10300
CMD ["/run.sh"]
