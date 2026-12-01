# ============================================
# 智学AI 前端（云端构建：GitHub Actions → SWR）
# ============================================

FROM python:3.11-slim AS base

ENV TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /app

RUN pip install --no-cache-dir --retries 5 streamlit==1.41.1 httpx==0.28.1

COPY frontend/ ./frontend/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "frontend/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
