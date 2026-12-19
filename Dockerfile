FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home netguard
COPY requirements.txt .
RUN grep -E '^(joblib|numpy|pandas|scikit-learn|scipy|threadpoolctl|lightgbm|fastapi|pydantic|uvicorn)==' requirements.txt > api.txt \
    && pip install --no-cache-dir -r api.txt
COPY src/netguard/__init__.py netguard/
COPY src/netguard/features/__init__.py netguard/features/
COPY src/netguard/serving/__init__.py netguard/serving/
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python","-m","uvicorn","netguard.serving:create_app","--factory","--host","0.0.0.0","--port","8000"]
