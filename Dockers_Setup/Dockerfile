FROM python:3.14-slim

WORKDIR /app

COPY Dockers_Setup/requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY src/ src/
COPY app_demo/ app_demo/
COPY test/test_demo_helpers.py test/test_demo_helpers.py
COPY results/models/lr.joblib results/models/lr.joblib
COPY results/models/lr_balance_0.5.joblib results/models/lr_balance_0.5.joblib

RUN useradd --create-home demo
USER demo

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["python", "-m", "streamlit", "run", "app_demo/demo.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false", "--client.toolbarMode=viewer"]