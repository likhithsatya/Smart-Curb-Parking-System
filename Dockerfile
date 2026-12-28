FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
# CPU build of PyTorch: the default one is several gigabytes of CUDA libraries.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY app.py cli.py ./
COPY src src
RUN useradd --create-home app && mkdir data && chown -R app /app
USER app
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
