FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir numpy scipy scikit-learn rich
COPY . .
RUN useradd --create-home app && chown -R app /app
USER app
ENV PYTHONUNBUFFERED=1
# docker run --rm ghcr.io/shariquefaizi94-beep/servewell-it-support-agent ticket --text "Receipt printer offline at counter 2" --store SW-0012
# docker run --rm ghcr.io/shariquefaizi94-beep/servewell-it-support-agent batch samples/new_tickets
ENTRYPOINT ["python", "run.py"]
CMD ["batch", "samples/new_tickets"]
