FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn==23.0.0
COPY features.py detector.py layout.py synth.py make_sheet.py strip_layout.json synth_reader.joblib risk_bp.py risk_models.joblib stats.json app.py model.joblib pad_detector.onnx ./
EXPOSE 5003
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:5003/')" || exit 1
CMD ["gunicorn", "-b", "0.0.0.0:5003", "-w", "2", "app:app"]
