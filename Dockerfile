FROM python:3.12-slim AS deps
RUN python -m venv /opt/bike
ENV PATH=/opt/bike/bin:$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
WORKDIR /work
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

FROM deps AS tracking
COPY requirements-ml.txt ./
RUN mkdir /work/state && chown 50000:0 /work/state
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY . .

FROM apache/airflow:2.10.5-python3.12 AS scheduler
COPY --from=tracking /opt/bike /opt/bike
COPY --chown=50000:0 --from=tracking /work /work
ENV AIRFLOW__CORE__DAGS_FOLDER=/work/dags AIRFLOW__CORE__LOAD_EXAMPLES=False

FROM deps AS service
COPY app app
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
