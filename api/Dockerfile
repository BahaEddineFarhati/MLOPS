FROM python:3.14-slim

WORKDIR /app

COPY api/requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ ./api/
COPY modeles/ ./modeles/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
