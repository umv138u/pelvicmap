FROM python:3.11.11-slim-bookworm
COPY code ./code
COPY research-design.toml paper-aggregates.json cohort-reference.json ./
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r code/study-requirements.txt ./code
CMD ["python", "-m", "pelvicmap", "--help"]
