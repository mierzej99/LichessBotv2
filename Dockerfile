FROM python:3.13-slim AS upstream
RUN apt-get update && apt-get install -y --no-install-recommends git
WORKDIR /upstream
RUN git init && \
    git fetch --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git e403e60f283a9da0ef7307a916f623f0ab7b192c && \
    git checkout --detach FETCH_HEAD && \
    git archive HEAD | tar -x -C /opt

FROM python:3.13-slim
WORKDIR /lichess-bot
COPY --from=upstream /opt/ ./
RUN python -m pip install --no-cache-dir -r requirements.txt 'pydantic>=2.13.5,<3' && \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'

COPY src/lichessbot/ /app/lichessbot/
COPY docker/homemade.py ./cnn_engine.py
COPY docker/config.yml ./
RUN printf '\nfrom cnn_engine import CNNEngine\n' >> homemade.py
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CMD ["python", "lichess-bot.py", "--disable_auto_logging"]
