FROM python:3.11-slim

WORKDIR /opt/devagent

COPY requirements.txt .

RUN python -m pip install \
    --no-cache-dir \
    --disable-pip-version-check \
    -r requirements.txt \
    && python -m pip check

COPY runner.py pytest.ini ./

RUN chmod 0444 runner.py pytest.ini

ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

USER 65534:65534

WORKDIR /workspace