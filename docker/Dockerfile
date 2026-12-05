FROM python:3.12-slim
RUN pip install --no-cache-dir --index-url https://pypi.tuna.tsinghua.edu.cn/simple numpy==2.2.6 scipy==1.15.3 sympy==1.14.0
COPY src/s1sr/__init__.py src/s1sr/worker.py src/s1sr/mixed_fit.py src/s1sr/parameter_roles.py src/s1sr/formula.py src/s1sr/metrics.py /opt/s1sr/s1sr/
ENV PYTHONPATH=/opt/s1sr PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /tmp
USER 65534:65534
