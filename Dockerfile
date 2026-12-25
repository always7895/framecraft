# CPU only. FFmpeg comes from Debian; no speech engine, browser or model is installed.
#   docker build -t reelforge .
#   docker run --rm reelforge doctor
#   docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge autopilot --demo --out out/demo
#   docker run --rm -i -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge mcp --root /work
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY reelforge reelforge
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheel .

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheel /tmp/wheel
RUN pip install --no-cache-dir /tmp/wheel/*.whl && rm -r /tmp/wheel
# HOME is open to any user id, because --user gives the files in /work to the person who runs the container
RUN useradd --uid 10001 --create-home --home-dir /var/lib/reelforge reelforge && chmod 1777 /var/lib/reelforge && install -d -o reelforge /work
ENV HOME=/var/lib/reelforge PYTHONUNBUFFERED=1
USER reelforge
WORKDIR /work
# For the long-running mcp server; a render is over before the first check
HEALTHCHECK --interval=5m --timeout=60s --start-period=1m CMD ["reelforge", "doctor"]
ENTRYPOINT ["reelforge"]
CMD ["--help"]
