# CPU only. FFmpeg comes from Debian; no speech engine, browser or model is installed.
#   docker build -t framecraft .
#   docker run --rm framecraft doctor
#   docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" framecraft autopilot --demo --out out/demo
#   docker run --rm -i -v "$PWD:/work" --user "$(id -u):$(id -g)" framecraft mcp --root /work
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY framecraft framecraft
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheel .

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheel /tmp/wheel
RUN pip install --no-cache-dir /tmp/wheel/*.whl && rm -r /tmp/wheel
# HOME is open to any user id, because --user gives the files in /work to the person who runs the container
RUN useradd --uid 10001 --create-home --home-dir /var/lib/framecraft framecraft && chmod 1777 /var/lib/framecraft && install -d -o framecraft /work
ENV HOME=/var/lib/framecraft PYTHONUNBUFFERED=1
USER framecraft
WORKDIR /work
# For the long-running mcp server; a render is over before the first check
HEALTHCHECK --interval=5m --timeout=60s --start-period=1m CMD ["framecraft", "doctor"]
ENTRYPOINT ["framecraft"]
CMD ["--help"]
