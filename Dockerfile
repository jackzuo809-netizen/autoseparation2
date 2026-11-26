# syntax=docker/dockerfile:1

# ---------- 构建 ----------
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY vendor ./vendor
# 交给别人部署时传入授权服务器的公钥:--build-arg LICENSE_PUBLIC_KEY=...
# 传了就编译带授权校验的版本(运行时要 LICENSE_SERVER、LICENSE_KEY),不传就是自用版。
# 只带 autoseparation,不带对比工具 compare
ARG LICENSE_PUBLIC_KEY=""
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    if [ -n "$LICENSE_PUBLIC_KEY" ]; then features="--features license"; else features=""; fi \
    && LICENSE_PUBLIC_KEY="$LICENSE_PUBLIC_KEY" cargo build --profile dist --locked $features --bin autoseparation \
    && mkdir -p /out \
    && cp target/dist/autoseparation /out/

# ---------- 运行 ----------
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates liblcms2-2 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /app autosep \
    && mkdir -p /app/data /work \
    && chown autosep:autosep /app/data /work
COPY --from=build /out/autoseparation /usr/local/bin/
# 授权状态(实例、续期令牌、通行证)要放在持久卷,否则每次运行都会重新激活、占机器名额
ENV LICENSE_STATE=/app/data/license.json
USER autosep
VOLUME ["/app/data"]
WORKDIR /work
# 用法:docker run --rm -v "$PWD:/work" -v autosep-data:/app/data \
#   -e LICENSE_SERVER=... -e LICENSE_KEY=... autoseparation 原图.tif -n 11 -o out
ENTRYPOINT ["autoseparation"]
