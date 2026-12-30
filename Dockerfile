# =============================================================================
# Folium Terminal v2 - 3-stage Docker build (Svelte 5 + Rust + slim runtime)
# =============================================================================

# --- Stage 1: Build Svelte 5 Web UI ---
FROM node:22-slim AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- Stage 2: Build Rust CLI / Server / TUI binary ---
FROM rust:1.85-bookworm AS rust-builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/
COPY --from=web-builder /web/dist ./web/dist
RUN cargo build --release -p folium-cli --locked

# --- Stage 3: Minimal non-root runtime ---
FROM debian:bookworm-slim AS runner

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1000 folium && \
    useradd -u 1000 -g folium -m -s /bin/bash folium

WORKDIR /app
COPY --from=rust-builder /src/target/release/folium /usr/local/bin/folium
COPY config/ ./config/

RUN mkdir -p /app/data /app/artifacts && \
    chown -R folium:folium /app

USER folium

ENV TERM=xterm-256color \
    COLORTERM=truecolor \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# folium daemon binds 127.0.0.1:8000 (local-only ephemeral token bootstrap)
EXPOSE 8000

CMD ["folium", "daemon", "--port", "8000"]
