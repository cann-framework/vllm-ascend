FROM quay.nju.edu.cn/ascend/vllm-ascend:kimi-k3.1-pro-a5-openeuler

USER root
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

# 额外算子包的下载地址。多个配套 wheel 按安装顺序用空格分隔。
ARG CUSTOM_OPS_RUN_URL
ARG CUSTOM_OPS_RUN_ARGS=""
ARG CUSTOM_OPS_WHEEL_URLS
RUN : "${CUSTOM_OPS_RUN_URL:?请通过 CUSTOM_OPS_RUN_URL 指定额外算子 .run 下载地址}" && \
    : "${CUSTOM_OPS_WHEEL_URLS:?请通过 CUSTOM_OPS_WHEEL_URLS 指定算子 wheel 下载地址}"

ARG CANN_DOWNLOAD_BASE=https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/20261125000323343
ARG CANN_VERSION=9.3.0~weekly.20261125.01
RUN test "$(uname -m)" = aarch64 || { echo 'CANN 安装包需要 linux/arm64' >&2; exit 1; }; \
    command -v curl; \
    command -v git; \
    python -m pip --version; \
    package_dir="$(mktemp -d)"; \
    trap 'rm -rf "$package_dir"' EXIT; \
    toolkit="Ascend-cann-toolkit_${CANN_VERSION}_linux-aarch64.run"; \
    ops="Ascend-cann-950-ops_${CANN_VERSION}_linux-aarch64.run"; \
    cd "$package_dir"; \
    curl -fsSL --retry 3 -o "$toolkit" "$CANN_DOWNLOAD_BASE/$toolkit"; \
    chmod +x "$toolkit"; \
    "./$toolkit" --install --full --quiet; \
    rm -f "$toolkit"; \
    curl -fsSL --retry 3 -o "$ops" "$CANN_DOWNLOAD_BASE/$ops"; \
    chmod +x "$ops"; \
    "./$ops" --install --quiet

ARG CANN_ENV_SCRIPT=/usr/local/Ascend/cann/set_env.sh
ENV CANN_ENV_SCRIPT=${CANN_ENV_SCRIPT}
RUN source "$CANN_ENV_SCRIPT"; \
    package_dir="$(mktemp -d)"; \
    trap 'rm -rf "$package_dir"' EXIT; \
    installer="$package_dir/custom-ops.run"; \
    read -r -a installer_args <<< "$CUSTOM_OPS_RUN_ARGS"; \
    curl -fsSL --retry 3 --proto '=http,https' --proto-redir '=http,https' \
        -o "$installer" --url "$CUSTOM_OPS_RUN_URL"; \
    chmod +x "$installer"; \
    "$installer" "${installer_args[@]}"; \
    read -r -a wheel_urls <<< "$CUSTOM_OPS_WHEEL_URLS"; \
    test "${#wheel_urls[@]}" -gt 0; \
    for wheel_url in "${wheel_urls[@]}"; do \
        python -m pip install --no-cache-dir "$wheel_url"; \
    done

RUN git clone --branch releases/v0.30.0 \
        https://github.com/cann-framework/vllm-ascend.git /opt/vllm-ascend-src && \
    git -C /opt/vllm-ascend-src submodule update --init --recursive

# Docker 构建阶段通常没有 NPU，显式指定 950DT 目标。
ARG SOC_VERSION=ascend950dt_9582
RUN source "$CANN_ENV_SCRIPT" && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}" && \
    cd /opt/vllm-ascend-src && \
    SOC_VERSION="$SOC_VERSION" python -m pip install --no-build-isolation -e . -v

# 基础镜像入口引用 CANN 9.2.1。按当前 CANN 路径初始化运行环境。
COPY --chmod=0755 <<'EOF' /usr/local/bin/kimi-ascend-entrypoint
#!/bin/bash
set -e

source "$CANN_ENV_SCRIPT"
ir_env="${ASCEND_HOME_PATH}/share/info/ascendnpu-ir/bin/set_env.sh"
if [[ -r "$ir_env" ]]; then
    source "$ir_env"
fi
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"

if [[ -x /usr/sbin/rsyslogd ]]; then
    nohup /usr/sbin/rsyslogd >/dev/null 2>&1 &
    for attempt in {1..50}; do
        [[ -S /dev/log ]] && break
        sleep 0.1
    done
fi

exec "$@"
EOF

ENTRYPOINT ["/usr/local/bin/kimi-ascend-entrypoint"]
CMD ["/bin/bash"]
