#!/usr/bin/env bash
set -euo pipefail

# Start GraphAgent Docker container based on nvcr.io/nvidia/pytorch:25.01-py3.
# Override these defaults when needed:
#   GRAPHAGENT_CONTAINER_NAME=graphagent_rtx2 ./docker_cmd_rtx2.sh
#   GRAPHAGENT_HOST_PORT=5234 ./docker_cmd_rtx2.sh
#   GRAPHAGENT_REPAIR_DOCKER=1 ./docker_cmd_rtx2.sh

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

img="${GRAPHAGENT_DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:25.01-py3}"
container_name="${GRAPHAGENT_CONTAINER_NAME:-graphagent}"
host_repo_dir="${GRAPHAGENT_REPO_DIR:-${script_dir}}"
container_repo_dir="${GRAPHAGENT_CONTAINER_REPO_DIR:-/git/GraphAgent}"
hf_cache_dir="${HF_HOME:-${HOME}/.cache/huggingface}"
host_port="${GRAPHAGENT_HOST_PORT:-5233}"
container_port="${GRAPHAGENT_CONTAINER_PORT:-8889}"
docker_socket="${GRAPHAGENT_DOCKER_SOCKET:-/run/docker.sock}"

if [ ! -d "${host_repo_dir}/GraphAgent-inference" ]; then
    echo "ERROR: '${host_repo_dir}' does not look like the GraphAgent repo root."
    echo "Set GRAPHAGENT_REPO_DIR=/path/to/GraphAgent if you run this script from another location."
    exit 1
fi

mkdir -p "${hf_cache_dir}"

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker command was not found."
    echo "Install Docker first, then rerun this script."
    exit 1
fi

set_docker_host_if_needed() {
    if [ -z "${DOCKER_HOST:-}" ] && [ -S "${docker_socket}" ]; then
        export DOCKER_HOST="unix://${docker_socket}"
    fi
}

set_docker_host_if_needed

if ! docker info >/dev/null 2>&1 && [ "${GRAPHAGENT_REPAIR_DOCKER:-0}" = "1" ]; then
    if [ ! -S "${docker_socket}" ] && command -v systemctl >/dev/null 2>&1; then
        echo "Docker socket '${docker_socket}' is missing. Trying to recreate it via docker.socket..."
        sudo systemctl restart docker.socket
        sleep 1
        set_docker_host_if_needed
    fi
fi

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not available."
    echo "Try recreating the Docker socket, then rerun this script:"
    echo "  sudo systemctl restart docker.socket"
    echo ""
    echo "If the socket is still missing, restart the daemon:"
    echo "  sudo systemctl restart docker"
    echo ""
    echo "Socket checks:"
    echo "  DOCKER_HOST=${DOCKER_HOST:-<unset>}"
    echo "  expected socket: ${docker_socket}"
    echo "  /var/run/docker.sock:"
    if [ -e "/var/run/docker.sock" ]; then
        ls -l "/var/run/docker.sock"
    else
        echo "  /var/run/docker.sock does not exist"
    fi
    echo "  ${docker_socket}:"
    if [ -e "${docker_socket}" ]; then
        ls -l "${docker_socket}"
    else
        echo "  ${docker_socket} does not exist"
    fi
    exit 1
fi

# Check if container already exists
if docker ps -a --format '{{.Names}}' | grep -q "^${container_name}$"; then
    # Container exists, check if it's running
    if docker ps --format '{{.Names}}' | grep -q "^${container_name}$"; then
        echo "Container '${container_name}' is already running."
    else
        echo "Container '${container_name}' exists but is stopped. Starting it..."
        docker start "${container_name}"
    fi
    echo "If this container was created with an old volume mount, remove it first:"
    echo "  docker rm -f ${container_name}"
else
    echo "Container '${container_name}' does not exist. Creating and starting it..."
    docker run --privileged=true --gpus all \
        --workdir "${container_repo_dir}" \
        --name "${container_name}" \
        -e DISPLAY \
        --ipc=host \
        -d \
        -p "${host_port}:${container_port}" \
        -v "${host_repo_dir}:${container_repo_dir}" \
        -v "${hf_cache_dir}:/root/.cache/huggingface" \
        "${img}" sleep infinity
fi

echo ""
echo "GraphAgent container is now running!"
echo "Repo mount: ${host_repo_dir} -> ${container_repo_dir}"
echo "HF cache:   ${hf_cache_dir} -> /root/.cache/huggingface"
echo ""
echo "To enter the container, run:"
echo "  docker exec -it ${container_name} /bin/bash"
echo ""
echo "Inside the container, install dependencies and run GraphAgent:"
echo "  cd ${container_repo_dir}/GraphAgent-inference"
echo "  pip install -r requirements.txt"
echo "  # run.sh defaults to local planner; set OPENAI_API_KEY only if you switch to API planner"
echo "  bash run.sh"

docker exec -it graphagent /bin/bash
