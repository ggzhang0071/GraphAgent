#!/bin/bash
# Start GraphAgent Docker container based on nvcr.io/nvidia/pytorch:25.01-py3

img="nvcr.io/nvidia/pytorch:25.01-py3"
container_name="graphagent"

# Check if container already exists
if docker ps -a --format '{{.Names}}' | grep -q "^${container_name}$"; then
    # Container exists, check if it's running
    if docker ps --format '{{.Names}}' | grep -q "^${container_name}$"; then
        echo "Container '${container_name}' is already running."
    else
        echo "Container '${container_name}' exists but is stopped. Starting it..."
        docker start ${container_name}
    fi
else
    echo "Container '${container_name}' does not exist. Creating and starting it..."
    docker run --privileged=true --gpus all \
        --workdir /git \
        --name "${container_name}" \
        -e DISPLAY \
        --ipc=host \
        -d  \
        -p 5233:8889 \
        -v /home/fengyun/agent/GraphAgent:/git/GraphAgent \
        -v /home/fengyun/.cache/huggingface:/root/.cache/huggingface \
        $img sleep infinity
fi

echo ""
echo "GraphAgent container is now running!"
echo ""
echo "To enter the container, run:"
echo "  docker exec -it graphagent /bin/bash"
echo ""
echo "Inside the container, install dependencies and run GraphAgent:"
echo "  cd /git/GraphAgent/GraphAgent-inference"
echo "  pip install -r requirements.txt"
echo "  export OPENAI_API_KEY=your_key_here"
echo "  bash run.sh"
