#!/bin/bash
#
# Quick Start Script for Qwen3-VL-2B-FP8 Deployment
# This script automates the initial setup and deployment process.
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}================================================${NC}"
echo -e "${BLUE}  Qwen3-VL-2B-FP8 Deployment - Quick Start${NC}"
echo -e "${BLUE}================================================${NC}"
echo ""

# Check prerequisites
echo -e "${YELLOW}[1/6] Checking prerequisites...${NC}"

# Check Docker
if ! command -v docker &> /dev/null; then
    echo -e "${RED}✗ Docker is not installed${NC}"
    echo "Please install Docker first: https://docs.docker.com/engine/install/"
    exit 1
fi
echo -e "${GREEN}✓ Docker is installed${NC}"

# Check Docker Compose
if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    echo -e "${RED}✗ Docker Compose is not installed${NC}"
    echo "Please install Docker Compose first"
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose is installed${NC}"

# Check NVIDIA Docker runtime
if ! docker run --rm --gpus all nvidia/cuda:13.0-base-ubuntu24.04 nvidia-smi &> /dev/null; then
    echo -e "${RED}✗ NVIDIA Container Toolkit is not installed or configured${NC}"
    echo "Please install it: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
    exit 1
fi
echo -e "${GREEN}✓ NVIDIA Container Toolkit is configured${NC}"

# Check GPU
echo ""
echo -e "${YELLOW}[2/6] Checking GPU...${NC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo -e "${GREEN}✓ GPU detected${NC}"

# Create .env file if it doesn't exist
echo ""
echo -e "${YELLOW}[3/6] Setting up environment...${NC}"

if [ ! -f .env ]; then
    cp .env.example .env
    echo -e "${GREEN}✓ Created .env file${NC}"
    echo -e "${YELLOW}  You may want to edit .env to add your HuggingFace token if needed${NC}"
else
    echo -e "${GREEN}✓ .env file already exists${NC}"
fi

# Pull base images
echo ""
echo -e "${YELLOW}[4/6] Pulling base Docker images...${NC}"
docker pull nvidia/cuda:13.0.0-runtime-ubuntu24.04
echo -e "${GREEN}✓ Base images downloaded${NC}"

# Build container
echo ""
echo -e "${YELLOW}[5/6] Building container (this may take 10-15 minutes)...${NC}"
docker-compose build
echo -e "${GREEN}✓ Container built successfully${NC}"

# Start container
echo ""
echo -e "${YELLOW}[6/6] Starting container...${NC}"
docker-compose up -d
echo -e "${GREEN}✓ Container started${NC}"

# Wait for health check
echo ""
echo -e "${YELLOW}Waiting for server to be healthy (may take 1-2 minutes on first start)...${NC}"
echo -e "${YELLOW}The model needs to download and load into GPU memory.${NC}"
echo ""

MAX_ATTEMPTS=30
ATTEMPT=0

while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Server is healthy!${NC}"
        break
    fi

    ATTEMPT=$((ATTEMPT + 1))
    echo -ne "\r${YELLOW}Waiting... (${ATTEMPT}/${MAX_ATTEMPTS})${NC}"
    sleep 4
done

echo ""

# Final status
if [ $ATTEMPT -eq $MAX_ATTEMPTS ]; then
    echo -e "${RED}✗ Server health check timed out${NC}"
    echo ""
    echo "Check the logs with: docker-compose logs -f"
    exit 1
fi

echo ""
echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}  Deployment Complete!${NC}"
echo -e "${GREEN}================================================${NC}"
echo ""
echo -e "${BLUE}Services are now available:${NC}"
echo -e "  📊 Streamlit Test UI:  ${BLUE}http://localhost:8501${NC}"
echo -e "  🔌 vLLM API:          ${BLUE}http://localhost:8000${NC}"
echo -e "  📖 API Documentation:  ${BLUE}http://localhost:8000/docs${NC}"
echo -e "  ❤️  Health Check:      ${BLUE}http://localhost:8000/health${NC}"
echo ""
echo -e "${YELLOW}Useful commands:${NC}"
echo -e "  View logs:    ${BLUE}docker-compose logs -f${NC}"
echo -e "  Stop server:  ${BLUE}docker-compose down${NC}"
echo -e "  Restart:      ${BLUE}docker-compose restart${NC}"
echo -e "  Check GPU:    ${BLUE}docker exec qwen3-vl-2b-fp8 nvidia-smi${NC}"
echo ""
