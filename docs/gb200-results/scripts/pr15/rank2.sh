#!/bin/bash
r=${OMPI_COMM_WORLD_RANK:-0}; export CUDA_VISIBLE_DEVICES=$((2 * r)),$((2 * r + 1)); exec "$@"
