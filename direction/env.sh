# CUDA, if installed in the standard place (for the NN trainings on GPU)
if [ -d /usr/local/cuda/bin ]; then
    export PATH="${PATH}:/usr/local/cuda/bin"
fi
source venv/bin/activate
