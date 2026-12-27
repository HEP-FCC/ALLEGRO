mkdir -p plots models results data
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip3 install numpy
pip3 install scipy
pip3 install matplotlib
pip3 install scikit-learn
pip3 install torch
pip3 install uproot
pip3 install awkward
pip3 install tqdm
pip3 install hist
pip3 install mplhep   # used by hist to draw histograms (Hist.plot)
pip3 install iminuit
pip3 install onnx
pip3 install onnxruntime
