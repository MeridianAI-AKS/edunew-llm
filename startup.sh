#update package lists and install libGL for opencv
apt-get update && apt-get install -y libglib2.0-0 libgl1-mesa-glx libgl1 libsm6 libxrender1 libxext6 ffmpeg libavcodec-extra


gunicorn -k uvicorn.workers.UvicornWorker app:app --timeout 1500




