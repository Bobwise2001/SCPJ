# Introduction
This project originated from an idea we thought of in a campus groupwork(we have three guys with me included). It was about controlling a small video game by different hand poses.
We found that someone before had implemented this brilliant idea(src: https://space.bilibili.com/470550823?spm_id_from=333.788.upinfo.head.click) We contact him by mail and the author generously shared us his code including the modules of game implementation and the training framework.
We collected our own hand poses as dataset in the `./data` and finetuned the yolov5 model. The result is satisfactory.

## Usage
- Method1: using python 3.11.18 (tested OK for 3.11), but for Windows only at present
		use pip to download the dependencies listed in requirements.txt using `pip install -r requirements.txt`. Then run 'game.py' by Python.
- Method2(coming soon): run a docker container using the docker image in `./dockerizedgame`
