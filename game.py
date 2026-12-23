
import pygame
import random
import cv2
import torch
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import numpy as np

from models.experimental import attempt_load  # 导入YOLOv5模型
from utils.general import check_img_size, non_max_suppression, scale_boxes  # 导入辅助函数
from utils.plots import Annotator, colors  # 导入辅助函数
from utils.augmentations import letterbox  # 导入辅助函数
from utils.torch_utils import select_device  # 导入辅助函数


"""
10 x 20 square grid
shapes: S, Z, I, O, J, L, T
represented in order by 0 - 6
"""

weights = 'handpose.pt'  # 模型权重路径
device = '0'  # 设备号，0表示使用第一个GPU；设置为'cpu'，表示使用CPU
save_path = r"runs/detect/webcam.mp4"  # 视频保存路径
img_size = 640  # 图像大小
stride = 32  # 步长
half = False  # 是否使用半精度浮点数减少内存占用，需要GPU支持
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
half &= device.type != 'cpu'  # 如果设备为CPU，则禁用半精度模式

model = attempt_load(weights, device=device)
img_size = check_img_size(img_size, s=stride)  # 检查图像大小是否合法
names = model.names  # 类别名称列表

pygame.font.init()

# GLOBALS VARS
s_width = 800
s_height = 700
play_width = 300  # meaning 300 // 10 = 30 width per block
play_height = 600  # meaning 600 // 20 = 20 height per blo ck
block_size = 30
top_left_x = (s_width - play_width) // 2
top_left_y = s_height - play_height


idx = 0    # 调用内部摄像头， 1调用外部摄像头

# 初始化模型
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
key = {0: 'transform', 1: 'left', 2: 'down', 3: 'right', 4: 'pause'}
# 定义网络并加载参数


# SHAPE FORMATS
S = [['.....',
      '.....',
      '..00.',
      '.00..',
      '.....'],
     ['.....',
      '..0..',
      '..00.',
      '...0.',
      '.....']]

Z = [['.....',
      '.....',
      '.00..',
      '..00.',
      '.....'],
     ['.....',
      '..0..',
      '.00..',
      '.0...',
      '.....']]

I = [['..0..',
      '..0..',
      '..0..',
      '..0..',
      '.....'],
     ['.....',
      '0000.',
      '.....',
      '.....',
      '.....']]

O = [['.....',
      '.....',
      '.00..',
      '.00..',
      '.....']]

J = [['.....',
      '.0...',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..00.',
      '..0..',
      '..0..',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '...0.',
      '.....'],
     ['.....',
      '..0..',
      '..0..',
      '.00..',
      '.....']]

L = [['.....',
      '...0.',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..0..',
      '..0..',
      '..00.',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '.0...',
      '.....'],
     ['.....',
      '.00..',
      '..0..',
      '..0..',
      '.....']]

T = [['.....',
      '..0..',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..0..',
      '..00.',
      '..0..',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '..0..',
      '.....'],
     ['.....',
      '..0..',
      '.00..',
      '..0..',
      '.....']]

shapes = [S, Z, I, O, J, L, T]
shape_colors = [(0, 255, 0), (255, 0, 0), (0, 255, 255),
                (255, 255, 0), (255, 165, 0), (0, 0, 255), (128, 0, 128)]
# index 0 - 6 represent shape


class Piece(object):
    rows = 20  # y
    columns = 10  # x
    # 方块类
    def __init__(self, column, row, shape):
        self.x = column
        self.y = row
        self.shape = shape
        self.color = shape_colors[shapes.index(shape)]
        self.rotation = 0  # number from 0-3


def create_grid(locked_positions={}):
    # 绘制网格
    grid = [[(0, 0, 0) for x in range(10)] for x in range(20)]

    for i in range(len(grid)):
        for j in range(len(grid[i])):
            if (j, i) in locked_positions:
                c = locked_positions[(j, i)]
                grid[i][j] = c
    return grid


def convert_shape_format(shape):
    # 生成方块
    positions = []
    format = shape.shape[shape.rotation % len(shape.shape)]

    for i, line in enumerate(format):
        row = list(line)
        for j, column in enumerate(row):
            if column == '0':
                positions.append((shape.x + j, shape.y + i))

    for i, pos in enumerate(positions):
        positions[i] = (pos[0] - 2, pos[1] - 4)

    return positions


def valid_space(shape, grid):
    accepted_positions = [[(j, i) for j in range(
        10) if grid[i][j] == (0, 0, 0)] for i in range(20)]
    accepted_positions = [j for sub in accepted_positions for j in sub]
    formatted = convert_shape_format(shape)

    for pos in formatted:
        if pos not in accepted_positions:
            if pos[1] > -1:
                return False

    return True


def check_lost(positions):
    for pos in positions:
        x, y = pos
        if y < 1:
            return True
    return False


def get_shape():
    global shapes, shape_colors

    return Piece(5, 0, random.choice(shapes))


def draw_text_middle(text, size, color, surface):
    font = pygame.font.SysFont('comicsans', size, bold=True)
    label = font.render(text, 1, color)

    surface.blit(label, (top_left_x + play_width/2 - (label.get_width() / 2),
                         top_left_y + play_height/2 - label.get_height()/2))


def draw_grid(surface, row, col):
    sx = top_left_x
    sy = top_left_y
    for i in range(row):
        pygame.draw.line(surface, (128, 128, 128), (sx, sy + i*30),
                         (sx + play_width, sy + i * 30))  # horizontal lines
        for j in range(col):
            pygame.draw.line(surface, (128, 128, 128), (sx + j * 30, sy),
                             (sx + j * 30, sy + play_height))  # vertical lines


def clear_rows(grid, locked):
    # need to see if row is clear the shift every other row above down one

    inc = 0
    for i in range(len(grid)-1, -1, -1):
        row = grid[i]
        if (0, 0, 0) not in row:
            inc += 1
            # add positions to remove from locked
            ind = i
            for j in range(len(row)):
                try:
                    del locked[(j, i)]
                except:
                    continue
    if inc > 0:
        for key in sorted(list(locked), key=lambda x: x[1])[::-1]:
            x, y = key
            if y < ind:
                newKey = (x, y + inc)
                locked[newKey] = locked.pop(key)
        return 1
    else:
        return 0

def draw_next_shape(shape, surface):
    font = pygame.font.SysFont('comicsans', 30)
    label = font.render('Next Shape', 1, (255, 255, 255))

    sx = top_left_x + play_width + 50
    sy = top_left_y + play_height/2 - 100
    format = shape.shape[shape.rotation % len(shape.shape)]

    for i, line in enumerate(format):
        row = list(line)
        for j, column in enumerate(row):
            if column == '0':
                pygame.draw.rect(surface, shape.color,
                                 (sx + j*30, sy + i*30, 30, 30), 0)

    surface.blit(label, (sx + 10, sy - 30))


class Button(object):
    # 按钮类
    def __init__(self, text, color, x=None, y=None, **kwargs):
        font = pygame.font.SysFont('comicsans', 30)
        self.surface = font.render(text, True, color)
        self.WIDTH = self.surface.get_width()
        self.HEIGHT = self.surface.get_height()
        self.x = x
        self.y = y

    def display(self):
        # 在主界面显示按钮
        win.blit(self.surface, (self.x, self.y))

    def check_click(self, position):
        # 检查按键上是否有鼠标
        x_match = position[0] > self.x and position[0] < self.x + self.WIDTH
        y_match = position[1] > self.y and position[1] < self.y + self.HEIGHT

        if x_match and y_match:
            return True
        else:
            return False

sx = top_left_x + play_width + 80
play_button = Button('Play', (255, 255, 255), sx, 450)
exit_button = Button('Exit', (255, 255, 255), sx, 500)
pause_button = Button('Pause', (255, 255, 255), sx, 550)


def draw_window(surface, score):
    surface.fill((0, 0, 0))
    # 绘制得分
    font = pygame.font.SysFont('comicsans', 60)
    label = font.render('Score:{:.2f}'.format(score), 1, (255, 255, 255))

    surface.blit(label, (top_left_x + play_width /
                         2 - (label.get_width() / 2), 30))

    for i in range(len(grid)):
        for j in range(len(grid[i])):
            pygame.draw.rect(
                surface, grid[i][j], (top_left_x + j * 30, top_left_y + i * 30, 30, 30), 0)

    draw_grid(surface, 20, 10)
    pygame.draw.rect(surface, (255, 0, 0), (top_left_x,
                                            top_left_y, play_width, play_height), 5)

    # 显示三个按钮
    play_button.display()
    exit_button.display()
    pause_button.display()


def main():
    global grid

    locked_positions = {}  # (x,y):(255,0,0)
    grid = create_grid(locked_positions)

    change_piece = False
    run = True
    current_piece = get_shape()
    next_piece = get_shape()
    clock = pygame.time.Clock()
    fall_time = 0 # 计时
    level_time = 0
    fall_speed = 0.7 # 下落速度
    fps_clock = pygame.time.Clock()
    fps = 10
    score = 0 # 得分
    camera = cv2.VideoCapture(idx) # 调用摄像头

    count = 0 # 计数器
    # thresholded = None

    while run:
        # 初始化游戏网格
        grid = create_grid(locked_positions)
        fall_time += clock.get_rawtime()
        level_time += clock.get_rawtime()
        clock.tick()

        ret, frame = camera.read() # 读取视频帧
        if not ret:
            break

        direction = 'pause'

        # 等10帧，等待摄像头曝光稳定
        if count > 10:
            # 对图像进行Padded resize
            img = letterbox(frame, img_size, stride=stride, auto=True)[0]

            # 转换图像格式
            img = img.transpose((2, 0, 1))[::-1]  # HWC转为CHW，BGR转为RGB
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(device)
            img = img.float() / 255.0  # 像素值归一化到[0.0, 1.0]
            img = img[None]  # [h w c] -> [1 h w c]

            # 模型推理
            pred = model(img)[0]  # 获取模型输出
            pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, max_det=1000)  # 进行非最大抑制

            # 绘制边框和标签
            det = pred[0]  # 检测结果
            annotator = Annotator(frame.copy(), line_width=3, example=str(names))
            if len(det):
                det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], frame.shape).round()  # 将边框坐标缩放到原始图像大小
                for *xyxy, cls in reversed(det):
                    c = int(cls)  # 类别索引
                    label = names[c]  # 类别标签和置信度
                    annotator.box_label(xyxy, label, color=colors(c, True))  # 绘制边框和标签
                    direction = label

            # 写入视频帧
            frame = annotator.result()

            cv2.imshow('image', frame)  # 显示图像
            print('-[INFO] Update movement to ', direction)

        count += 1


        if direction == 'left' and count % 4 == 0:
            # 左移
            current_piece.x -= 1
            if not valid_space(current_piece, grid):
                current_piece.x += 1
        elif direction == 'right' and count % 4 == 0:
            # 右移
            current_piece.x += 1
            if not valid_space(current_piece, grid):
                current_piece.x -= 1
        elif direction == 'transform' and count % 8 == 0 :
            # 变换形状
            current_piece.rotation = current_piece.rotation + \
                1 % len(current_piece.shape)
            if not valid_space(current_piece, grid):
                current_piece.rotation = current_piece.rotation - \
                    1 % len(current_piece.shape)
        elif direction == 'down' and count % 2 == 0:
            current_piece.y += 1
            if not (valid_space(current_piece, grid)) and current_piece.y > 0:
                current_piece.y -= 1
                change_piece = True


        if fall_time/1000 >= fall_speed:
            # 变速
            fall_time = 0
            current_piece.y += 1
            if not (valid_space(current_piece, grid)) and current_piece.y > 0:
                current_piece.y -= 1
                change_piece = True

        for event in pygame.event.get():
            # 获取键盘相应
            if event.type == pygame.QUIT:
                # 点×退出游戏
                run = False
                camera.release()
                pygame.display.quit()
                quit()

        shape_pos = convert_shape_format(current_piece)

        # add piece to the grid for drawing
        for i in range(len(shape_pos)):
            x, y = shape_pos[i]
            if y > -1:
                grid[y][x] = current_piece.color

        # IF PIECE HIT GROUND
        if change_piece:
            for pos in shape_pos:
                p = (pos[0], pos[1])
                locked_positions[p] = current_piece.color
            current_piece = next_piece
            next_piece = get_shape()
            change_piece = False

            # call four times to check for multiple clear rows
            if clear_rows(grid, locked_positions):
                score += 1

        draw_window(win, score)
        draw_next_shape(next_piece, win)
        pygame.display.update()

        if check_lost(locked_positions):
            run = False
        if pygame.mouse.get_pressed()[0]:
            # 获取鼠标左键点击相应
            if play_button.check_click(pygame.mouse.get_pos()):
                pass
            if exit_button.check_click(pygame.mouse.get_pos()):
                run = False
                pygame.display.quit()
                #quit()
            if pause_button.check_click(pygame.mouse.get_pos()):
                run = False

        fps_clock.tick(fps) # 计时器

    draw_text_middle("You Lost", 40, (255, 255, 255), win)
    pygame.display.update()
    pygame.time.delay(2000)


def main_menu():
    run = True
    while run:
        win.fill((0, 0, 0))
        draw_text_middle('Press any key to begin.', 60, (255, 255, 255), win)
        pygame.display.update()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
            if event.type == pygame.KEYDOWN:
                main()
    pygame.quit()


win = pygame.display.set_mode((s_width, s_height))
pygame.display.set_caption('Tetris')
main_menu()  # start game